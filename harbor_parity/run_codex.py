"""Run codex on LongMemEval questions the way Harbor's codex agent runs it.

Each attempt gets a fresh container from harbor_parity/Dockerfile. The question's
history.md is copied to /app/history.md and codex starts in /workspace, as in the
Harbor task. Container setup, the commands, their environment variables, the
config.toml and the codex command line follow harbor 0.26.0 (Codex.run in
agents/installed/codex.py, BaseInstalledAgent._exec, DockerEnvironment.exec).

A failed attempt is classified with Harbor's own Codex._classify_exec_error and
error policy, so both sides retry, grade and discard the same kinds of failure.
The answer goes through load_answer and normalize_hypothesis from llm_judge.py,
a copy of the adapter's verifier, before it is judged with evaluate_qa.py.

It needs the harbor package, for example:

    uvx --from harbor==0.26.0 python harbor_parity/run_codex.py \
        --inputs harbor_parity/inputs --out harbor_parity/runs/run1 \
        --image longmemeval-codex:0.166.0 --model openai/gpt-6-luna \
        --reasoning-effort medium --web-search disabled

OPENAI_API_KEY and OPENAI_BASE_URL come from the environment, as with Harbor.
Every question gets <out>/<question_id>/result.json plus the logs and answer of
each attempt, and <out>/hypotheses.jsonl lists the answers for evaluate_qa.py.
Questions that already have a result.json are skipped, so an interrupted run can
be started again with the same command; --rerun-invalid also runs again the
questions without a valid reward, after moving their old directories to
<out>/replaced/. Ctrl-C or SIGTERM removes the run's containers, which carry
the label longmemeval-parity=<run tag>.
"""

import argparse
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import toml
from harbor.agents.installed.codex import Codex
from harbor.models.trial.error_policy import policy_for
from harbor.utils.redaction import scrub_file_text

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("llm_judge", HERE / "llm_judge.py")
llm_judge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(llm_judge)

# From harbor 0.26.0.
CODEX_HOME = "/installed-agent/codex-home"
SECRETS_DIR = "/tmp/codex-secrets"
AGENT_LOGS = "/logs/agent"
LOG_DIRS = ["/logs", "/logs/agent", "/logs/verifier", "/logs/artifacts"]
PIPEFAIL = "(set -o pipefail) 2>/dev/null && set -o pipefail; "
CLEANUP_TIMEOUT_SEC = 30
RETRY_WAIT_SEC = 1  # RetryConfig defaults: min_wait_sec 1, wait_multiplier 1
START_ERROR = (
    "EnvironmentStartTimeoutError"  # what Harbor raises when a container fails to start
)
TIMEOUT_ERROR = "AgentTimeoutError"

LABEL = "longmemeval-parity"
q = shlex.quote


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Container:
    """One task container, driven through the docker CLI."""

    def __init__(self, name: str):
        self.name = name

    def exec(self, command, *, env=None, user=None, timeout=None):
        # DockerEnvironment.exec runs `bash -c` in the container's working
        # directory, and BaseInstalledAgent._exec adds the pipefail prefix.
        # `-e NAME` takes the value from this process, which keeps keys off the
        # docker command line.
        args = ["docker", "exec"]
        for name in env or {}:
            args += ["-e", name]
        if user is not None:
            args += ["-u", str(user)]
        args += [self.name, "bash", "-c", PIPEFAIL + command]
        return subprocess.run(
            args,
            env={**os.environ, **(env or {})},
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            start_new_session=True,  # Ctrl-C goes to main(), which stops the run
        )


class ExecFailed(Exception):
    def __init__(self, command, result):
        super().__init__(command)
        self.command, self.result = command, result


class CodexRun:
    """The command sequence of Codex.run for one attempt."""

    def __init__(self, args, agent: Codex):
        self.args = args
        self.agent = agent
        self.model = agent._resolved_model_name()
        self.cli_flags = agent.build_cli_flags()
        self.base_url = os.environ.get("OPENAI_BASE_URL") or None
        config = {}
        if args.web_search:
            config["web_search"] = args.web_search
        if self.base_url:
            config["openai_base_url"] = self.base_url
        self.config_toml = toml.dumps(config)

    def check(self, container, command, **kwargs):
        result = container.exec(command, **kwargs)
        if result.returncode != 0:
            raise ExecFailed(command, result)
        return result

    def run(self, container: Container, instruction: str, deadline: float, log: list):
        env = {"CODEX_HOME": CODEX_HOME}

        def remaining():
            left = deadline - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired("codex", 0)
            return left

        # _ensure_agent_owned_dir
        result = self.check(
            container,
            'printf "\\nCODEX_RUNTIME_ID %s %s\\n" "$(id -u)" "$(id -g)"',
            timeout=remaining(),
        )
        identity = re.search(
            r"^CODEX_RUNTIME_ID ([0-9]+) ([0-9]+)$", result.stdout, re.MULTILINE
        )
        if identity is None:
            raise RuntimeError(
                f"Could not resolve the agent uid/gid to create {CODEX_HOME}"
            )
        uid, gid = identity.groups()
        self.check(
            container,
            f"mkdir -p {q(CODEX_HOME)} && chown -R {uid}:{gid} {q(CODEX_HOME)} "
            f"&& chmod 700 {q(CODEX_HOME)}",
            user="root",
            timeout=remaining(),
        )
        self.check(
            container,
            f'mkdir -p "$CODEX_HOME" {q(SECRETS_DIR)} {q(AGENT_LOGS)}',
            env=env,
            timeout=remaining(),
        )

        # The OPENAI_API_KEY branch; auth.json from the host is never used.
        env["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "")
        if self.base_url:
            env["OPENAI_BASE_URL"] = self.base_url
        env["CODEX_API_KEY"] = ""
        auth_path = f"{SECRETS_DIR}/auth.json"
        setup_command = (
            f"cat >{q(auth_path)} <<EOF\n"
            '{\n  "OPENAI_API_KEY": "${OPENAI_API_KEY}"\n}\nEOF\n'
            f'ln -sf {q(auth_path)} "$CODEX_HOME/auth.json"\n'
        )
        with tempfile.TemporaryDirectory(prefix="harbor-agent-config-") as tmp:
            local = Path(tmp) / "config.toml"
            local.write_text(self.config_toml)
            docker("cp", str(local), f"{container.name}:{CODEX_HOME}/config.toml")
        self.check(container, setup_command, env=env, timeout=remaining())

        command = (
            "if [ -s ~/.nvm/nvm.sh ]; then . ~/.nvm/nvm.sh; fi; "
            "CODEX_API_KEY= codex exec "
            "--dangerously-bypass-approvals-and-sandbox "
            "--skip-git-repo-check "
            f"--model {q(self.model)} "
            "--json "
            "--enable unified_exec "
            f"{self.cli_flags + ' ' if self.cli_flags else ''}"
            "-- "
            f"{q(instruction)} "
            f"2>&1 </dev/null | tee {AGENT_LOGS}/codex.txt"
        )
        log.append({"codex_command": self.agent._redact_command(command)})
        try:
            self.check(container, command, env=env, timeout=remaining())
        finally:
            for cleanup, kwargs in (
                (
                    f"mkdir -p {AGENT_LOGS}\n"
                    'if [ -d "$CODEX_HOME/sessions" ]; then\n'
                    f"  rm -rf {AGENT_LOGS}/sessions\n"
                    f'  cp -R "$CODEX_HOME/sessions" {AGENT_LOGS}/sessions\n'
                    "fi",
                    {"env": env},
                ),
                (f"rm -rf {q(SECRETS_DIR)} {q(CODEX_HOME)}", {"user": "root"}),
            ):
                try:
                    container.exec(cleanup, timeout=CLEANUP_TIMEOUT_SEC, **kwargs)
                except subprocess.TimeoutExpired:
                    pass


def docker(*args, check=True, timeout=600):
    result = subprocess.run(
        ["docker", *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        start_new_session=True,
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"docker {args[0]} failed: {result.stderr.strip()}")
    return result


def scrub_logs(directory: Path) -> None:
    """Replace the API key in the collected logs, as Harbor does for trial files."""
    secrets = [s for s in [os.environ.get("OPENAI_API_KEY")] if s]
    for path in directory.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        scrubbed = scrub_file_text(path, text, secrets)
        if scrubbed != text:
            path.write_text(scrubbed, encoding="utf-8")


def run_attempt(qid, attempt, adir: Path, args, runner: CodexRun) -> dict:
    adir.mkdir(parents=True)
    container = Container(f"lme-{args.run_tag}-{qid}-a{attempt}")
    record = {"attempt": attempt, "container": container.name, "started_at": now()}
    log = []
    try:
        try:
            # The compose service Harbor starts: `sh -c "sleep infinity"`, with
            # the task's cpus and memory as limits.
            docker(
                "run", "-d", "--name", container.name,
                "--label", f"{LABEL}={args.run_tag}",
                "--cpus", str(args.cpus), "--memory", f"{args.memory_mb}m",
                args.image, "sh", "-c", "sleep infinity",
            )  # fmt: skip
            dirs = " ".join(q(d) for d in LOG_DIRS)
            done = container.exec(f"mkdir -p {dirs} && chmod 777 {dirs}", user="root")
            if done.returncode != 0:
                raise RuntimeError(f"creating log dirs failed: {done.stderr.strip()}")
            # In the task image the file comes from COPY: owned by root.
            docker(
                "cp",
                str(args.inputs / qid / "history.md"),
                f"{container.name}:/app/history.md",
            )
            done = container.exec("chown 0:0 /app/history.md", user="root")
            if done.returncode != 0:
                raise RuntimeError(f"chown of history.md failed: {done.stderr.strip()}")
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            record.update(exception_type=START_ERROR, exception=str(exc))
            return record

        instruction = (args.inputs / qid / "instruction.md").read_text(encoding="utf-8")
        deadline = time.monotonic() + args.timeout_sec
        try:
            runner.run(container, instruction, deadline, log)
            record["exception_type"] = None
        except subprocess.TimeoutExpired:
            record.update(
                exception_type=TIMEOUT_ERROR,
                exception=f"Agent execution timed out after {args.timeout_sec} seconds",
            )
        except ExecFailed as exc:
            result = SimpleNamespace(
                return_code=exc.result.returncode,
                stdout=exc.result.stdout,
                stderr=exc.result.stderr,
            )
            error = runner.agent._classify_exec_error(exc.command, result)
            record.update(exception_type=type(error).__name__, exception=str(error))
        except Exception as exc:  # Harbor's policy for unknown errors applies
            record.update(exception_type=type(exc).__name__, exception=repr(exc))

        # Artifact collection: the answer and the agent logs.
        docker(
            "cp", f"{container.name}:/workspace/answer.txt", str(adir / "answer.txt"),
            check=False,
        )  # fmt: skip
        docker("cp", f"{container.name}:{AGENT_LOGS}", str(adir / "agent"), check=False)
        scrub_logs(adir / "agent")
        return record
    finally:
        record["finished_at"] = now()
        record["log"] = log
        (adir / "attempt.json").write_text(json.dumps(record, indent=2) + "\n")
        docker("rm", "-f", container.name, check=False)


def grade(final: dict, adir: Path) -> dict:
    """What Harbor would grade, using the adapter's answer rules."""
    exc = final.get("exception_type")
    policy = policy_for(exc) if exc else None
    graded = policy is None or policy.should_grade
    valid = policy is None or policy.has_valid_reward
    out = {"exception_type": exc, "graded": graded, "valid": graded and valid}
    if not graded:
        return out
    raw, status = llm_judge.load_answer(adir / "answer.txt")
    if status == "ok":
        hypothesis, tokens, cut = llm_judge.normalize_hypothesis(raw)
        out.update(hypothesis=hypothesis, answer_tokens=tokens, answer_truncated=cut)
        if not hypothesis:
            status = "empty_answer"
    out["answer_status"] = status
    return out


def run_question(item, args, runner) -> dict:
    qid = item["question_id"]
    qdir = args.out / qid
    result_path = qdir / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    if qdir.exists():
        shutil.rmtree(qdir)  # an attempt that was cut off
    attempts = []
    for attempt in range(1, args.max_retries + 2):
        if STOP.is_set():
            return None
        record = run_attempt(qid, attempt, qdir / f"attempt-{attempt}", args, runner)
        if STOP.is_set():
            return None  # interrupted: leave no result, so the question runs again
        attempts.append(record)
        exc = record.get("exception_type")
        if exc and policy_for(exc).should_retry and attempt <= args.max_retries:
            time.sleep(RETRY_WAIT_SEC)
            continue
        break
    result = {
        "question_id": qid,
        "question_type": item["question_type"],
        "attempts": len(attempts),
        "attempt_exceptions": [a.get("exception_type") for a in attempts],
        **grade(attempts[-1], qdir / f"attempt-{len(attempts)}"),
    }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    with PRINT_LOCK:
        print(
            f"{qid}: attempts={len(attempts)} exception={result['exception_type']} "
            f"answer={result.get('answer_status')}",
            flush=True,
        )
    return result


PRINT_LOCK = threading.Lock()
STOP = threading.Event()


def interrupt(signum, frame):
    raise KeyboardInterrupt  # SIGTERM gets the same cleanup as Ctrl-C


def image_versions(image: str) -> tuple[str, str]:
    """Return the codex version in the image and the versions of the tools around it."""
    result = docker(
        "run", "--rm", image, "bash", "-c",
        "if [ -s ~/.nvm/nvm.sh ]; then . ~/.nvm/nvm.sh; fi; codex --version; "
        'echo "node $(node --version 2>&1)"; '
        "dpkg-query -W -f '${Package} ${Version}\\n' curl nodejs npm ripgrep 2>&1 "
        "|| true",
    )  # fmt: skip
    match = re.search(r"^codex-cli (\S+)$", result.stdout, re.MULTILINE)
    if match is None:
        raise SystemExit(f"{image}: codex --version printed {result.stdout!r}")
    return match.group(1), result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--inputs", type=Path, required=True, help="prepare_inputs.py output"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--model", required=True, help="as in Harbor, e.g. openai/gpt-6-luna"
    )
    parser.add_argument("--codex-version", help="defaults to the version in the image")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--web-search", choices=["disabled", "cached", "live"])
    parser.add_argument(
        "--timeout-sec", type=float, default=1800.0, help="task.toml [agent]"
    )
    parser.add_argument("--cpus", type=float, default=1, help="task.toml [environment]")
    parser.add_argument(
        "--memory-mb", type=int, default=2048, help="task.toml [environment]"
    )
    parser.add_argument("--max-retries", type=int, default=3, help="retry.max_retries")
    parser.add_argument("--n-concurrent", type=int, default=4)
    parser.add_argument("--question-ids", nargs="+", help="run only these questions")
    parser.add_argument(
        "--rerun-invalid",
        action="store_true",
        help="run again the questions whose result has no valid reward",
    )
    args = parser.parse_args()
    args.run_tag = uuid.uuid4().hex[:8]

    found, tool_versions = image_versions(args.image)
    codex_version = args.codex_version or found
    if codex_version != found:
        raise SystemExit(f"{args.image} has codex {found}, not {codex_version}")
    kwargs = {"version": codex_version}
    if args.reasoning_effort:
        kwargs["reasoning_effort"] = args.reasoning_effort
    if args.web_search:
        kwargs["web_search"] = args.web_search
    agent_logs = Path(tempfile.mkdtemp(prefix="codex-agent-"))
    agent = Codex(logs_dir=agent_logs, model_name=args.model, **kwargs)
    runner = CodexRun(args, agent)

    questions = json.loads((args.inputs / "questions.json").read_text())
    if args.question_ids:
        wanted = set(args.question_ids)
        questions = [item for item in questions if item["question_id"] in wanted]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.rerun_invalid:
        # Old results and logs move to <out>/replaced/: every rerun stays on record.
        for item in questions:
            qdir = args.out / item["question_id"]
            path = qdir / "result.json"
            if path.exists() and not json.loads(path.read_text())["valid"]:
                (args.out / "replaced").mkdir(exist_ok=True)
                qdir.rename(args.out / "replaced" / f"{qdir.name}.{args.run_tag}")

    run_info = {
        "started_at": now(),
        "image": args.image,
        "image_id": docker(
            "image", "inspect", "-f", "{{.Id}}", args.image
        ).stdout.strip(),
        "codex": found,
        "tool_versions": tool_versions,
        "model": args.model,
        "agent_kwargs": kwargs,
        "codex_command_flags": runner.cli_flags,
        "config_toml": runner.config_toml,
        "base_url": runner.base_url,
        "timeout_sec": args.timeout_sec,
        "cpus": args.cpus,
        "memory_mb": args.memory_mb,
        "max_retries": args.max_retries,
        "harbor": version("harbor"),
        "questions": len(questions),
    }
    with (args.out / "runs.jsonl").open("a") as f:
        f.write(json.dumps(run_info) + "\n")

    signal.signal(signal.SIGTERM, interrupt)
    pool = ThreadPoolExecutor(max_workers=args.n_concurrent)
    try:
        results = list(
            pool.map(lambda item: run_question(item, args, runner), questions)
        )
    except KeyboardInterrupt:
        # uv passes Ctrl-C on as a second SIGINT; it must not cut the cleanup short.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        STOP.set()
        pool.shutdown(wait=False, cancel_futures=True)
        # Removing the containers ends the running attempts, which then see STOP.
        leftovers = docker(
            "ps", "-aq", "--filter", f"label={LABEL}={args.run_tag}"
        ).stdout.split()
        if leftovers:
            docker("rm", "-f", *leftovers, check=False)
        print(
            "Interrupted; containers removed. Run the same command to continue.",
            file=sys.stderr,
        )
        return 130
    finally:
        pool.shutdown(wait=False)
        shutil.rmtree(agent_logs, ignore_errors=True)

    # Answers to judge: every graded, valid question with a usable answer.
    all_results = [
        json.loads(p.read_text()) for p in sorted(args.out.glob("*/result.json"))
    ]
    with (args.out / "hypotheses.jsonl").open("w") as f:
        for r in all_results:
            if r["valid"] and r.get("answer_status") == "ok":
                f.write(
                    json.dumps(
                        {"question_id": r["question_id"], "hypothesis": r["hypothesis"]}
                    )
                    + "\n"
                )
    invalid = [r["question_id"] for r in results if not r["valid"]]
    print(
        f"{len(results)} questions, {len(invalid)} without a valid reward"
        + (f" (run again with --rerun-invalid): {invalid[:10]}" if invalid else "")
    )


if __name__ == "__main__":
    sys.exit(main())
