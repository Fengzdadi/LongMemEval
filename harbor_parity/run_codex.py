"""Run codex on LongMemEval questions the way Harbor's codex agent runs it.

Each attempt gets a fresh container from harbor_parity/Dockerfile. The question's
history.md is copied to /app/history.md and codex starts in the task's working
directory, as in the Harbor task. Container setup, the commands, their
environment variables, the config.toml and the codex command line follow harbor
0.26.0 (Codex.run in agents/installed/codex.py, BaseInstalledAgent._exec,
DockerEnvironment.exec).

The settings are read from the adapter's own files, so the two sides cannot drift
apart. The parity job yaml (Harbor's JobConfig) gives the agent, its model and
kwargs, the retry settings, the timeout multipliers and the concurrency. A
generated task's task.toml (Harbor's TaskConfig) gives the agent timeout, the
cpus, the memory and the working directory. Harbor's AgentFactory builds the
codex agent, and the model connection, base URL, config.toml and CLI flags come
from its own methods.

A failed attempt is classified with Harbor's own Codex._classify_exec_error and
error policy, and retried the way Harbor's trial queue retries a trial. The
answer goes through load_answer and normalize_hypothesis from llm_judge.py, a copy
of the adapter's verifier, and is then judged with evaluate.py (evaluate_qa.py).

    uvx --from harbor==0.26.0 python harbor_parity/run_codex.py \
        --inputs harbor_parity/inputs --out harbor_parity/runs/run1 \
        --image longmemeval-codex:0.166.0 \
        --job-config <adapter>/run_longmemeval_parity_codex.yaml \
        --task-config <generated tasks>/<any task>/task.toml

OPENAI_API_KEY and OPENAI_BASE_URL must be set, as for Harbor. A host auth.json
is never used. Each question gets <out>/<question_id>/result.json, plus the logs,
answer and token use of every attempt. <out>/hypotheses.jsonl lists the answers
to judge, and <out>/runs.jsonl records the settings and versions of each
invocation. Questions that already have a result.json are skipped, so an
interrupted run can be started again with the same command.
--rerun-invalid runs again the questions without a valid reward, and --rerun-ids
runs the listed ones again; their old directories are moved to <out>/replaced/
first. Ctrl-C or SIGTERM removes the run's containers, which carry the label
longmemeval-parity=<run tag>.
"""

import argparse
import hashlib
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
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import toml
import yaml
from harbor.agents.factory import AgentFactory
from harbor.environments.tar_transfer import copy_via_tar
from harbor.models.agent.context import AgentContext
from harbor.models.job.config import JobConfig
from harbor.models.task.config import TaskConfig
from harbor.models.trial.error_policy import policy_for
from harbor.utils.redaction import scrub_file_text
from harbor.utils.trajectory_utils import load_model_usage_from_trajectory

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
START_ERROR = (
    "EnvironmentStartTimeoutError"  # what Harbor raises when a container fails to start
)
TIMEOUT_ERROR = "AgentTimeoutError"

LABEL = "longmemeval-parity"
USAGE_FIELDS = ("n_input_tokens", "n_cache_tokens", "n_output_tokens", "cost_usd")
q = shlex.quote


def now() -> str:
    return datetime.now(UTC).isoformat()


def load_settings(job_path: Path, task_path: Path) -> SimpleNamespace:
    """The Harbor settings this runner follows, read with Harbor's own models."""
    job = JobConfig.model_validate(yaml.safe_load(job_path.read_text()))
    task = TaskConfig.model_validate_toml(task_path.read_text())
    if len(job.agents) != 1 or job.agents[0].name != "codex":
        raise SystemExit(f"{job_path}: expected exactly one agent, codex")
    agent_config = job.agents[0]
    # Settings that would change what runs in the container, which this runner
    # does not reproduce. The adapter's files set none of them.
    unsupported = {
        "agents[0].env": agent_config.env,
        "agents[0].mcp_servers": agent_config.mcp_servers,
        "agents[0].skills": agent_config.skills,
        "task [environment] env": task.environment.env,
        "task [environment] mcp_servers": task.environment.mcp_servers,
        "task [environment] skills_dir": task.environment.skills_dir,
        "task [agent] user": task.agent.user,
    }
    used = [name for name, value in unsupported.items() if value]
    if used:
        raise SystemExit(f"run_codex.py does not reproduce: {', '.join(used)}")
    kwargs = agent_config.kwargs or {}
    if not kwargs.get("version"):
        raise SystemExit(f"{job_path}: pin the codex version in the agent kwargs")
    if kwargs.get("web_search") != "disabled":
        # Harbor may disable web search for a restricted network; with it off in
        # the kwargs, the network policy cannot change codex's config.
        raise SystemExit(f"{job_path}: set web_search: disabled in the agent kwargs")

    # Trial._compute_agent_timeout_sec and Trial._resolve_timeout_sec.
    base = agent_config.override_timeout_sec or task.agent.timeout_sec
    multiplier = (
        job.agent_timeout_multiplier
        if job.agent_timeout_multiplier is not None
        else job.timeout_multiplier
    )
    timeout_sec = (
        None
        if base is None
        else min(base, agent_config.max_timeout_sec or float("inf")) * multiplier
    )
    return SimpleNamespace(
        job=job,
        task=task,
        agent_config=agent_config,
        timeout_sec=timeout_sec,
        cpus=task.environment.cpus,
        memory_mb=task.environment.memory_mb,
        workdir=task.environment.workdir,
    )


def policy(settings, exception_type: str):
    return policy_for(
        exception_type, settings.job.override_error_policy.get(exception_type)
    )


class Container:
    """One task container, driven through the docker CLI."""

    def __init__(self, name: str, workdir: str | None):
        self.name = name
        self.workdir = workdir

    def exec(self, command, *, env=None, user=None, timeout=None):
        # DockerEnvironment.exec runs `bash -c` in the task's workdir (or the
        # image's WORKDIR when the task sets none), and BaseInstalledAgent._exec
        # adds the pipefail prefix. `-e NAME` takes the value from this process,
        # which keeps keys off the docker command line.
        args = ["docker", "exec"]
        if self.workdir:
            args += ["-w", self.workdir]
        for name in env or {}:
            args += ["-e", name]
        if user is not None:
            args += ["-u", str(user)]
        args += [self.name, "bash", "-c", PIPEFAIL + command]
        return subprocess.run(
            args,
            check=False,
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

    def __init__(self, agent):
        if agent._resolve_auth_json_path() is not None:
            raise SystemExit(
                "Unset CODEX_AUTH_JSON_PATH and CODEX_FORCE_AUTH_JSON: parity runs "
                "use OPENAI_API_KEY, never a host auth.json."
            )
        self.agent = agent
        self.model = agent._resolved_model_name()
        self.cli_flags = agent.build_cli_flags()
        access = agent.model_connection
        # The environment of Codex.run before and after the model credentials
        # are added (the OPENAI_API_KEY branch, without auth.json).
        self.home_env = {"CODEX_HOME": CODEX_HOME, **agent.mcp_header_env.env}
        env = {**self.home_env, **access.env}
        if access.api_key_destination_name != "OPENAI_API_KEY":
            env["OPENAI_API_KEY"] = ""
        if access.api_key_destination_name != "CODEX_API_KEY":
            env["CODEX_API_KEY"] = ""
        self.base_url = agent._resolved_base_url()
        if self.base_url:
            env["OPENAI_BASE_URL"] = self.base_url
        self.env = env
        self.config_toml = toml.dumps(agent._build_effective_config(self.base_url))
        self.auth_env_prefix = (
            "CODEX_API_KEY= "
            if access.api_key_destination_name != "CODEX_API_KEY"
            else ""
        )

    def check(self, container, command, **kwargs):
        result = container.exec(command, **kwargs)
        if result.returncode != 0:
            raise ExecFailed(command, result)
        return result

    def run(self, container: Container, instruction: str, deadline, log: list):
        def remaining():
            if deadline is None:
                return None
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
            env=self.home_env,
            timeout=remaining(),
        )

        env = self.env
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
            f"{self.auth_env_prefix}codex exec "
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
                    (
                        f"mkdir -p {AGENT_LOGS}\n"
                        'if [ -d "$CODEX_HOME/sessions" ]; then\n'
                        f"  rm -rf {AGENT_LOGS}/sessions\n"
                        f'  cp -R "$CODEX_HOME/sessions" {AGENT_LOGS}/sessions\n'
                        "fi"
                    ),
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
        check=False,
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


def agent_usage(agent_dir: Path, settings) -> dict | None:
    """Token use and cost of one attempt, from the codex session logs.

    Harbor's own Codex.populate_context_post_run does the parsing, as in a Harbor
    trial, and also writes the ATIF trajectory.json next to the logs. Input
    tokens include cached ones; the cost comes from litellm's price table.
    """
    if not (agent_dir / "sessions").is_dir():
        return None
    agent = AgentFactory.create_agent_from_config(
        settings.agent_config, logs_dir=agent_dir
    )
    context = AgentContext()
    agent.populate_context_post_run(context)
    usage = {name: getattr(context, name) for name in USAGE_FIELDS}
    by_model = load_model_usage_from_trajectory(agent_dir / "trajectory.json")
    if by_model:
        usage["model_usage"] = {m: u.model_dump() for m, u in by_model.items()}
    return usage


def total_usage(records) -> dict:
    """Sum of the usage of several attempts or questions; None counts as 0."""
    total = {name: 0 for name in USAGE_FIELDS}
    for usage in records:
        for name in USAGE_FIELDS:
            total[name] += (usage or {}).get(name) or 0
    return total


def run_attempt(qid, attempt, adir: Path, args, settings, runner: CodexRun) -> dict:
    adir.mkdir(parents=True)
    container = Container(f"lme-{args.run_tag}-{qid}-a{attempt}", settings.workdir)
    record = {"attempt": attempt, "container": container.name, "started_at": now()}
    log = []
    try:
        try:
            # The compose service Harbor starts: `sh -c "sleep infinity"`, with
            # the task's cpus and memory as limits.
            docker(
                "run", "-d", "--name", container.name,
                "--label", f"{LABEL}={args.run_tag}",
                "--cpus", str(settings.cpus), "--memory", f"{settings.memory_mb}m",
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
        timeout_sec = settings.timeout_sec
        deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
        try:
            runner.run(container, instruction, deadline, log)
            record["exception_type"] = None
        except subprocess.TimeoutExpired:
            record.update(
                exception_type=TIMEOUT_ERROR,
                exception=f"Agent execution timed out after {timeout_sec} seconds",
            )
        except ExecFailed as exc:
            result = SimpleNamespace(
                return_code=exc.result.returncode,
                stdout=exc.result.stdout,
                stderr=exc.result.stderr,
            )
            error = runner.agent._classify_exec_error(exc.command, result)
            record.update(exception_type=type(error).__name__, exception=str(error))
        except Exception as exc:  # noqa: BLE001 - Harbor's policy for unknown errors
            record.update(exception_type=type(exc).__name__, exception=repr(exc))

        # Artifact collection: the answer and the agent logs.
        docker(
            "cp", f"{container.name}:/workspace/answer.txt", str(adir / "answer.txt"),
            check=False,
        )  # fmt: skip
        docker("cp", f"{container.name}:{AGENT_LOGS}", str(adir / "agent"), check=False)
        scrub_logs(adir / "agent")
        try:
            record["agent_usage"] = agent_usage(adir / "agent", settings)
        except Exception as exc:  # noqa: BLE001 - the logs stay for a later look
            record["agent_usage_error"] = repr(exc)
        return record
    finally:
        record["finished_at"] = now()
        record["log"] = log
        (adir / "attempt.json").write_text(json.dumps(record, indent=2) + "\n")
        docker("rm", "-f", container.name, check=False)


def verifier_copy(answer: Path, staging: Path) -> Path:
    """The answer file as Harbor's separate verifier receives it.

    ArtifactHandler skips an artifact whose collected copy does not exist (a
    link is followed) and passes the rest through copy_via_tar, whose tarfile
    data filter drops special files and links that leave the artifact.
    """
    if answer.exists():
        copy_via_tar(answer, staging)
    return staging / answer.name


def grade(final: dict, adir: Path, settings) -> dict:
    """What Harbor would grade, using the adapter's answer rules."""
    exc = final.get("exception_type")
    rule = policy(settings, exc) if exc else None
    graded = rule is None or rule.should_grade
    valid = rule is None or rule.has_valid_reward
    out = {"exception_type": exc, "graded": graded, "valid": graded and valid}
    if not graded:
        return out
    with tempfile.TemporaryDirectory(prefix="verifier-copy-") as staging:
        answer = verifier_copy(adir / "answer.txt", Path(staging))
        raw, status = llm_judge.load_answer(answer)
    if status == "ok":
        hypothesis, tokens, cut = llm_judge.normalize_hypothesis(raw)
        out.update(hypothesis=hypothesis, answer_tokens=tokens, answer_truncated=cut)
        if not hypothesis:
            status = "empty_answer"
    out["answer_status"] = status
    return out


def run_question(item, args, settings, runner) -> dict:
    qid = item["question_id"]
    qdir = args.out / qid
    result_path = qdir / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    if qdir.exists():
        shutil.rmtree(qdir)  # an attempt that was cut off
    retry = settings.job.retry
    attempts = []
    # TrialQueue._execute_trial_with_retries.
    for attempt in range(retry.max_retries + 1):
        if STOP.is_set():
            return None
        record = run_attempt(
            qid, attempt + 1, qdir / f"attempt-{attempt + 1}", args, settings, runner
        )
        if STOP.is_set():
            return None  # interrupted: leave no result, so the question runs again
        attempts.append(record)
        exc = record.get("exception_type")
        if not exc or not retry.is_retryable(exc) or attempt == retry.max_retries:
            break
        time.sleep(
            min(retry.min_wait_sec * retry.wait_multiplier**attempt, retry.max_wait_sec)
        )
    final = attempts[-1]
    result = {
        "question_id": qid,
        "question_type": item["question_type"],
        "attempts": len(attempts),
        "attempt_exceptions": [a.get("exception_type") for a in attempts],
        **grade(final, qdir / f"attempt-{len(attempts)}", settings),
        "exception": final.get("exception"),
        # Harbor's trial result has the usage of the final attempt only.
        "agent_usage": final.get("agent_usage"),
        "agent_usage_all_attempts": total_usage(a.get("agent_usage") for a in attempts),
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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state(path: Path) -> dict | None:
    """The commit of the repository that holds path, and whether it has changes."""

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(path), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )

    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        return None
    return {
        "head": head.stdout.strip(),
        "dirty": bool(git("status", "--porcelain").stdout.strip()),
    }


def inputs_digest(inputs: Path, questions: list[dict]) -> str:
    """One hash over questions.json and every question's input files."""
    digest = hashlib.sha256()
    names = ["questions.json"] + [
        f"{item['question_id']}/{name}"
        for item in questions
        for name in ("history.md", "instruction.md")
    ]
    for name in names:
        digest.update(f"{name}\0{sha256(inputs / name)}\n".encode())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], fromfile_prefix_chars="@"
    )
    parser.add_argument(
        "--inputs", type=Path, required=True, help="prepare_inputs.py output"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--job-config",
        type=Path,
        required=True,
        help="the adapter's parity job yaml, as given to `harbor run -c`",
    )
    parser.add_argument(
        "--task-config",
        type=Path,
        required=True,
        help="task.toml of any task generated by the adapter",
    )
    parser.add_argument(
        "--n-concurrent",
        type=int,
        help="questions at a time; defaults to the job's n_concurrent_trials",
    )
    parser.add_argument(
        "--question-ids", nargs="+", help="run only these questions (or @file)"
    )
    parser.add_argument(
        "--rerun-invalid",
        action="store_true",
        help="run again the questions whose result has no valid reward",
    )
    parser.add_argument(
        "--rerun-ids",
        nargs="+",
        default=[],
        help="run these questions again (or @file)",
    )
    args = parser.parse_args()
    args.run_tag = uuid.uuid4().hex[:8]

    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        if not os.environ.get(name):
            raise SystemExit(f"Set {name} first (the team's key and gateway).")
    settings = load_settings(args.job_config, args.task_config)
    args.n_concurrent = args.n_concurrent or settings.job.n_concurrent_trials
    agent_config = settings.agent_config
    codex_version = agent_config.kwargs["version"]
    found, tool_versions = image_versions(args.image)
    if found != codex_version:
        raise SystemExit(
            f"{args.image} has codex {found}, the job pins {codex_version}"
        )
    agent_logs = Path(tempfile.mkdtemp(prefix="codex-agent-"))
    agent = AgentFactory.create_agent_from_config(agent_config, logs_dir=agent_logs)
    runner = CodexRun(agent)

    all_questions = json.loads((args.inputs / "questions.json").read_text())
    known = {item["question_id"] for item in all_questions}
    unknown = sorted((set(args.question_ids or []) | set(args.rerun_ids)) - known)
    if unknown:
        raise SystemExit(f"not in {args.inputs}/questions.json: {unknown[:10]}")
    questions = all_questions
    if args.question_ids:
        wanted = set(args.question_ids)
        questions = [item for item in questions if item["question_id"] in wanted]
        if not set(args.rerun_ids) <= wanted:
            raise SystemExit("--rerun-ids must be among --question-ids")
    args.out.mkdir(parents=True, exist_ok=True)
    # Old results and logs move to <out>/replaced/: every rerun stays on record.
    moved = []
    for item in questions:
        qdir = args.out / item["question_id"]
        path = qdir / "result.json"
        if not path.exists():
            continue
        invalid = not json.loads(path.read_text())["valid"]
        if item["question_id"] in args.rerun_ids or (args.rerun_invalid and invalid):
            (args.out / "replaced").mkdir(exist_ok=True)
            qdir.rename(args.out / "replaced" / f"{qdir.name}.{args.run_tag}")
            moved.append(item["question_id"])

    run_info = {
        "started_at": now(),
        "run_tag": args.run_tag,
        "argv": sys.argv[1:],
        "image": args.image,
        "image_id": docker(
            "image", "inspect", "-f", "{{.Id}}", args.image
        ).stdout.strip(),
        "codex": found,
        "tool_versions": tool_versions,
        "job_config": {
            "path": str(args.job_config),
            "sha256": sha256(args.job_config),
            "git": git_state(args.job_config.resolve().parent),
        },
        "task_config": {
            "path": str(args.task_config),
            "sha256": sha256(args.task_config),
        },
        "runner_git": git_state(HERE),
        "inputs": {
            "path": str(args.inputs),
            "questions_sha256": sha256(args.inputs / "questions.json"),
            "digest": inputs_digest(args.inputs, all_questions),
        },
        "harbor_environment": str(settings.job.environment.type),
        "model": agent_config.model_name,
        "agent_kwargs": agent_config.kwargs,
        "codex_command_flags": runner.cli_flags,
        "config_toml": runner.config_toml,
        "base_url": runner.base_url,
        "agent_timeout_sec": settings.timeout_sec,
        "cpus": settings.cpus,
        "memory_mb": settings.memory_mb,
        "workdir": settings.workdir,
        "retry": settings.job.retry.model_dump(mode="json"),
        "n_concurrent": args.n_concurrent,
        "harbor": version("harbor"),
        "questions": len(questions),
        "moved_to_replaced": moved,
    }
    with (args.out / "runs.jsonl").open("a") as f:
        f.write(json.dumps(run_info) + "\n")
    print(
        f"{len(questions)} questions, {args.n_concurrent} at a time; codex {found}, "
        f"{agent_config.model_name}, timeout {settings.timeout_sec}s, base URL "
        f"{runner.base_url}" + (f"; moved {len(moved)} to replaced/" if moved else ""),
        flush=True,
    )

    signal.signal(signal.SIGTERM, interrupt)
    pool = ThreadPoolExecutor(max_workers=args.n_concurrent)
    try:
        results = list(
            pool.map(lambda item: run_question(item, args, settings, runner), questions)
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
    spent = total_usage(r.get("agent_usage_all_attempts") for r in all_results)
    print(
        f"Agent tokens over {len(all_results)} questions, all attempts: "
        f"{spent['n_input_tokens']:,} input ({spent['n_cache_tokens']:,} cached), "
        f"{spent['n_output_tokens']:,} output, about ${spent['cost_usd']:.2f}"
    )
    invalid = [r["question_id"] for r in results if not r["valid"]]
    print(
        f"{len(results)} questions, {len(invalid)} without a valid reward"
        + (f" (run again with --rerun-invalid): {invalid[:10]}" if invalid else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
