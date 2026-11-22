"""Judge a run's answers with LongMemEval's own src/evaluation/evaluate_qa.py.

    python harbor_parity/evaluate.py harbor_parity/runs/run1 \
        --ref data/longmemeval_s_cleaned.json [--metric-model gpt-4o] \
        [--judge-model gpt-4o]

evaluate_qa.py runs unmodified, so its prompts, request settings and yes/no rule
decide every label. This wrapper adds only what a parity run needs around it:

- It judges only the answers in <run>/hypotheses.jsonl that have no label yet,
  or whose answer changed since they were labelled, and merges the new labels
  into <run>/hypotheses.jsonl.eval-results-<metric model>. Run alone,
  evaluate_qa.py judges every answer again and overwrites that file.
- --judge-model sends the requests under another model name than evaluate_qa.py's
  own, such as gpt-4o-2024-08-06 for the metric model gpt-4o, which the Harbor
  team's API gateway does not serve. It defaults to LONGMEMEVAL_JUDGE_MODEL.
  Without either, --metric-model gpt-4o uses the Harbor verifier's default judge
  (llm_judge.DEFAULT_JUDGE_MODEL), so both sides ask for the same judge, and
  other metric models keep evaluate_qa.py's names.
- A request refused with a client error (400, 401, 403, 404, 422) stops the run
  at once, and so do --max-failures failed tries in a row on one request.
  evaluate_qa.py retries every API error without a limit. The labels judged
  before the stop are kept, so the same command continues the run.
- Each request's reported model, system_fingerprint and token use are appended to
  <run>/hypotheses.jsonl.eval-log-<metric model>.jsonl, and evaluate_qa.py's
  console output to <run>/hypotheses.jsonl.eval-stdout-<metric model>.txt.

Run it with requirements.txt installed. OPENAI_API_KEY and OPENAI_BASE_URL come
from the environment, where evaluate_qa.py's OpenAI client reads them. Exits 1
if some answer is still without a label.
"""

import argparse
import contextlib
import io
import json
import os
import runpy
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import openai
from openai.resources.chat.completions import Completions

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_judge

ROOT = Path(__file__).resolve().parents[1]
EVALUATE_QA = ROOT / "src" / "evaluation" / "evaluate_qa.py"
TRANSIENT_STATUS = (408, 409, 429)  # the client errors the OpenAI SDK retries


class JudgeStopped(Exception):
    """Not an openai.APIError, so evaluate_qa.py's backoff does not retry it."""


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def now() -> str:
    return datetime.now(UTC).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_references(path: Path) -> list[dict]:
    # The same two formats evaluate_qa.py accepts.
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return read_jsonl(path)


def patch_requests(judge_model, max_failures, order, log_file):
    """Wrap the SDK's chat completion call; returns a function that undoes it."""
    original = Completions.create
    state = {"failures": 0, "done": 0}

    def failed(exc):
        state["failures"] += 1
        print(
            f"Judge request failed ({exc!r}); try {state['failures']} of {max_failures}",
            file=sys.stderr,
            flush=True,
        )
        if state["failures"] >= max_failures:
            raise JudgeStopped(f"{max_failures} failed tries in a row, last {exc!r}")

    def create(self, *args, **kwargs):
        requested = kwargs.get("model")
        if judge_model:
            kwargs["model"] = judge_model
        try:
            completion = original(self, *args, **kwargs)
        except openai.APIStatusError as exc:
            if exc.status_code < 500 and exc.status_code not in TRANSIENT_STATUS:
                raise JudgeStopped(f"the judge request was refused: {exc!r}") from exc
            failed(exc)
            raise
        except openai.APIError as exc:  # connection errors and timeouts
            failed(exc)
            raise
        state["failures"] = 0
        # evaluate_qa.py judges the answers one at a time, in file order.
        qid = order[state["done"]] if state["done"] < len(order) else None
        state["done"] += 1
        usage = completion.usage
        record = {
            "question_id": qid,
            "time": now(),
            "requested_model": requested,
            "sent_model": kwargs.get("model"),
            "model": completion.model,
            "system_fingerprint": getattr(completion, "system_fingerprint", None),
            "usage": None
            if usage is None
            else {
                name: getattr(usage, name, None)
                for name in ("prompt_tokens", "completion_tokens", "total_tokens")
            },
            "content": completion.choices[0].message.content,
        }
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()
        return completion

    Completions.create = create

    def restore():
        Completions.create = original

    return restore


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path, help="a run_codex.py output directory")
    parser.add_argument(
        "--ref", type=Path, required=True, help="the LongMemEval data file"
    )
    parser.add_argument("--metric-model", default="gpt-4o", help="as evaluate_qa.py")
    parser.add_argument(
        "--judge-model", default=os.environ.get("LONGMEMEVAL_JUDGE_MODEL") or None
    )
    parser.add_argument("--max-failures", type=int, default=8)
    args = parser.parse_args()
    if not args.judge_model and args.metric_model == "gpt-4o":
        args.judge_model = llm_judge.DEFAULT_JUDGE_MODEL

    zoo = runpy.run_path(str(EVALUATE_QA), run_name="evaluate_qa")["model_zoo"]
    if args.metric_model not in zoo:
        raise SystemExit(f"evaluate_qa.py has no metric model {args.metric_model}")
    hyp_file = args.run_dir / "hypotheses.jsonl"
    suffix = f"eval-results-{args.metric_model}"
    result_file = Path(f"{hyp_file}.{suffix}")
    log_path = Path(f"{hyp_file}.eval-log-{args.metric_model}.jsonl")
    stdout_path = Path(f"{hyp_file}.eval-stdout-{args.metric_model}.txt")

    hypotheses = read_jsonl(hyp_file)
    current = {entry["question_id"]: entry for entry in hypotheses}
    labelled = (
        {entry["question_id"]: entry for entry in read_jsonl(result_file)}
        if result_file.exists()
        else {}
    )
    kept = {
        qid: entry
        for qid, entry in labelled.items()
        if qid in current and entry.get("hypothesis") == current[qid]["hypothesis"]
    }
    dropped = sorted(set(labelled) - set(kept))
    pending = [entry for entry in hypotheses if entry["question_id"] not in kept]
    print(
        f"{len(hypotheses)} answers: {len(kept)} judged before, {len(pending)} to judge"
        + (
            f"; dropping {len(dropped)} labels of changed or gone answers"
            if dropped
            else ""
        ),
        flush=True,
    )

    new, error = {}, None
    if pending:
        known = {entry["question_id"] for entry in read_references(args.ref)}
        order = [
            entry["question_id"] for entry in pending if entry["question_id"] in known
        ]
        with tempfile.TemporaryDirectory(dir=args.run_dir, prefix=".evaluate-") as tmp:
            pending_file = Path(tmp) / "hypotheses.jsonl"
            pending_file.write_text("".join(json.dumps(e) + "\n" for e in pending))
            with log_path.open("a") as log_file, stdout_path.open("a") as out:
                out.write(f"=== {now()}: evaluate_qa.py on {len(pending)} answers\n")
                restore = patch_requests(
                    args.judge_model, args.max_failures, order, log_file
                )
                saved_argv = sys.argv
                sys.argv = [
                    str(EVALUATE_QA),
                    args.metric_model,
                    str(pending_file),
                    str(args.ref),
                ]
                try:
                    with contextlib.redirect_stdout(Tee(sys.stdout, out)):
                        runpy.run_path(str(EVALUATE_QA), run_name="__main__")
                except JudgeStopped as exc:
                    error = str(exc)
                except SystemExit as exc:  # evaluate_qa.py exits on bad arguments
                    error = f"evaluate_qa.py exited ({exc.code})"
                finally:
                    sys.argv = saved_argv
                    restore()
            partial = Path(f"{pending_file}.{suffix}")
            if partial.exists():
                new = {entry["question_id"]: entry for entry in read_jsonl(partial)}

    merged = [
        new.get(entry["question_id"]) or kept.get(entry["question_id"])
        for entry in hypotheses
    ]
    merged = [entry for entry in merged if entry is not None]
    if dropped and result_file.exists():
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(
            result_file, result_file.with_name(f"{result_file.name}.{stamp}.bak")
        )
    if new or dropped or not result_file.exists():
        staging = result_file.with_name(result_file.name + ".tmp")
        staging.write_text("".join(json.dumps(entry) + "\n" for entry in merged))
        staging.replace(result_file)
    missing = len(hypotheses) - len(merged)
    print(
        f"Judged {len(new)} now; {len(merged)} of {len(hypotheses)} answers have a "
        f"label in {result_file.name}"
        + (f", {missing} still without one" if missing else "")
    )
    if error:
        print(f"Stopped: {error}", file=sys.stderr)
    return 1 if error or missing else 0


if __name__ == "__main__":
    sys.exit(main())
