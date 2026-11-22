"""Judge answers with the adapter verifier's own code, outside Harbor.

    python harbor_parity/judge_answers.py --tasks <generated tasks> \
        --out oracle-check.jsonl [--rounds 3]
    python harbor_parity/judge_answers.py --tasks <generated tasks> \
        --answers harbor_parity/runs/run1/hypotheses.jsonl --rounds 1 \
        --labels harbor_parity/runs/run1/hypotheses.jsonl.eval-results-gpt-4o \
        --out replay-run1.jsonl

Each answer goes through llm_judge.grade, the function the verifier runs in a
task (llm_judge.py here is a byte-identical copy of the adapter's), with the
answer taken from the task's solve.sh or from --answers instead of
/workspace/answer.txt. The prompt, the request settings, the answer cut and the
yes/no rule are the verifier's.

- Oracle check: without --answers, each answer is what the task's solve.sh
  writes, judged --rounds times before the one Harbor oracle run. A question not
  judged yes every time needs another oracle answer.
- Judge replay: --answers takes a run_codex.py hypotheses.jsonl, and --labels
  evaluate.py's labels for the same run. It counts how often the verifier's label
  matches evaluate_qa.py's on the same answer.

It first checks that each task's tests/llm_judge.py is this llm_judge.py, byte
for byte, and that the default judge in its task.toml is
llm_judge.DEFAULT_JUDGE_MODEL, the default of this script and of evaluate.py.

Every judged answer and round is a line in --out, so the same command continues
an interrupted run. The first judge error stops the run. OPENAI_API_KEY,
OPENAI_BASE_URL and LONGMEMEVAL_JUDGE_MODEL are read as the verifier reads them.
Use the verifier's versions: uv run --no-project --with openai==3.42.1
--with tiktoken==0.14.0 python harbor_parity/judge_answers.py ...
"""

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_judge

ORACLE = re.compile(
    r"<<'LONGMEMEVAL_ORACLE_EOF'\n(.*?)\nLONGMEMEVAL_ORACLE_EOF(?:\n|$)", re.DOTALL
)
# The verifier's judge when LONGMEMEVAL_JUDGE_MODEL is not set.
TASK_JUDGE = re.compile(
    r'^JUDGE_MODEL = "\$\{LONGMEMEVAL_JUDGE_MODEL:-([^}"]*)\}"$', re.MULTILINE
)

# grade() reads /workspace/answer.txt through load_answer(); give it this
# thread's answer instead.
_answer = threading.local()
llm_judge.load_answer = lambda: (_answer.raw, "ok")


def oracle_answer(task: Path) -> bytes:
    """The bytes the task's solve.sh writes to /workspace/answer.txt."""
    m = ORACLE.search((task / "solution" / "solve.sh").read_text(encoding="utf-8"))
    if not m:
        sys.exit(f"{task}: no oracle answer in solution/solve.sh")
    return (m.group(1) + "\n").encode("utf-8")


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def judge(truth: dict, raw: bytes, judge_model: str) -> tuple[bool, dict]:
    _answer.raw = raw
    details = {}
    return llm_judge.grade(truth, judge_model, details), details


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument(
        "--answers",
        type=Path,
        help="a run_codex.py hypotheses.jsonl (default: each task's oracle answer)",
    )
    parser.add_argument(
        "--labels", type=Path, help="with --answers: evaluate.py's results file"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--judge-model",
        default=os.environ.get("LONGMEMEVAL_JUDGE_MODEL")
        or llm_judge.DEFAULT_JUDGE_MODEL,
    )
    parser.add_argument("--n-concurrent", type=int, default=8)
    args = parser.parse_args()
    if args.labels and not args.answers:
        parser.error("--labels needs --answers")
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("Set OPENAI_API_KEY, and OPENAI_BASE_URL for a gateway.")

    verifier = Path(llm_judge.__file__).read_bytes()
    tasks = {}
    for task in sorted(p for p in args.tasks.iterdir() if p.is_dir()):
        if (task / "tests" / "llm_judge.py").read_bytes() != verifier:
            sys.exit(f"{task}: tests/llm_judge.py is not {llm_judge.__file__}")
        default = TASK_JUDGE.search((task / "task.toml").read_text(encoding="utf-8"))
        if not default or default.group(1) != llm_judge.DEFAULT_JUDGE_MODEL:
            sys.exit(
                f"{task}: the default judge in task.toml is not "
                f"{llm_judge.DEFAULT_JUDGE_MODEL!r}"
            )
        truth = json.loads(
            (task / "tests" / "ground_truth.json").read_text(encoding="utf-8")
        )
        tasks[truth["question_id"]] = (task, truth)
    if args.answers:
        answers = {
            row["question_id"]: row["hypothesis"].encode("utf-8")
            for row in read_jsonl(args.answers)
        }
        unknown = sorted(set(answers) - set(tasks))
        if unknown:
            sys.exit(f"Not among the tasks: {', '.join(unknown)}")
    else:
        answers = {qid: oracle_answer(task) for qid, (task, _) in tasks.items()}

    def judged() -> dict:
        """(question_id, round) -> line in --out, for the current answers."""
        return {
            (row["question_id"], row["round"]): row
            for row in read_jsonl(args.out)
            if row["question_id"] in answers
            and row["answer_sha256"] == sha(answers[row["question_id"]])
            and row["round"] <= args.rounds
        }

    done = judged()
    todo = [
        (qid, n)
        for qid in answers
        for n in range(1, args.rounds + 1)
        if (qid, n) not in done
    ]
    print(
        f"{len(answers)} answers x {args.rounds} rounds, judge {args.judge_model!r}: "
        f"{len(done)} judged before, {len(todo)} to judge"
    )
    stop, lock = None, threading.Lock()
    with (
        ThreadPoolExecutor(args.n_concurrent) as pool,
        args.out.open("a", encoding="utf-8") as log,
    ):
        futures = {
            pool.submit(judge, tasks[qid][1], answers[qid], args.judge_model): (qid, n)
            for qid, n in todo
        }
        for fut in as_completed(futures):
            if fut.cancelled():
                continue
            qid, n = futures[fut]
            try:
                label, details = fut.result()
            except Exception as exc:  # noqa: BLE001 - reported, and the run stops
                if stop is None:
                    stop = f"{qid} round {n}: {exc!r}"
                    for f in futures:
                        f.cancel()
                continue
            row = {
                "question_id": qid,
                "round": n,
                "question_type": tasks[qid][1]["question_type"],
                "answer_sha256": sha(answers[qid]),
                "judge_model": args.judge_model,
                "status": details["status"],
                "label": label,
                "judge_response": details.get("judge_response"),
                "judge_call": details.get("judge_call"),
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            with lock:
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()

    done = judged()
    by_question = {}
    for (qid, _), row in done.items():
        by_question.setdefault(qid, []).append(row)
    complete = {
        qid: rows for qid, rows in by_question.items() if len(rows) == args.rounds
    }
    yes_every_time = [
        q for q, rows in complete.items() if all(r["label"] for r in rows)
    ]
    not_yes = sorted(set(complete) - set(yes_every_time))
    print(
        f"{len(complete)} of {len(answers)} answers judged {args.rounds} times: "
        f"{len(yes_every_time)} yes every time, {len(not_yes)} not"
    )
    for qid in not_yes:
        rows = sorted(complete[qid], key=lambda r: r["round"])
        replies = [r["judge_response"] or r["status"] for r in rows]
        print(f"  {qid} ({rows[0]['question_type']}): {replies}")
    counts = Counter(rows[0]["question_type"] for rows in complete.values())
    yes_counts = Counter(complete[q][0]["question_type"] for q in yes_every_time)
    for qtype in sorted(counts):
        print(f"  {qtype}: {yes_counts[qtype]}/{counts[qtype]} yes every time")
    calls = [r["judge_call"] for r in done.values() if r["judge_call"]]
    print(
        "reported judge models:",
        dict(Counter(c["model"] for c in calls)),
        "| tokens in/out:",
        sum((c["usage"] or {}).get("prompt_tokens") or 0 for c in calls),
        sum((c["usage"] or {}).get("completion_tokens") or 0 for c in calls),
    )

    if args.labels:
        upstream = {
            row["question_id"]: row["autoeval_label"]["label"]
            for row in read_jsonl(args.labels)
            if row["question_id"] in answers
            and row["hypothesis"].encode("utf-8") == answers[row["question_id"]]
        }
        pairs = [
            (r["question_id"], r["round"], r["label"], upstream[r["question_id"]])
            for r in done.values()
            if r["question_id"] in upstream
        ]
        differ = sorted((q, n) for q, n, ours, theirs in pairs if ours != theirs)
        print(
            f"labels compared with evaluate_qa.py: {len(pairs) - len(differ)} of "
            f"{len(pairs)} agree; {len(answers) - len(upstream)} answers have no "
            "evaluate_qa.py label for the same text"
        )
        for qid, n in differ:
            print(f"  differ: {qid} round {n}")

    if stop:
        print(f"Stopped: {stop}. The same command continues the run.")
    return 0 if not stop and len(complete) == len(answers) else 1


if __name__ == "__main__":
    sys.exit(main())
