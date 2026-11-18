"""Score parity runs over one fixed question list, the same way on both sides.

    python harbor_parity/score.py --questions harbor_parity/inputs/questions.json \
        --original harbor_parity/runs/run1 harbor_parity/runs/run2 \
        --harbor jobs/<job 1> jobs/<job 2> [--regrade jobs/<regrade job> ...] \
        [--judge gpt-4o] [--json scores.json] [--results-dir results_collection]

A run's score is its accuracy over every question in --questions. A question
with no usable answer (none written, empty, or a link) counts as 0. A question
without a valid result (an infrastructure or judge failure, or one that never
ran) is listed instead and leaves the run without a score, so that it can be run
or graded again first. Neither Harbor's job mean nor evaluate_qa.py's accuracy is
used: the first drops invalid trials and the second averages only the answers it
was given.

--original takes run_codex.py output directories judged with evaluate.py. A label
counts only if it was given to the answer that is in the question's result.json
now. --harbor takes Harbor job directories. A --regrade job (from `harbor job
regrade`) fills in the questions without a valid reward in the job it was made
from, matched by job id; it never replaces a valid reward.

Each run also gets the task-averaged accuracy (the mean over question types) and
the abstention accuracy, as print_qa_metrics.py reports them. It also gets a
count of exception types and answer statuses, the judge model names the API
reported, and the answers scored 0 after an agent error whose message looks like
a connection failure. --results-dir writes one file per run,
result_{original,harbor}_trial{N}.json, for the parity upload. Needs only the
standard library.
"""

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

INVALID = None  # a question without a valid reward
# Agent errors that Harbor grades as they are (a valid reward) although the
# cause may be the connection to the API rather than the model.
CONNECTION_ERROR = re.compile(
    r"stream disconnected|error sending request|exceeded retry limit|"
    r"connection (?:refused|reset|closed)|unexpected status 5\d\d",
    re.IGNORECASE,
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_original(run_dir: Path, judge: str) -> dict:
    labels = {
        entry["question_id"]: entry
        for entry in read_jsonl(run_dir / f"hypotheses.jsonl.eval-results-{judge}")
    }
    # evaluate.py's request log; the last request for a question gave its label.
    reported = {
        record.get("question_id"): record.get("model")
        for record in read_jsonl(run_dir / f"hypotheses.jsonl.eval-log-{judge}.jsonl")
    }
    out = {}
    for path in run_dir.glob("*/result.json"):
        result = json.loads(path.read_text())
        qid = result["question_id"]
        entry = {
            "exception_type": result.get("exception_type"),
            "exception_message": result.get("exception"),
            "answer_status": result.get("answer_status"),
            "attempts": result.get("attempts"),
            "attempt_exceptions": result.get("attempt_exceptions") or [],
            "judge_model": None,
            "why": None,
        }
        label = labels.get(qid)
        if not result["valid"]:
            entry.update(reward=INVALID, why=result.get("exception_type") or "invalid")
        elif result.get("answer_status") != "ok":
            entry["reward"] = 0
        elif label is None:
            entry.update(reward=INVALID, why="not judged")
        elif label.get("hypothesis") != result.get("hypothesis"):
            entry.update(reward=INVALID, why="the label is for an older answer")
        else:
            entry.update(
                reward=int(label["autoeval_label"]["label"]),
                judge_model=reported.get(qid),
            )
        out[qid] = entry
    replaced = run_dir / "replaced"
    return {
        "questions": out,
        "replaced": len(list(replaced.iterdir())) if replaced.is_dir() else 0,
    }


def trial_results(job_dir: Path) -> dict:
    out = {}
    for path in job_dir.glob("*/result.json"):
        result = json.loads(path.read_text())
        name = result["task_name"]  # longmemeval/longmemeval-<variant>__<question_id>
        qid = name.split("__", 1)[1]
        if qid in out:
            raise SystemExit(f"{job_dir}: more than one trial for {name}")
        info = result.get("exception_info") or {}
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        details_path = path.parent / "verifier" / "grading_details.json"
        details = json.loads(details_path.read_text()) if details_path.exists() else {}
        status = details.get("status")
        entry = {
            "exception_type": info.get("exception_type"),
            "exception_message": info.get("exception_message"),
            # The verifier's "graded" is an answer that reached the judge.
            "answer_status": "ok" if status == "graded" else status,
            "attempts": None,  # Harbor deletes the trials it retries
            "attempt_exceptions": [],
            "judge_model": (details.get("judge_call") or {}).get("model"),
            "trial": path.parent.name,
            "why": None,
        }
        if result.get("reward_valid") and "reward" in rewards:
            entry["reward"] = rewards["reward"]
        else:
            entry.update(reward=INVALID, why=info.get("exception_type") or "no reward")
        out[qid] = entry
    return out


def job_id(job_dir: Path) -> str:
    return json.loads((job_dir / "result.json").read_text())["id"]


def load_harbor(job_dir: Path, regrades: list[Path]) -> dict:
    results = trial_results(job_dir)
    me = job_id(job_dir)
    filled = []
    for regrade in regrades:
        config = json.loads((regrade / "config.json").read_text())
        if not any(s.get("job_id") == me for s in config.get("source_jobs") or []):
            continue
        for qid, entry in trial_results(regrade).items():
            if (
                qid in results
                and results[qid]["reward"] is INVALID
                and entry["reward"] is not INVALID
            ):
                results[qid] = entry
                filled.append(qid)
    return {"questions": results, "regraded": sorted(filled)}


def mean_or_none(values: list) -> float | None:
    return statistics.fmean(values) if values and None not in values else None


def summarize(name: str, run: dict, questions: list[dict]) -> dict:
    entries = run["questions"]
    ids = [q["question_id"] for q in questions]
    missing = [qid for qid in ids if qid not in entries]
    invalid = {
        qid: entries[qid]["why"]
        for qid in ids
        if qid in entries and entries[qid]["reward"] is INVALID
    }
    complete = not missing and not invalid
    scored = {qid: (entries.get(qid) or {}).get("reward") for qid in ids}
    by_type = {}
    for q in questions:
        by_type.setdefault(q["question_type"], []).append(scored[q["question_id"]])
    type_accuracy = {t: mean_or_none(v) for t, v in sorted(by_type.items())}
    present = [entries[qid] for qid in ids if qid in entries]
    connection = sorted(
        qid
        for qid in ids
        if qid in entries
        and entries[qid]["reward"] == 0
        and entries[qid]["exception_type"]
        and CONNECTION_ERROR.search(entries[qid]["exception_message"] or "")
    )
    retried = [e for e in present if (e["attempts"] or 1) > 1]
    return {
        "run": name,
        "complete": complete,
        "accuracy": mean_or_none(list(scored.values())),
        "task_averaged_accuracy": (
            statistics.fmean(type_accuracy.values()) if complete else None
        ),
        "abstention_accuracy": mean_or_none(
            [scored[qid] for qid in ids if "_abs" in qid]
        ),
        "abstention_questions": sum("_abs" in qid for qid in ids),
        "correct": sum(r for r in scored.values() if r is not None),
        "questions": len(ids),
        "missing": missing,
        "invalid": invalid,
        "by_type": type_accuracy,
        "per_question": scored,
        "diagnostics": {
            "exceptions": dict(Counter(e["exception_type"] or "none" for e in present)),
            "answer_status": dict(Counter(str(e["answer_status"]) for e in present)),
            "judge_models": dict(
                Counter(e["judge_model"] for e in present if e["judge_model"])
            ),
            "scored_0_after_connection_errors": connection,
            "attempts": sum(e["attempts"] for e in present if e["attempts"]) or None,
            "questions_retried": len(retried),
            "retried_exceptions": dict(
                Counter(x for e in retried for x in e["attempt_exceptions"][:-1])
            ),
            "moved_to_replaced": run.get("replaced"),
            "filled_by_regrade": run.get("regraded"),
        },
    }


def mean_sem(values: list[float]) -> tuple[float, float | None]:
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, None
    return mean, statistics.stdev(values) / math.sqrt(len(values))


def pct(value) -> str:
    return "n/a" if value is None else f"{100 * value:.2f}%"


def print_run(side: str, run: dict) -> None:
    if run["complete"]:
        status = (
            f"{pct(run['accuracy'])} ({run['correct']:g}/{run['questions']}); "
            f"task-averaged {pct(run['task_averaged_accuracy'])}, abstention "
            f"{pct(run['abstention_accuracy'])} ({run['abstention_questions']})"
        )
    else:
        status = (
            f"incomplete: {len(run['missing'])} not run, "
            f"{len(run['invalid'])} without a valid reward"
        )
    print(f"{side:8} {run['run']}: {status}")
    for qid, why in list(run["invalid"].items())[:10]:
        print(f"           {qid}: {why}")
    d = run["diagnostics"]
    print(f"           exceptions {d['exceptions']}; answers {d['answer_status']}")
    print(f"           judge model reported {d['judge_models'] or 'unknown'}")
    if d["attempts"]:
        print(
            f"           {d['attempts']} attempts, {d['questions_retried']} questions "
            f"retried {d['retried_exceptions'] or ''}; "
            f"{d['moved_to_replaced']} earlier results in replaced/"
        )
    if d["filled_by_regrade"]:
        print(f"           {len(d['filled_by_regrade'])} rewards from regrade jobs")
    if d["scored_0_after_connection_errors"]:
        ids = d["scored_0_after_connection_errors"]
        print(f"           scored 0 after a connection error: {len(ids)} {ids[:5]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--original", type=Path, nargs="*", default=[])
    parser.add_argument("--harbor", type=Path, nargs="*", default=[])
    parser.add_argument("--regrade", type=Path, nargs="*", default=[])
    parser.add_argument("--judge", default="gpt-4o", help="evaluate_qa.py metric model")
    parser.add_argument("--json", type=Path, help="write the full results here")
    parser.add_argument(
        "--results-dir", type=Path, help="write result_<side>_trial<N>.json here"
    )
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text())
    sides = {
        "original": [
            summarize(d.name, load_original(d, args.judge), questions)
            for d in args.original
        ],
        "harbor": [
            summarize(d.name, load_harbor(d, args.regrade), questions)
            for d in args.harbor
        ],
    }
    report = {"questions": len(questions), "sides": {}}
    for side, runs in sides.items():
        for run in runs:
            print_run(side, run)
        scores = [100 * run["accuracy"] for run in runs if run["complete"]]
        if runs and len(scores) == len(runs):
            mean, sem = mean_sem(scores)
            text = f"{mean:.2f} ± {sem:.4f}" if sem is not None else f"{mean:.2f}"
            print(f"{side:8} mean ± sample SEM over {len(scores)} runs: {text}")
            print(f"{side:8} range: {min(scores):.2f} to {max(scores):.2f}")
            report["sides"][side] = {"runs": scores, "mean": mean, "sem": sem}

    both = report["sides"]
    if "original" in both and "harbor" in both:
        o, h = both["original"]["runs"], both["harbor"]["runs"]
        overlap = max(min(o), min(h)) <= min(max(o), max(h))
        print(f"Run-score ranges overlap: {overlap}")
        # Per-question solve rates, for the overlap analysis in the adapter guide.
        rate = {
            side: {
                q["question_id"]: statistics.fmean(
                    run["per_question"][q["question_id"]] for run in sides[side]
                )
                for q in questions
            }
            for side in ("original", "harbor")
        }
        only = {
            side: sorted(
                qid
                for qid in rate[side]
                if rate[side][qid] > 0 and rate[other][qid] == 0
            )
            for side, other in (("original", "harbor"), ("harbor", "original"))
        }
        print(
            f"Solved in some run on one side only: original {len(only['original'])}, "
            f"harbor {len(only['harbor'])}"
        )
        report.update(overlap=overlap, solved_on_one_side_only=only)

    if args.json:
        report["runs"] = sides
        args.json.write_text(json.dumps(report, indent=1) + "\n")
    if args.results_dir:
        args.results_dir.mkdir(parents=True, exist_ok=True)
        for side, runs in sides.items():
            for n, run in enumerate(runs, 1):
                path = args.results_dir / f"result_{side}_trial{n}.json"
                path.write_text(
                    json.dumps({"side": side, "trial": n, **run}, indent=1) + "\n"
                )
    incomplete = any(not run["complete"] for runs in sides.values() for run in runs)
    return 1 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
