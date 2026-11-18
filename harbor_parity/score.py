"""Score parity runs over one fixed question list, the same way on both sides.

A run's score is its accuracy over every question in --questions. A question
with no usable answer (none written, empty, or a link) counts as 0. A question
with no valid result (an infrastructure or judge failure, or one that never ran)
is listed instead, so it can be run or graded again before the run is reported.
Neither Harbor's job mean nor evaluate_qa.py's accuracy is used: the first drops
invalid trials and the second averages only the answers it was given.

    python harbor_parity/score.py --questions harbor_parity/inputs/questions.json \
        --original harbor_parity/runs/run1 harbor_parity/runs/run2 \
        --harbor jobs/<job 1> jobs/<job 2> [--regrade jobs/<regrade job>] \
        [--judge gpt-4o] [--json scores.json]

--original takes run_codex.py output directories whose hypotheses.jsonl has been
judged with src/evaluation/evaluate_qa.py. --harbor takes Harbor job
directories; a --regrade job (from `harbor job regrade`) replaces the results of
the job it was made from, matched by job id. Needs only the standard library.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

INVALID = None  # a question without a valid reward


def load_original(run_dir: Path, judge: str) -> dict:
    labels = {}
    judged = run_dir / f"hypotheses.jsonl.eval-results-{judge}"
    if judged.exists():
        for line in judged.read_text().splitlines():
            entry = json.loads(line)
            labels[entry["question_id"]] = entry["autoeval_label"]["label"]
    rewards, why = {}, {}
    for path in run_dir.glob("*/result.json"):
        result = json.loads(path.read_text())
        qid = result["question_id"]
        if not result["valid"]:
            rewards[qid], why[qid] = INVALID, result["exception_type"]
        elif result.get("answer_status") != "ok":
            rewards[qid] = 0
        elif qid in labels:
            rewards[qid] = int(labels[qid])
        else:
            rewards[qid], why[qid] = INVALID, "not judged"
    return {"rewards": rewards, "why": why}


def trial_results(job_dir: Path) -> dict:
    out = {}
    for path in job_dir.glob("*/result.json"):
        result = json.loads(path.read_text())
        name = result["task_name"]  # longmemeval/longmemeval-<variant>__<question_id>
        qid = name.split("__", 1)[1]
        if qid in out:
            raise SystemExit(f"{job_dir}: more than one trial for {name}")
        exception = (result.get("exception_info") or {}).get("exception_type")
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        if result.get("reward_valid") and "reward" in rewards:
            out[qid] = (rewards["reward"], None)
        else:
            out[qid] = (INVALID, exception or "no reward")
    return out


def job_id(job_dir: Path) -> str:
    return json.loads((job_dir / "result.json").read_text())["id"]


def load_harbor(job_dir: Path, regrades: list[Path]) -> dict:
    results = trial_results(job_dir)
    me = job_id(job_dir)
    for regrade in regrades:
        sources = (
            json.loads((regrade / "config.json").read_text()).get("source_jobs") or []
        )
        if any(source.get("job_id") == me for source in sources):
            results.update(trial_results(regrade))
    return {
        "rewards": {qid: reward for qid, (reward, _) in results.items()},
        "why": {qid: why for qid, (_, why) in results.items() if why},
    }


def summarize(name: str, run: dict, questions: list[dict]) -> dict:
    rewards = run["rewards"]
    missing = [q["question_id"] for q in questions if q["question_id"] not in rewards]
    invalid = {
        q["question_id"]: run["why"].get(q["question_id"], "")
        for q in questions
        if q["question_id"] in rewards and rewards[q["question_id"]] is INVALID
    }
    scored = [rewards.get(q["question_id"]) for q in questions]
    complete = not missing and not invalid
    by_type = {}
    for q, reward in zip(questions, scored, strict=True):
        by_type.setdefault(q["question_type"], []).append(reward)
    return {
        "run": name,
        "complete": complete,
        "accuracy": sum(scored) / len(questions) if complete else None,
        "correct": sum(r for r in scored if r is not None),
        "questions": len(questions),
        "missing": missing,
        "invalid": invalid,
        "by_type": {
            t: (sum(v) / len(v) if None not in v else None)
            for t, v in sorted(by_type.items())
        },
        "per_question": {
            q["question_id"]: r for q, r in zip(questions, scored, strict=True)
        },
    }


def mean_sem(values: list[float]) -> tuple[float, float | None]:
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, None
    return mean, statistics.stdev(values) / math.sqrt(len(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--original", type=Path, nargs="*", default=[])
    parser.add_argument("--harbor", type=Path, nargs="*", default=[])
    parser.add_argument("--regrade", type=Path, nargs="*", default=[])
    parser.add_argument("--judge", default="gpt-4o", help="evaluate_qa.py metric model")
    parser.add_argument("--json", type=Path, help="write the full results here")
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text())
    sides = {
        "original": [
            summarize(str(d), load_original(d, args.judge), questions)
            for d in args.original
        ],
        "harbor": [
            summarize(str(d), load_harbor(d, args.regrade), questions)
            for d in args.harbor
        ],
    }
    report = {"questions": len(questions), "sides": {}}
    for side, runs in sides.items():
        for run in runs:
            status = (
                f"{100 * run['accuracy']:.2f}% ({run['correct']:g}/{run['questions']})"
                if run["complete"]
                else f"incomplete: {len(run['missing'])} not run, "
                f"{len(run['invalid'])} without a valid reward"
            )
            print(f"{side:8} {run['run']}: {status}")
            for qid, why in list(run["invalid"].items())[:10]:
                print(f"           {qid}: {why}")
        scores = [100 * run["accuracy"] for run in runs if run["complete"]]
        if runs and len(scores) == len(runs):
            mean, sem = mean_sem(scores)
            text = f"{mean:.2f} ± {sem:.2f}" if sem is not None else f"{mean:.2f}"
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
    incomplete = any(not run["complete"] for runs in sides.values() for run in runs)
    return 1 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
