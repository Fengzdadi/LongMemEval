"""score.py on synthetic runs of both sides; needs only the standard library.

    python harbor_parity/tests/test_score.py

Checks the run scores, the sample SEM, the range overlap, the questions solved on
one side only, the task-averaged and abstention accuracy, invalid and stale
results, regrade jobs filling only what is invalid, the connection-error list,
the per-run result files, and a job with two trials of one question.
"""

import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

SCORE = Path(__file__).resolve().parents[1] / "score.py"
QUESTIONS = [
    {"question_id": "q1", "question_type": "a"},
    {"question_id": "q2", "question_type": "a"},
    {"question_id": "q3_abs", "question_type": "b"},
]


def original(root, name, labels, statuses=None, invalid=(), stale=(), exceptions=None):
    """A run_codex.py output directory judged with evaluate.py."""
    run = root / name
    run.mkdir()
    judged, log = [], []
    for q in QUESTIONS:
        qid = q["question_id"]
        (run / qid).mkdir()
        status = (statuses or {}).get(qid, "ok")
        exc_type, message = (exceptions or {}).get(qid, (None, None))
        result = {
            "question_id": qid,
            "valid": qid not in invalid,
            "answer_status": status,
            "exception_type": "ApiRateLimitError" if qid in invalid else exc_type,
            "exception": message,
            "hypothesis": f"answer {qid}",
            "attempts": 2 if qid in invalid else 1,
            "attempt_exceptions": ["ApiRateLimitError"] * 2
            if qid in invalid
            else [exc_type],
        }
        (run / qid / "result.json").write_text(json.dumps(result))
        if status == "ok" and qid not in invalid:
            hypothesis = "an older answer" if qid in stale else result["hypothesis"]
            judged.append(
                {
                    "question_id": qid,
                    "hypothesis": hypothesis,
                    "autoeval_label": {
                        "model": "gpt-4o-2024-08-06",
                        "label": bool(labels[qid]),
                    },
                }
            )
            log.append({"question_id": qid, "model": "gpt-4o-2024-08-06"})
    results = run / "hypotheses.jsonl.eval-results-gpt-4o"
    results.write_text("".join(json.dumps(j) + "\n" for j in judged))
    (run / "hypotheses.jsonl.eval-log-gpt-4o.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in log)
    )
    return run


def harbor(root, name, rewards, invalid=(), source=None, regrade_error=(), dup=False):
    """A Harbor job directory; with source, a regrade job made from that job."""
    job = root / name
    job.mkdir()
    (job / "result.json").write_text(json.dumps({"id": f"id-{name}"}))
    sources = (
        [{"action": "regrade", "type": "local", "job_id": f"id-{source}"}]
        if source
        else []
    )
    (job / "config.json").write_text(json.dumps({"source_jobs": sources}))
    for qid, reward in rewards.items():
        trial = job / f"{qid}__abc"
        (trial / "verifier").mkdir(parents=True)
        bad = qid in invalid or qid in regrade_error
        exc = "RegradeError" if qid in regrade_error else "RewardFileNotFoundError"
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "task_name": f"longmemeval/longmemeval-s__{qid}",
                    "reward_valid": not bad,
                    "verifier_result": None
                    if bad
                    else {"rewards": {"reward": float(reward)}},
                    "exception_info": {"exception_type": exc, "exception_message": "x"}
                    if bad
                    else None,
                }
            )
        )
        if not bad:
            (trial / "verifier" / "grading_details.json").write_text(
                json.dumps(
                    {"status": "graded", "judge_call": {"model": "gpt-4o-2024-08-06"}}
                )
            )
    if dup:
        (job / "dup").mkdir()
        (job / "dup" / "result.json").write_text(
            (job / "q1__abc" / "result.json").read_text()
        )
    return job


def score(root, *args):
    return subprocess.run(
        [sys.executable, SCORE, "--questions", root / "q.json", *args],
        check=False,
        capture_output=True,
        text=True,
    )


def main():
    root = Path(tempfile.mkdtemp(prefix="test-score-"))
    (root / "q.json").write_text(json.dumps(QUESTIONS))

    # Two complete runs per side.
    a = original(root, "A", {"q1": 1, "q2": 0, "q3_abs": 1})
    b = original(
        root,
        "B",
        {"q1": 1, "q2": 1, "q3_abs": 1},
        statuses={"q3_abs": "missing_answer"},
    )
    c = harbor(root, "C", {"q1": 1, "q2": 0, "q3_abs": 0})
    d = harbor(root, "D", {"q1": 1, "q2": 0, "q3_abs": 1})
    out, results = root / "s.json", root / "results"
    r = score(
        root,
        "--original",
        a,
        b,
        "--harbor",
        c,
        d,
        "--json",
        out,
        "--results-dir",
        results,
    )
    print(r.stdout)
    assert r.returncode == 0, r.stderr
    rep = json.loads(out.read_text())
    o, h = rep["sides"]["original"], rep["sides"]["harbor"]
    want_o, want_h = [200 / 3, 200 / 3], [100 / 3, 200 / 3]
    assert all(math.isclose(x, y) for x, y in zip(o["runs"], want_o, strict=True))
    assert math.isclose(o["sem"], 0)
    assert all(math.isclose(x, y) for x, y in zip(h["runs"], want_h, strict=True))
    assert math.isclose(h["sem"], statistics.stdev(want_h) / math.sqrt(2))
    assert rep["overlap"] is True
    # q2 is solved by B only, on the original side; q3_abs by A and D.
    assert rep["solved_on_one_side_only"] == {"original": ["q2"], "harbor": []}
    run_a = rep["runs"]["original"][0]
    # Type a: q1 1, q2 0 -> 0.5; type b: q3_abs 1 -> 1. The mean of the two is 0.75.
    assert math.isclose(run_a["task_averaged_accuracy"], 0.75)
    assert run_a["abstention_accuracy"] == 1 and run_a["abstention_questions"] == 1
    assert run_a["diagnostics"]["judge_models"] == {"gpt-4o-2024-08-06": 3}
    names = sorted(p.name for p in results.iterdir())
    assert names == [
        "result_harbor_trial1.json",
        "result_harbor_trial2.json",
        "result_original_trial1.json",
        "result_original_trial2.json",
    ], names
    saved = json.loads((results / "result_original_trial2.json").read_text())
    assert saved["run"] == "B" and saved["per_question"]["q3_abs"] == 0
    assert str(root) not in (results / "result_original_trial2.json").read_text()

    # Invalid results make a run incomplete, with exit code 1; a stale label too.
    e = original(
        root, "E", {"q1": 1, "q2": 1, "q3_abs": 1}, invalid=("q2",), stale=("q1",)
    )
    f = harbor(root, "F", {"q1": 1, "q2": 1, "q3_abs": 1}, invalid=("q3_abs",))
    r = score(root, "--original", e, "--harbor", f)
    print(r.stdout)
    assert r.returncode == 1
    assert (
        "q2: ApiRateLimitError" in r.stdout
        and "q3_abs: RewardFileNotFoundError" in r.stdout
    )
    assert "q1: the label is for an older answer" in r.stdout

    # A regrade job fills in only what has no valid reward, and its own failures
    # (RegradeError) change nothing.
    g = harbor(root, "G", {"q1": 0, "q2": 0, "q3_abs": 0}, invalid=("q2", "q3_abs"))
    rg = harbor(
        root,
        "RG",
        {"q1": 1, "q2": 1, "q3_abs": 1},
        source="G",
        regrade_error=("q3_abs",),
    )
    rg2 = harbor(root, "RG2", {"q3_abs": 1}, source="G")
    other = harbor(root, "OTHER", {"q1": 1, "q2": 1, "q3_abs": 1}, source="nobody")
    out = root / "g.json"
    r = score(root, "--harbor", g, "--regrade", rg, rg2, other, "--json", out)
    print(r.stdout)
    assert r.returncode == 0, r.stdout
    run_g = json.loads(out.read_text())["runs"]["harbor"][0]
    assert run_g["per_question"] == {"q1": 0, "q2": 1, "q3_abs": 1}, run_g[
        "per_question"
    ]
    assert run_g["diagnostics"]["filled_by_regrade"] == ["q2", "q3_abs"]

    # Answers scored 0 after a connection error are listed.
    conn = original(
        root,
        "CONN",
        {"q1": 0, "q2": 1, "q3_abs": 0},
        statuses={"q1": "missing_answer"},
        exceptions={
            "q1": (
                "NonZeroAgentExitCodeError",
                "stream disconnected before completion",
            ),
            "q3_abs": ("NonZeroAgentExitCodeError", "context window exceeded"),
        },
    )
    out = root / "conn.json"
    r = score(root, "--original", conn, "--json", out)
    print(r.stdout)
    diag = json.loads(out.read_text())["runs"]["original"][0]["diagnostics"]
    assert diag["scored_0_after_connection_errors"] == ["q1"], diag
    assert diag["exceptions"] == {"NonZeroAgentExitCodeError": 2, "none": 1}

    # Two trials of one question in a job.
    dup = harbor(root, "DUP", {"q1": 1, "q2": 1, "q3_abs": 1}, dup=True)
    r = score(root, "--harbor", dup)
    assert r.returncode != 0 and "more than one trial" in r.stderr, r.stderr
    print("score.py checks: all passed")


if __name__ == "__main__":
    main()
