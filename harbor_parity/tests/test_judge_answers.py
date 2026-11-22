"""judge_answers.py against tests/mock_openai.py; no real API is called.

    python harbor_parity/tests/test_judge_answers.py

Run it with openai and tiktoken installed, as judge_answers.py. It checks that
the oracle answer is read from solve.sh as bash writes it, the prompts and
request settings, that the same command judges nothing again and a higher
--rounds judges only the new rounds, the list of answers not judged yes every
time, the stop on a refused request, the judge model alias, the label
comparison of --answers with --labels, the checks of each task's llm_judge.py
and default judge, and preflight.py's default judge.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "judge_answers.py"
sys.path.insert(0, str(HERE.parent))
import judge_answers
import llm_judge
import preflight

# The adapter's task-template/solution/solve.sh, and two of the comments the
# adapter completes it with.
SOLVE = """#!/bin/bash
# Oracle: answer with {oracle_source}
set -euo pipefail

mkdir -p /workspace
cat > /workspace/answer.txt <<'LONGMEMEVAL_ORACLE_EOF'
{oracle_answer}
LONGMEMEVAL_ORACLE_EOF
"""
DATASET_SOURCE = "the reference answer from the dataset."
RUBRIC_SOURCE = (
    "a response written for the adapter. For this question type\n"
    "# the dataset's answer is a rubric for the response, not a response."
)
VERIFIER = (HERE.parent / "llm_judge.py").read_bytes()
# The line of the adapter's task.toml that judge_answers.py checks.
TASK_TOML = (
    '[verifier.env]\nJUDGE_MODEL = "${LONGMEMEVAL_JUDGE_MODEL:-'
    + llm_judge.DEFAULT_JUDGE_MODEL
    + '}"\n'
)
TRUTHS = [
    {
        "question_id": "q1",
        "question_type": "single-session-user",
        "question": "Q1?",
        "answer": 7,
        "is_abstention": False,
    },
    {
        "question_id": "q2",
        "question_type": "single-session-preference",
        "question": "Q2?",
        "answer": "The user would prefer $HOME and `x`.\nThey might not prefer Y.",
        "is_abstention": False,
    },
    {
        "question_id": "q3_abs",
        "question_type": "temporal-reasoning",
        "question": "Q3?",
        "answer": "You did not mention Z.",
        "is_abstention": True,
    },
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    root = Path(tempfile.mkdtemp(prefix="test-judge-answers-"))
    for truth in TRUTHS:
        task = root / "tasks" / f"longmemeval-s__{truth['question_id']}"
        (task / "tests").mkdir(parents=True)
        (task / "solution").mkdir()
        (task / "tests" / "ground_truth.json").write_text(json.dumps(truth))
        (task / "tests" / "llm_judge.py").write_bytes(VERIFIER)
        (task / "task.toml").write_text(TASK_TOML)
        source = (
            RUBRIC_SOURCE
            if truth["question_type"] == "single-session-preference"
            else DATASET_SOURCE
        )
        (task / "solution" / "solve.sh").write_text(
            SOLVE.replace("{oracle_source}", source).replace(
                "{oracle_answer}", str(truth["answer"])
            )
        )

    # The answer is the file bash writes.
    for task in (root / "tasks").iterdir():
        script = (task / "solution" / "solve.sh").read_text()
        subprocess.run(
            ["bash", "-c", script.replace("/workspace", str(root / "workspace"))],
            check=True,
        )
        written = (root / "workspace" / "answer.txt").read_bytes()
        assert judge_answers.oracle_answer(task) == written, task

    requests = root / "requests.jsonl"
    requests.touch()
    port = free_port()
    server = subprocess.Popen(
        [sys.executable, HERE / "mock_openai.py", str(port), requests]
    )
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)

    def run(mode, *args, judge_model=None):
        env = {
            **os.environ,
            "OPENAI_API_KEY": "sk-mock",
            "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/{mode}/v1",
        }
        env.pop("LONGMEMEVAL_JUDGE_MODEL", None)
        if judge_model:
            env["LONGMEMEVAL_JUDGE_MODEL"] = judge_model
        before = len(read_jsonl(requests))
        r = subprocess.run(
            [sys.executable, SCRIPT, "--tasks", root / "tasks", *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        print(r.stdout + r.stderr)
        return r, read_jsonl(requests)[before:]

    try:
        # Oracle answers, two rounds.
        out = root / "oracle.jsonl"
        r, sent = run("yes", "--out", out, "--rounds", "2")
        assert r.returncode == 0, r.stderr
        rows = read_jsonl(out)
        assert len(rows) == 6 and all(row["label"] for row in rows), rows
        assert "3 yes every time, 0 not" in r.stdout
        want = {
            llm_judge.get_anscheck_prompt(
                t["question_type"],
                t["question"],
                t["answer"],
                str(t["answer"]),
                abstention="_abs" in t["question_id"],
            )
            for t in TRUTHS
        }
        assert {b["body"]["messages"][0]["content"] for b in sent} == want
        for b in sent:
            body = dict(b["body"], messages=None)
            assert body == {
                "model": "gpt-4o",
                "messages": None,
                "n": 1,
                "temperature": 0,
                "max_tokens": 10,
            }, body

        # The same command judges nothing again; --rounds 3 judges one more round.
        r, sent = run("yes", "--out", out, "--rounds", "2")
        assert r.returncode == 0 and not sent and "0 to judge" in r.stdout
        r, sent = run("yes", "--out", out, "--rounds", "3")
        assert r.returncode == 0 and len(sent) == 3, sent

        # Answers judged no are listed.
        r, sent = run("no", "--out", root / "no.jsonl", "--rounds", "2")
        assert r.returncode == 0 and "0 yes every time, 3 not" in r.stdout
        assert "q2 (single-session-preference): ['No.', 'No.']" in r.stdout

        # A refused request stops the run, without retries and without a line.
        # Each of the 2 workers may start one more request before the stop.
        bad = root / "bad.jsonl"
        r, sent = run("bad", "--out", bad, "--n-concurrent", "2")
        assert r.returncode == 1 and "Stopped: " in r.stdout, r.stdout
        assert len(sent) <= 4 and not read_jsonl(bad), sent

        # A run's answers, under another judge name, against evaluate_qa.py.
        answers, labels = root / "hypotheses.jsonl", root / "eval-results"
        answers.write_text(
            "".join(
                json.dumps({"question_id": q, "hypothesis": f"answer {q}"}) + "\n"
                for q in ("q1", "q2", "q3_abs")
            )
        )
        labels.write_text(
            "".join(
                json.dumps(
                    {
                        "question_id": q,
                        "hypothesis": hypothesis,
                        "autoeval_label": {
                            "model": "gpt-4o-2024-08-06",
                            "label": label,
                        },
                    }
                )
                + "\n"
                for q, hypothesis, label in (
                    ("q1", "answer q1", True),
                    ("q2", "answer q2", False),
                    ("q3_abs", "an older answer", True),
                )
            )
        )
        r, sent = run(
            "yes",
            "--out",
            root / "replay.jsonl",
            "--rounds",
            "1",
            "--answers",
            answers,
            "--labels",
            labels,
            judge_model="gpt-4o-2024-11-20",
        )
        assert r.returncode == 0, r.stderr
        assert {b["body"]["model"] for b in sent} == {"gpt-4o-2024-11-20"}
        assert len(sent) == 3
        assert "1 of 2 agree; 1 answers have no evaluate_qa.py label" in r.stdout
        assert "differ: q2 round 1" in r.stdout

        answers.write_text(json.dumps({"question_id": "q9", "hypothesis": "x"}) + "\n")
        r, sent = run("yes", "--out", root / "x.jsonl", "--answers", answers)
        assert r.returncode == 1 and "Not among the tasks: q9" in r.stderr

        # A task whose verifier code or default judge differs stops the run.
        first = min((root / "tasks").iterdir())
        (first / "tests" / "llm_judge.py").write_bytes(VERIFIER + b"# changed\n")
        r, sent = run("yes", "--out", root / "y.jsonl")
        assert r.returncode == 1 and "tests/llm_judge.py is not" in r.stderr
        assert not sent
        (first / "tests" / "llm_judge.py").write_bytes(VERIFIER)
        (first / "task.toml").write_text(
            TASK_TOML.replace(llm_judge.DEFAULT_JUDGE_MODEL, "gpt-other")
        )
        r, sent = run("yes", "--out", root / "y.jsonl")
        assert r.returncode == 1 and "the default judge in task.toml" in r.stderr
        assert not sent

        # preflight.py reads the same default judge without importing openai.
        assert preflight.default_judge_model() == llm_judge.DEFAULT_JUDGE_MODEL
        print("judge_answers.py checks: all passed")
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
