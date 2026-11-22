"""evaluate.py against tests/mock_openai.py; no real API is called.

    python harbor_parity/tests/test_evaluate.py

Run it with requirements.txt installed, as evaluate.py. It checks the judge
model alias, the request log, that a second call judges nothing again, that
changed and new answers are judged and nothing else, the stop on a refused
request, a retried 429, the stop after --max-failures failed tries, and the
default judge name for gpt-4o and for another metric model.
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
EVALUATE = HERE.parent / "evaluate.py"
REFERENCES = [
    {
        "question_id": "q1",
        "question_type": "single-session-user",
        "question": "Q1?",
        "answer": "A1",
    },
    {
        "question_id": "q2",
        "question_type": "temporal-reasoning",
        "question": "Q2?",
        "answer": "A2",
    },
    {
        "question_id": "q3_abs",
        "question_type": "multi-session",
        "question": "Q3?",
        "answer": "n/a",
    },
    {
        "question_id": "q4",
        "question_type": "knowledge-update",
        "question": "Q4?",
        "answer": "A4",
    },
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    root = Path(tempfile.mkdtemp(prefix="test-evaluate-"))
    ref = root / "ref.json"
    ref.write_text(json.dumps(REFERENCES))
    run = root / "run"
    run.mkdir()
    hyps = run / "hypotheses.jsonl"
    write_jsonl(
        hyps,
        [
            {"question_id": q, "hypothesis": f"answer {q}"}
            for q in ("q1", "q2", "q3_abs")
        ],
    )
    requests = root / "requests.jsonl"
    requests.touch()
    port = free_port()
    mock = subprocess.Popen(
        [sys.executable, HERE / "mock_openai.py", str(port), requests]
    )
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)

        def evaluate(mode, *extra, judge_model="gpt-alias"):
            env = {**os.environ, "OPENAI_API_KEY": "sk-mock"}
            env["OPENAI_BASE_URL"] = (
                f"http://127.0.0.1:{port}/{mode}/v1"
                if mode
                else "http://127.0.0.1:1/v1"
            )
            env.pop("LONGMEMEVAL_JUDGE_MODEL", None)
            args = [sys.executable, EVALUATE, run, "--ref", ref, *extra]
            if judge_model:
                args += ["--judge-model", judge_model]
            before = len(requests.read_text().splitlines())
            started = time.monotonic()
            done = subprocess.run(
                args, check=False, env=env, capture_output=True, text=True, timeout=300
            )
            sent = [json.loads(x) for x in requests.read_text().splitlines()[before:]]
            return done, sent, time.monotonic() - started

        results = run / "hypotheses.jsonl.eval-results-gpt-4o"
        log = run / "hypotheses.jsonl.eval-log-gpt-4o.jsonl"

        # 1. Everything is judged, under the alias; the labels keep upstream's format.
        done, sent, _ = evaluate("yes")
        print(done.stdout.splitlines()[0], "|", done.stdout.splitlines()[-1])
        assert done.returncode == 0, done.stderr[-2000:]
        assert [r["body"]["model"] for r in sent] == ["gpt-alias"] * 3
        assert {
            (r["body"]["n"], r["body"]["temperature"], r["body"]["max_tokens"])
            for r in sent
        } == {(1, 0, 10)}
        labels = read_jsonl(results)
        assert [e["question_id"] for e in labels] == ["q1", "q2", "q3_abs"]
        assert all(
            e["autoeval_label"] == {"model": "gpt-4o-2024-08-06", "label": True}
            for e in labels
        )
        assert (
            "correctly identifies the question as unanswerable"
            in sent[2]["body"]["messages"][0]["content"]
        )
        records = read_jsonl(log)
        assert [r["question_id"] for r in records] == ["q1", "q2", "q3_abs"]
        assert {
            (r["requested_model"], r["sent_model"], r["model"]) for r in records
        } == {("gpt-4o-2024-08-06", "gpt-alias", "mock")}
        assert records[0]["usage"] == {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }
        assert (
            "Accuracy: 1.0"
            in (run / "hypotheses.jsonl.eval-stdout-gpt-4o.txt").read_text()
        )

        # 2. A second call judges nothing again.
        done, sent, _ = evaluate("no")
        assert done.returncode == 0 and sent == [] and read_jsonl(results) == labels, (
            done.stdout
        )

        # 3. A changed answer and a new one are judged, and only they.
        write_jsonl(
            hyps,
            [
                {"question_id": "q1", "hypothesis": "answer q1"},
                {"question_id": "q2", "hypothesis": "a new answer"},
                {"question_id": "q3_abs", "hypothesis": "answer q3_abs"},
                {"question_id": "q4", "hypothesis": "answer q4"},
            ],
        )
        done, sent, _ = evaluate("no")
        print(done.stdout.splitlines()[0])
        assert done.returncode == 0, done.stderr[-2000:]
        assert len(sent) == 2, sent
        got = {
            e["question_id"]: (e["hypothesis"], e["autoeval_label"]["label"])
            for e in read_jsonl(results)
        }
        assert got == {
            "q1": ("answer q1", True),
            "q2": ("a new answer", False),
            "q3_abs": ("answer q3_abs", True),
            "q4": ("answer q4", False),
        }, got
        assert (
            len(list(run.glob("*.bak"))) == 1
        )  # the file before q2's old label was dropped

        # 4. A refused request (400) stops at once and keeps the labels.
        write_jsonl(hyps, read_jsonl(hyps) + [{"question_id": "q5", "hypothesis": "x"}])
        refs = REFERENCES + [
            {
                "question_id": "q5",
                "question_type": "single-session-user",
                "question": "Q5?",
                "answer": "A5",
            }
        ]
        ref.write_text(json.dumps(refs))
        done, sent, took = evaluate("bad")
        print(done.stderr.strip().splitlines()[-1], f"({took:.1f}s)")
        assert done.returncode == 1 and len(sent) == 1 and took < 30, (
            done.returncode,
            sent,
            took,
        )
        assert "refused" in done.stderr and len(read_jsonl(results)) == 4

        # 5. A 429 is retried (here by the OpenAI client, before evaluate_qa.py's
        # backoff sees it).
        done, sent, _ = evaluate("flaky")
        assert done.returncode == 0 and len(sent) == 2, done.stderr[-2000:]
        assert len(read_jsonl(results)) == 5

        # 6. An unreachable API stops after --max-failures tries.
        write_jsonl(hyps, read_jsonl(hyps) + [{"question_id": "q6", "hypothesis": "y"}])
        ref.write_text(
            json.dumps(
                refs
                + [
                    {
                        "question_id": "q6",
                        "question_type": "single-session-user",
                        "question": "Q6?",
                        "answer": "A6",
                    }
                ]
            )
        )
        done, sent, took = evaluate(None, "--max-failures", "2")
        print(done.stderr.strip().splitlines()[-1], f"({took:.1f}s)")
        assert done.returncode == 1 and "2 failed tries in a row" in done.stderr
        assert len(read_jsonl(results)) == 5

        # 7. Without --judge-model or LONGMEMEVAL_JUDGE_MODEL the requests use the
        # Harbor verifier's default judge, not evaluate_qa.py's model name.
        hyps.write_text(hyps.read_text().replace('"y"', '"z"'))
        done, sent, _ = evaluate("yes", judge_model=None)
        assert done.returncode == 0 and [r["body"]["model"] for r in sent] == ["gpt-4o"]

        # 8. Another metric model keeps evaluate_qa.py's own model name.
        done, sent, _ = evaluate(
            "yes", "--metric-model", "gpt-4o-mini", judge_model=None
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert sent and {r["body"]["model"] for r in sent} == {
            "gpt-4o-mini-2024-07-18"
        }, sent
        print("evaluate.py checks: all passed")
    finally:
        mock.terminate()


if __name__ == "__main__":
    main()
