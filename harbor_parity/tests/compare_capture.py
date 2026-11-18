"""Compare what the fake codex saw under Harbor's codex agent and under run_codex.py.

    python harbor_parity/tests/compare_capture.py <harbor job dir> <run_codex.py --out dir>

Both runs use the inputs from fake_codex_tasks.py. Prints every difference in
the command line, environment, files, config.toml, auth.json, answer and logs.
"""

import json
import os
import sys
from pathlib import Path


def answer(path: Path) -> str:
    if path.is_symlink():
        return f"<link to {os.readlink(path)}>"
    if path.is_file():
        return path.read_text(errors="replace")
    return "<none>" if not path.exists() else "<not a file>"


def attempts(qdir: Path) -> int:
    """The final attempt, which is the one Harbor keeps."""
    return json.loads((qdir / "result.json").read_text())["attempts"]


job, fork = Path(sys.argv[1]), Path(sys.argv[2])
diffs, n = {}, 0
for trial in sorted(p for p in job.iterdir() if p.is_dir()):
    qid = trial.name.rsplit("__", 1)[0]
    h = json.loads((trial / "agent" / "fake-codex-dump.json").read_text())
    f = json.loads(
        (
            fork
            / qid
            / f"attempt-{attempts(fork / qid)}"
            / "agent"
            / "fake-codex-dump.json"
        ).read_text()
    )
    n += 1
    for key in sorted(set(h) | set(f)):
        if key == "env":
            for k in sorted(set(h["env"]) | set(f["env"])):
                if h["env"].get(k) != f["env"].get(k):
                    diffs.setdefault(f"env.{k}", (h["env"].get(k), f["env"].get(k)))
        elif key == "ls":
            for p in sorted(set(h["ls"]) | set(f["ls"])):
                if h["ls"].get(p) != f["ls"].get(p):
                    diffs.setdefault(f"ls {p}", (h["ls"].get(p), f["ls"].get(p)))
        elif h.get(key) != f.get(key):
            diffs.setdefault(key, (h.get(key), f.get(key)))
    # answers and logs both sides collected
    ha = answer(trial / "artifacts" / "workspace" / "answer.txt")
    fa = answer(fork / qid / f"attempt-{attempts(fork / qid)}" / "answer.txt")
    if ha != fa:
        diffs.setdefault("answer.txt", (ha, fa))
    hs = sorted(p.name for p in (trial / "agent" / "sessions").rglob("*.jsonl"))
    fs = sorted(
        p.name
        for p in (
            fork / qid / f"attempt-{attempts(fork / qid)}" / "agent" / "sessions"
        ).rglob("*.jsonl")
    )
    if hs != fs:
        diffs.setdefault("sessions", (hs, fs))
print(f"compared {n} questions; {len(diffs)} differences")
for k, (a, b) in diffs.items():
    print(f"--- {k}\n  harbor: {json.dumps(a)[:600]}\n  fork:   {json.dumps(b)[:600]}")
h = json.loads(
    (
        min(p for p in job.iterdir() if p.is_dir()) / "agent" / "fake-codex-dump.json"
    ).read_text()
)
print("\nargv:", json.dumps(h["argv"])[:400])
print(
    "config.toml:",
    repr(h["config_toml"]),
    "| auth:",
    repr(h["auth_json"]),
    h["auth_link"],
)
print("env keys:", sorted(h["env"]))
print(
    "cwd/id/tty:",
    h["cwd"],
    h["id"],
    h["stdin_is_tty"],
    "| cgroup:",
    h["cgroup"],
    "| which:",
    h["which"],
)
