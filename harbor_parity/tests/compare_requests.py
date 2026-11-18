"""Compare what real codex sent to mock_responses.py from each side.

    python harbor_parity/tests/compare_requests.py requests.jsonl

UUIDs, such as session and request ids, are masked as <uuid>; everything else
must match.
"""

import json
import re
import sys

with open(sys.argv[1]) as f:
    rows = [json.loads(line) for line in f]
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def norm(v):
    if isinstance(v, str):
        return UUID.sub("<uuid>", v)
    if isinstance(v, list):
        return [norm(x) for x in v]
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    return v


def diff(a, b, path=""):
    out = []
    if type(a) is not type(b):
        return [(path, a, b)]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            out += diff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append((path + ".len", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append((path, a, b))
    return out


side = {
    s: [r for r in rows if r["path"].startswith(f"/{s}/")] for s in ("fork", "harbor")
}
for s, rs in side.items():
    print(
        s,
        [(r["method"], r["path"]) for r in rs].count(("GET", f"/{s}/v1/responses")),
        "websocket attempts,",
        sum(r["method"] == "POST" and r["path"].endswith("/responses") for r in rs),
        "POSTs to /responses (other requests, such as the judge's, are not compared)",
    )
f_get, h_get = (
    norm(
        {
            k.lower(): v
            for k, v in next(r for r in side[s] if r["method"] == "GET")[
                "headers"
            ].items()
            if k.lower() != "sec-websocket-key"
        }
    )
    for s in side
)
f_post, h_post = (
    [
        norm(r)
        for r in side[s]
        if r["method"] == "POST" and r["path"].endswith("/responses")
    ]
    for s in side
)
print("websocket headers differ at:", diff(f_get, h_get) or "nowhere")
for i, (f, h) in enumerate(zip(f_post, h_post)):
    fh = {
        k.lower(): v
        for k, v in f["headers"].items()
        if k.lower() not in ("content-length",)
    }
    hh = {
        k.lower(): v
        for k, v in h["headers"].items()
        if k.lower() not in ("content-length",)
    }
    print(f"POST {i} headers differ at:", diff(fh, hh) or "nowhere")
    d = diff(f["body"], h["body"])
    print(
        f"POST {i} body: {len(json.dumps(f['body']))} vs {len(json.dumps(h['body']))} chars; differs at:",
        "nowhere" if not d else "",
    )
    for path, a, b in d[:20]:
        print(f"   {path}: fork={str(a)[:150]!r} harbor={str(b)[:150]!r}")
