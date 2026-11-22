"""Check the API setup before a parity run, with a few small requests.

    OPENAI_API_KEY=... OPENAI_BASE_URL=https://app.ppapi.ai/v1 \
        python harbor_parity/preflight.py --agent-model gpt-6-luna \
        [--reasoning-effort medium] [--judge-model gpt-4o] \
        [--replay capture.jsonl]

1. GET /models: whether the key lists the two models, if the gateway has this
   endpoint.
2. The judge request, with the settings of evaluate_qa.py and the adapter's
   verifier (n=1, temperature=0, max_tokens=10). It prints the model name the
   gateway reports.
3. A streamed Responses API request with the agent model. It must end with
   response.completed.
4. With --replay: the first Responses request codex sent to the offline
   stand-in (tests/mock_responses.py), sent again with the same headers and body,
   so the gateway sees codex's real request shape for this model and codex
   version: its tools, reasoning settings and headers. This one carries codex's
   system prompt and tool list, some thousands of tokens.

Exits 1 if a judge or agent check fails. Needs only the standard library.
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

TIMEOUT_SEC = 120
# Headers that belong to the original connection, not to the request.
SKIP_HEADERS = {
    "host",
    "content-length",
    "authorization",
    "accept-encoding",
    "connection",
}


def default_judge_model() -> str:
    """llm_judge.DEFAULT_JUDGE_MODEL, read from the file so no openai is needed."""
    text = Path(__file__).with_name("llm_judge.py").read_text(encoding="utf-8")
    match = re.search(r'^DEFAULT_JUDGE_MODEL = "([^"]+)"$', text, re.MULTILINE)
    return match.group(1)


def request(method, url, key, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method)
    for name, value in (headers or {}).items():
        req.add_header(name, value)
    req.add_header("Authorization", f"Bearer {key}")
    if data is not None and not any(n.lower() == "content-type" for n in headers or {}):
        req.add_header("Content-Type", "application/json")
    return urllib.request.urlopen(req, timeout=TIMEOUT_SEC)


def error_text(exc):
    if isinstance(exc, urllib.error.HTTPError):
        body = " ".join(exc.read(2000).decode("utf-8", "replace").split())
        return f"HTTP {exc.code}: {body[:300]}"
    return repr(exc)


def check_models(base, key, wanted):
    try:
        with request("GET", f"{base}/models", key) as resp:
            ids = {m.get("id") for m in json.load(resp).get("data", [])}
    except Exception as exc:  # noqa: BLE001 - reported as a failed check
        print(f"[models] not available ({error_text(exc)}); skipped")
        return
    for model in wanted:
        print(f"[models] {model}: {'listed' if model in ids else 'NOT listed'}")


def check_judge(base, key, model):
    body = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Is 2 + 2 = 4? Answer yes or no only."}
        ],
        "n": 1,
        "temperature": 0,
        "max_tokens": 10,
    }
    try:
        with request("POST", f"{base}/chat/completions", key, body) as resp:
            reply = json.load(resp)
    except Exception as exc:  # noqa: BLE001 - reported as a failed check
        print(f"[judge] {model}: FAILED, {error_text(exc)}")
        return False
    content = reply["choices"][0]["message"].get("content")
    print(
        f"[judge] {model}: ok, replied {content!r}; reported model "
        f"{reply.get('model')!r}, system_fingerprint {reply.get('system_fingerprint')!r}"
    )
    return True


def stream_response(name, url, key, body, headers=None):
    """Send a streamed Responses request; True if it ends with response.completed."""
    events = []
    try:
        with request("POST", url, key, body, headers=headers) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:])
                except json.JSONDecodeError:
                    continue
                events.append(event)
                if event.get("type") in (
                    "response.completed",
                    "response.failed",
                    "error",
                ):
                    break
    except Exception as exc:  # noqa: BLE001 - reported as a failed check
        print(f"[{name}] FAILED, {error_text(exc)}")
        return False
    last = events[-1] if events else {}
    if last.get("type") != "response.completed":
        print(f"[{name}] FAILED, the stream ended with {json.dumps(last)[:300]}")
        return False
    response = last.get("response", {})
    output = [item.get("type") for item in response.get("output") or []]
    print(
        f"[{name}] ok, {len(events)} events; model {response.get('model')!r}, "
        f"output items {output}, usage {response.get('usage')}"
    )
    return True


def check_agent(base, key, model, effort):
    body = {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "Reply with the word OK."}],
            }
        ],
        "stream": True,
        "store": False,
    }
    if effort:
        body["reasoning"] = {"effort": effort}
    return stream_response(f"agent {model}", f"{base}/responses", key, body)


def replay(base, key, capture):
    """Send again the first Responses request in a tests/mock_responses.py log."""
    rows = [
        json.loads(line) for line in capture.read_text().splitlines() if line.strip()
    ]
    first = next(
        (
            row
            for row in rows
            if row.get("method") == "POST"
            and row.get("path", "").endswith("/responses")
        ),
        None,
    )
    if first is None:
        print(f"[replay] FAILED, no POST .../responses in {capture}")
        return False
    headers = {
        name: value
        for name, value in first["headers"].items()
        if name.lower() not in SKIP_HEADERS
    }
    body = first["body"]
    print(
        f"[replay] {body.get('model')!r} from {capture}: {len(json.dumps(body)):,} "
        f"characters, headers {sorted(headers)}"
    )
    return stream_response("replay", f"{base}/responses", key, body, headers=headers)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--agent-model", required=True, help="without the openai/ prefix"
    )
    parser.add_argument("--reasoning-effort")
    parser.add_argument(
        "--judge-model",
        default=os.environ.get("LONGMEMEVAL_JUDGE_MODEL") or default_judge_model(),
    )
    parser.add_argument("--replay", type=Path, help="a tests/mock_responses.py log")
    args = parser.parse_args()
    key = os.environ.get("OPENAI_API_KEY")
    base = (os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
    if not key or not base:
        raise SystemExit("Set OPENAI_API_KEY and OPENAI_BASE_URL first.")
    print(f"Base URL: {base}")
    check_models(base, key, [args.agent_model, args.judge_model])
    ok = check_judge(base, key, args.judge_model)
    ok = check_agent(base, key, args.agent_model, args.reasoning_effort) and ok
    if args.replay:
        ok = replay(base, key, args.replay) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
