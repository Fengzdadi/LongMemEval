"""Offline stand-in for the judge's chat completions API. No real API is called.

    python harbor_parity/tests/mock_openai.py 18923 requests.jsonl

The first path segment picks the reply: with
OPENAI_BASE_URL=http://host.docker.internal:18923/yes/v1 it answers "Yes.",
/no/v1 "No.", /flaky/v1 a 429 once per prompt and then "Yes.", /bad/v1 a 400.
Every request body is appended to requests.jsonl.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LOG = Path(sys.argv[2])
flaky_seen = set()
lock = threading.Lock()


def completion(text):
    return {
        "id": "mock",
        "object": "chat.completion",
        "created": 0,
        "model": "mock",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        mode = self.path.strip("/").split("/")[0]
        with lock:
            LOG.open("a").write(
                json.dumps(
                    {
                        "mode": mode,
                        "path": self.path,
                        "auth": self.headers.get("Authorization", "")[:12],
                        "body": body,
                    }
                )
                + "\n"
            )
        key = body["messages"][0]["content"][:200]
        if mode == "flaky" and key not in flaky_seen:
            flaky_seen.add(key)
            return self.reply(
                429, {"error": {"message": "rate limited", "type": "rate_limit"}}
            )
        if mode == "bad":
            return self.reply(
                400,
                {
                    "error": {
                        "message": "model not found",
                        "type": "invalid_request_error",
                    }
                },
            )
        self.reply(200, completion("Yes." if mode in ("yes", "flaky") else "No."))

    def reply(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
