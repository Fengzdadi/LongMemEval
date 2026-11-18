"""Offline stand-in for the OpenAI Responses API, to see what real codex sends.
No real API is called.

    python harbor_parity/tests/mock_responses.py 18924 requests.jsonl

Point codex at it with OPENAI_API_KEY=sk-mock and
OPENAI_BASE_URL=http://host.docker.internal:18924/<side>/v1; <side>, fork or
harbor, only labels the requests for compare_requests.py. preflight.py --replay
sends the first logged request to the real gateway.

POST .../responses: if the request offers a shell tool and has no tool output yet,
reply with one call that writes /workspace/answer.txt; otherwise reply with a final
message. POST .../chat/completions: "Yes." (the judge). Anything else: 404.
Every request (method, path, headers without the key, body) goes to the log.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LOG = Path(sys.argv[2])
lock = threading.Lock()
CMD = "printf 'Mock answer from codex\\n' > /workspace/answer.txt"
ARGS = {
    "exec_command": {"cmd": CMD},
    "shell_command": {"command": CMD},
    "shell": {"command": ["bash", "-lc", CMD]},
}
USAGE = {
    "input_tokens": 10,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens": 5,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 15,
}


class H(BaseHTTPRequestHandler):
    def record(self, body):
        headers = {
            k: v for k, v in self.headers.items() if k.lower() != "authorization"
        }
        with lock, LOG.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "method": self.command,
                        "path": self.path,
                        "auth": self.headers.get("Authorization", "")[:12],
                        "headers": headers,
                        "body": body,
                    }
                )
                + "\n"
            )

    def do_GET(self):
        self.record(None)
        self.reply(404, {"error": {"message": "not found"}})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            body = json.loads(raw)
        except ValueError:
            self.record({"unparsed_bytes": len(raw)})
            return self.reply(400, {"error": {"message": "bad body"}})
        self.record(body)
        if self.path.endswith("/chat/completions"):
            return self.reply(
                200,
                {
                    "id": "mock",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "mock",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Yes."},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )
        if not self.path.endswith("/responses"):
            return self.reply(404, {"error": {"message": "not found"}})
        done = any(
            i.get("type", "").endswith("call_output")
            for i in body.get("input", [])
            if isinstance(i, dict)
        )
        names = [t.get("name") for t in body.get("tools") or []]
        for item in body.get("input", []):  # codex 0.166 sends tools as an input item
            if isinstance(item, dict) and item.get("type") == "additional_tools":
                names += [
                    t.get("name") for ns in item["tools"] for t in ns.get("tools", [])
                ]
        tool = next((n for n in ARGS if n in names), None)
        if (
            "exec" in names and not done
        ):  # code mode: JavaScript that calls nested tools
            item = {
                "type": "custom_tool_call",
                "id": "ctc_1",
                "call_id": "call_mock_1",
                "name": "exec",
                "input": "const r = await tools.exec_command({cmd: "
                + json.dumps(CMD + " && wc -c /app/history.md && id -u && pwd")
                + "});\ntext(r);",
                "status": "completed",
            }
        elif tool and not done:
            item = {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_mock_1",
                "name": tool,
                "arguments": json.dumps(ARGS[tool]),
                "status": "completed",
            }
        else:
            item = {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Done: the answer is in /workspace/answer.txt.",
                        "annotations": [],
                    }
                ],
            }
        events = [
            {"type": "response.created", "response": {"id": "resp_mock"}},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {
                "type": "response.completed",
                "response": {"id": "resp_mock", "status": "completed", "usage": USAGE},
            },
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for e in events:
            self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())
        self.wfile.flush()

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
