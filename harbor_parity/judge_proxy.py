"""Local pass-through for the judge's API requests, for a gateway with a banned channel.

    python3 harbor_parity/judge_proxy.py --log harbor_parity/runs/judge-proxy.jsonl

Clients set OPENAI_BASE_URL=http://127.0.0.1:18765/v1 (from a Docker container:
http://host.docker.internal:18765/v1). Every request goes to --upstream with the
same method, path, headers and body. When the gateway answers 403 "User has been
banned" (one of its upstream channels for the model is banned, and the same
request can succeed on another channel), the proxy sends the same request again,
up to --max-tries times. Every other answer, error or not, goes back to the client
as it came, so the client's own retry rules decide what happens next. An upstream
connection error or timeout comes back as 502, which both judges treat like a
connection error.

One JSON line per upstream try goes to --log: time, path, requested model,
try number, status, whether it was the ban, seconds, the model the gateway
reported and the gateway's request id. No headers, no keys, no prompts.
Standard library only; non-streaming requests only (the judges do not stream).
"""

import argparse
import http.server
import json
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime

BAN_TEXT = b"User has been banned"
REQUEST_HEADERS_DROP = {
    "host",
    "connection",
    "keep-alive",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "accept-encoding",  # so the body comes back plain and the ban text is visible
}
RESPONSE_HEADERS_DROP = {
    "connection",
    "keep-alive",
    "transfer-encoding",
    "content-length",
    "content-encoding",
}
REQUEST_ID = re.compile(rb"request id: ([0-9A-Za-z]+)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--upstream", default="https://app.ppapi.ai")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--max-tries", type=int, default=30)
    parser.add_argument("--retry-delay", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()
    with open(args.log, "a", buffering=1) as log_file:
        serve(args, log_file)


def serve(args, log_file):
    upstream = args.upstream.rstrip("/")
    log_lock = threading.Lock()

    def log(record):
        with log_lock:
            log_file.write(json.dumps(record) + "\n")

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet; the JSON log has what matters
            pass

        def do_GET(self):
            if self.path == "/proxy-health":
                self.reply(200, {"Content-Type": "text/plain"}, b"ok\n")
                return
            self.forward()

        def do_POST(self):
            self.forward()

        def reply(self, status, headers, data):
            self.send_response(status)
            for name, value in headers.items():
                if name.lower() not in RESPONSE_HEADERS_DROP:
                    self.send_header(name, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def forward(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            headers = {
                name: value
                for name, value in self.headers.items()
                if name.lower() not in REQUEST_HEADERS_DROP
            }
            try:
                requested = json.loads(body).get("model") if body else None
            except (ValueError, AttributeError):
                requested = None
            for attempt in range(1, args.max_tries + 1):
                start = time.time()
                req = urllib.request.Request(
                    upstream + self.path,
                    data=body,
                    method=self.command,
                    headers=headers,
                )
                record = {
                    "time": datetime.now(UTC).isoformat(),
                    "path": self.path,
                    "requested_model": requested,
                    "try": attempt,
                }
                try:
                    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                        status, resp_headers, data = (
                            resp.status,
                            resp.headers,
                            resp.read(),
                        )
                except urllib.error.HTTPError as exc:
                    status, resp_headers, data = exc.code, exc.headers, exc.read()
                except Exception as exc:  # noqa: BLE001 - any connection error or timeout becomes a 502
                    record.update(
                        status=None,
                        error=type(exc).__name__,
                        seconds=round(time.time() - start, 2),
                    )
                    log(record)
                    self.reply(
                        502,
                        {"Content-Type": "application/json"},
                        json.dumps(
                            {
                                "error": {
                                    "message": f"judge proxy: upstream {type(exc).__name__}",
                                    "type": "proxy_error",
                                }
                            }
                        ).encode(),
                    )
                    return
                banned = status == 403 and BAN_TEXT in data
                match = REQUEST_ID.search(data)
                reported = None
                if status == 200:
                    try:
                        reported = json.loads(data).get("model")
                    except (ValueError, AttributeError):
                        pass
                record.update(
                    status=status,
                    banned=banned,
                    seconds=round(time.time() - start, 2),
                    reported_model=reported,
                    request_id=match.group(1).decode() if match else None,
                )
                log(record)
                if banned and attempt < args.max_tries:
                    time.sleep(args.retry_delay)
                    continue
                self.reply(status, dict(resp_headers.items()), data)
                return

    server = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"judge proxy on http://{args.host}:{args.port} -> {upstream}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
