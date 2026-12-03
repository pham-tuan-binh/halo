"""A stub OpenAI-compatible chat server for the CPU smoke: every reply is one fixed cell.

    python abc-halo/pipeline/stub_server.py --port 0 --port-file /tmp/stub.port

Answers ``POST /v1/chat/completions`` with a plan and a cell that reads the robot state
and calls ``done()``, so each episode is one turn; ``GET /v1/models`` lists the model
names it was asked about; ``GET /health`` answers 200. It proves the plumbing (rows ->
environment -> requests -> grading -> result files), never a score. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPLY = (
    "Plan: read the arm state, then finish.\n"
    "```python\nprint(robot.state())\ndone('stub reply')\n```"
)


class _Handler(BaseHTTPRequestHandler):
    models: set[str] = set()
    lock = threading.Lock()

    def _send(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/").endswith("/models"):
            with self.lock:
                names = sorted(self.models) or ["stub"]
            self._send({"object": "list", "data": [{"id": m, "object": "model"} for m in names]})
        else:
            self._send({"status": "ok"})

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = body.get("model", "stub")
        with self.lock:
            self.models.add(model)
        self._send(
            {
                "id": "stub",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": REPLY},
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        )

    def log_message(self, *args) -> None:
        pass


def start(port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """Serve on 127.0.0.1 in a daemon thread; returns the server and its ``/v1`` base URL."""
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--port-file", type=Path, default=None)
    args = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), _Handler)
    if args.port_file:
        args.port_file.write_text(str(server.server_address[1]))
    print(f"stub_server url=http://127.0.0.1:{server.server_address[1]}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
