"""A stand-in model endpoint for tests and local runs: replays one recording's replies over the OpenAI API.

    python -m abc_space.stub_server <bundle>/episodes/<id>/episode.json --port 8011

``POST /v1/chat/completions`` answers with the recording's reply for the turn the request is at (the number of
assistant messages it already holds); ``GET /v1/models`` lists ``stub``. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def serve(replies: list[str], port: int) -> ThreadingHTTPServer:
    """Start the stub on ``port`` in a daemon thread; returns the server (``shutdown()`` stops it)."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            self._send({"data": [{"id": "stub", "object": "model"}]})

        def do_POST(self) -> None:  # noqa: N802
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            turn = sum(1 for m in request["messages"] if m["role"] == "assistant")
            text = (
                replies[turn]
                if turn < len(replies)
                else "```python\ndone('the recording has no more turns')\n```"
            )
            self._send(
                {
                    "choices": [
                        {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
                    ]
                }
            )

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("episode", type=Path, help="A bundle's episode.json")
    p.add_argument("--port", type=int, default=8011)
    args = p.parse_args()
    replies = [t["reply"] for t in json.loads(args.episode.read_text())["turns"]]
    serve(replies, args.port).serve_forever()


if __name__ == "__main__":
    main()
