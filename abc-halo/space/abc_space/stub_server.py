"""OpenAI-compatible stub that answers with a saved model episode's replies, turn by turn.

For testing the model path without a GPU: the Space's live tab, pointed at this server, sends real
requests (images as data URIs, the contract's sampling fields) and gets back what the model wrote
at that turn. Turn ``k`` is the number of assistant messages in the request. Every request's
shape is kept in memory (never the key) for tests. Standard library only.

    python -m abc_space.stub_server saved_episodes.jsonl --id <record id> --port 8011
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class _Handler(BaseHTTPRequestHandler):
    replies: list[str] = []
    model = "stub"
    requests: list[dict[str, Any]] = []
    lock = threading.Lock()

    def _send(self, payload: dict[str, Any], status: int = 200) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/").endswith("/models"):
            self._send({"object": "list", "data": [{"id": self.model, "object": "model"}]})
        else:
            self._send({"status": "ok"})

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = body.get("messages") or []
        turn = sum(1 for m in messages if m.get("role") == "assistant")
        images = sum(
            1
            for m in messages
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if p.get("type") == "image_url"
        )
        with self.lock:
            self.requests.append(
                {
                    "turn": turn,
                    "images": images,
                    "has_auth": bool(self.headers.get("Authorization")),
                    "fields": sorted(k for k in body if k != "messages"),
                    "temperature": body.get("temperature"),
                    "max_tokens": body.get("max_tokens"),
                    "chat_template_kwargs": body.get("chat_template_kwargs"),
                }
            )
        if turn >= len(self.replies):
            self._send({"error": {"message": "the recording has no further turn"}}, status=400)
            return
        text = self.replies[turn]
        self._send(
            {
                "id": f"stub-{turn}",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model", self.model),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": len(text) // 4,
                    "total_tokens": 1,
                },
            }
        )

    def log_message(self, *args: Any) -> None:
        pass


def start(
    replies: list[str], port: int = 0, model: str = "stub"
) -> tuple[ThreadingHTTPServer, type]:
    """Serve ``replies`` on 127.0.0.1 in a daemon thread; returns the server and its handler class
    (``.requests`` holds what was asked). Base URL: ``http://127.0.0.1:<port>/v1``."""
    handler = type(
        "Handler", (_Handler,), {"replies": list(replies), "model": model, "requests": []}
    )
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, handler


def main() -> None:
    from .saved import load_records  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("saved")
    p.add_argument("--id", default=None, help="Record id (default: the first record).")
    p.add_argument("--port", type=int, default=8011)
    args = p.parse_args()
    records = load_records(args.saved)
    record = next(r for r in records if args.id in (None, r["id"]))
    server, _ = start(record["replies"], args.port)
    print(
        f"serving {record['id']} ({record['task']} seed {record['seed']} {record['perturbation']}) "
        f"at http://127.0.0.1:{server.server_address[1]}/v1",
        flush=True,
    )
    threading.Event().wait()


if __name__ == "__main__":
    main()
