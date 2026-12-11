"""File-bridge chat client: an external agent serves model calls through a directory.

Each ``complete`` call publishes ``<bridge_dir>/req_NNNN/`` with ``request.md``
(system prompt and full conversation as the model reads it, images as
``<<IMAGE: file>>`` lines), ``request.json`` (the same in OpenAI chat format, images
as file references) and the
image files. The directory is built under a staging name and renamed into
place, so a server never sees a partial request. The client then waits for
``response.md``, which the server writes as ``response.md.tmp`` and renames.
A timeout, or a ``DONE`` file while waiting, raises ProviderError and marks the
request ``ABANDONED``.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .base import ChatResponse, ImagePart, Message, ProviderError, TextPart, image_bytes

DEFAULT_BRIDGE_DIR = "runs/vlm_bridge"

PROTOCOL_MD = """\
# VLM file-bridge protocol

This directory carries model calls from a robot-control policy to a server.
The server plays a frozen vision-language model behind an API: it knows only
what each request contains.

## Files

- `server.json`: written once by the server at start,
  `{"model": "<model id>", "served_by": "delegated agent"}`.
- `req_NNNN/`: one directory per model call, numbered in order. It is complete
  when it becomes visible.
  - `request.md`: system prompt and the whole conversation so far, in order.
  - `img_NN_<camera>.png`: images referenced in request.md by
    `<<IMAGE: img_NN_<camera>.png>>` lines.
  - `request.json`: the same content, structured.
- A request is pending while it has neither `response.md` nor `ABANDONED`.
- `DONE`: stop serving.

## Answering a request

1. Read `req_NNNN/request.md` and view every image it references.
2. Reply as the model: brief reasoning, then exactly one fenced ```python
   block, nothing after it. The system prompt in the request states the format.
3. Write the reply to `req_NNNN/response.md.tmp`, then
   `mv req_NNNN/response.md.tmp req_NNNN/response.md`.
4. Wait for the next request: `python abc-halo/pipeline/bridge_wait.py <bridge_dir>` blocks
   and prints the next pending request directory, or `DONE`.

## Rules

- Use only the request's own text and images. Read nothing else: no trace or
  episode files, no evaluator output, no source code, no other runs.
- Never run the simulator or the reply's code. The client executes it.
- Carry nothing between conversations. `conversation_id` (request.json and the
  first line of request.md) changes at every new episode.
"""


def _safe_name(camera: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in camera) or "img"


def _png_size_px(data: bytes) -> tuple[int, int]:
    """Width and height from a PNG header (bytes 16..24)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return 0, 0
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


class BridgeChatClient:
    """Chat client whose replies come from a server watching ``bridge_dir``."""

    provider = "bridge"

    def __init__(
        self,
        model: str = "agent",
        *,
        bridge_dir: str | os.PathLike | None = None,
        poll_s: float = 0.5,
        timeout_s: float = 3 * 3600.0,
    ):
        self.model = model or "agent"  # label; the served model id comes from server.json
        root = bridge_dir or os.environ.get("ABC_VLM_BRIDGE_DIR") or DEFAULT_BRIDGE_DIR
        self.bridge_dir = Path(root)
        self.poll_s = float(poll_s)
        self.timeout_s = float(timeout_s)
        self.conversation_id = uuid.uuid4().hex[:12]
        self._call_index = 0
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        protocol = self.bridge_dir / "PROTOCOL.md"
        if not protocol.exists():
            tmp = self.bridge_dir / f".PROTOCOL.md.{uuid.uuid4().hex[:6]}"
            tmp.write_text(PROTOCOL_MD)
            os.replace(tmp, protocol)

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "label": self.model,
            "bridge_dir": str(self.bridge_dir),
            "server": self.server_info(),
            "poll_s": self.poll_s,
            "timeout_s": self.timeout_s,
        }

    def server_info(self) -> dict[str, Any]:
        path = self.bridge_dir / "server.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError as e:
            return {"error": f"server.json is not valid JSON: {e}"}

    def new_conversation(self) -> None:
        """Start a new conversation id; VLMPolicy.reset calls this at every episode."""
        self.conversation_id = uuid.uuid4().hex[:12]
        self._call_index = 0

    def _write_request(
        self, stage: Path, system: str, messages: Sequence[Message], sampling: dict[str, Any]
    ) -> tuple[int, int]:
        """Write request files into ``stage``; return (images, estimated input tokens)."""
        header = f"<!-- conversation {self.conversation_id} | call {self._call_index} -->"
        lines = [header, "", "=== SYSTEM ===", system.rstrip(), ""]
        # request.json keeps OpenAI chat format with images as file references (docs/STYLE.md).
        json_messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        n_images = 0
        n_chars = len(system)
        n_pixels = 0
        for i, message in enumerate(messages, 1):
            lines.append(f"=== {message.role.upper()} (message {i}) ===")
            content: list[dict[str, Any]] = []
            for part in message.parts:
                if isinstance(part, TextPart):
                    lines.append(part.text)
                    n_chars += len(part.text)
                    content.append({"type": "text", "text": part.text})
                elif isinstance(part, ImagePart):
                    n_images += 1
                    name = f"img_{n_images:02d}_{_safe_name(part.camera)}.png"
                    _, data = image_bytes(part)
                    (stage / name).write_bytes(data)
                    width_px, height_px = _png_size_px(data)
                    n_pixels += width_px * height_px
                    label = f", label {part.label!r}" if part.label else ""
                    lines.append(
                        f"<<IMAGE: {name}>>  (camera {part.camera!r}{label}, {width_px}x{height_px})"
                    )
                    content.append({"type": "image_url", "image_url": {"url": name}})
            lines.append("")
            if message.role == "assistant":
                json_messages.append({"role": "assistant", "content": message.text})
            else:
                json_messages.append({"role": "user", "content": content})
        lines.append("=== END OF REQUEST: the next message is the assistant's reply ===")
        request = {
            "conversation_id": self.conversation_id,
            "call_index": self._call_index,
            "label": self.model,
            "sampling": sampling,
            "messages": json_messages,
            "n_images": n_images,
        }
        (stage / "request.json").write_text(json.dumps(request, indent=1))
        (stage / "request.md").write_text("\n".join(lines) + "\n")
        # Rough estimate: 4 characters per token, one token per 750 pixels (Claude's image rule).
        return n_images, n_chars // 4 + n_pixels // 750

    def _publish(self, stage: Path) -> Path:
        numbers = [int(p.name[4:]) for p in self.bridge_dir.glob("req_*") if p.name[4:].isdigit()]
        number = max(numbers, default=0) + 1
        for _ in range(1000):
            target = self.bridge_dir / f"req_{number:04d}"
            if not target.exists():
                try:
                    # rename is atomic and fails when another client took the number first
                    os.rename(stage, target)
                    return target
                except OSError:
                    pass
            number += 1
        raise ProviderError(
            f"Could not allocate a request directory in {self.bridge_dir}", provider=self.provider
        )

    def complete(
        self, system, messages, *, max_tokens=4096, temperature=None, seed=None
    ) -> ChatResponse:
        self._call_index += 1
        stage = self.bridge_dir / f".staging_{uuid.uuid4().hex}"
        stage.mkdir()
        sampling = {"max_tokens": max_tokens, "temperature": temperature, "seed": seed}
        n_images, estimated_input_tokens = self._write_request(stage, system, messages, sampling)
        request_dir = self._publish(stage)
        response_path = request_dir / "response.md"
        start_s = time.monotonic()
        while not response_path.exists():
            if (self.bridge_dir / "DONE").exists():
                (request_dir / "ABANDONED").write_text("DONE present while the client waited\n")
                raise ProviderError(
                    f"Bridge DONE file present while waiting for {request_dir.name}",
                    provider=self.provider,
                )
            if time.monotonic() - start_s > self.timeout_s:
                (request_dir / "ABANDONED").write_text(
                    f"client timed out after {self.timeout_s:.0f} s\n"
                )
                raise ProviderError(
                    f"Expected {response_path} within {self.timeout_s:.0f} s, got no response",
                    provider=self.provider,
                )
            time.sleep(self.poll_s)
        latency_s = time.monotonic() - start_s
        text = response_path.read_text()
        server = self.server_info()
        return ChatResponse(
            text=text,
            usage={
                "input_tokens": None,
                "output_tokens": None,
                "estimated_input_tokens": estimated_input_tokens,
                "estimated_output_tokens": len(text) // 4,
            },
            latency_s=latency_s,
            model_id=str(server.get("model") or f"bridge:{self.model}"),
            stop_reason="end_turn",
            raw={"request_dir": str(request_dir), "server": server, "n_images": n_images},
        )
