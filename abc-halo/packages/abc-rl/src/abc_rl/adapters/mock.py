"""Deterministic scripted chat client for offline tests of the VLM path.

``replies`` is a list of strings (returned in order, the last one repeated) or
a callable ``fn(call_index, system, messages) -> str``. ``errors`` maps a call
index to an exception raised on that call. Every call is kept in ``calls``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from .base import ChatResponse, Message, ProviderError

_DEFAULT_REPLIES: tuple[str, ...] = (
    "Inspect the scene and the robot state first.\n\n"
    "```python\n"
    "s = robot.state()\n"
    "print('left', s.left.pose.position, 'right', s.right.pose.position)\n"
    "show(robot.look('top'), label='top view')\n"
    "```",
    "Small test motion with the left arm, then back home.\n\n"
    "```python\n"
    "p = robot.state().left.pose\n"
    "r = robot.move(left=p.offset(dz=0.02), duration=1.0)\n"
    "print(r.status, r.message)\n"
    "robot.home()\n"
    "```",
    "Finished.\n\n```python\ndone('mock policy finished')\n```",
)

Replies = Sequence[str] | Callable[[int, str, Sequence[Message]], str]


class MockChatClient:
    """Chat client that returns scripted replies and records every request."""

    provider = "mock"

    def __init__(
        self,
        replies: Replies | None = None,
        *,
        model: str = "mock-1",
        errors: dict[int, Exception] | None = None,
    ):
        self.model = model
        self._replies = _DEFAULT_REPLIES if replies is None else replies
        self._errors = dict(errors or {})
        self.calls: list[dict[str, Any]] = []

    def describe(self) -> dict[str, Any]:
        return {"provider": self.provider, "model": self.model}

    def complete(
        self, system, messages, *, max_tokens=4096, temperature=None, seed=None
    ) -> ChatResponse:
        index = len(self.calls)
        self.calls.append(
            {
                "system": system,
                "messages": list(messages),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "seed": seed,
            }
        )
        if index in self._errors:
            raise self._errors[index]
        if callable(self._replies):
            text = self._replies(index, system, messages)
        elif self._replies:
            text = self._replies[min(index, len(self._replies) - 1)]
        else:
            raise ProviderError("Expected at least one scripted reply, got none", provider="mock")
        n_images = sum(m.n_images() for m in messages)
        n_chars = len(system) + sum(len(m.text) for m in messages)
        # Rough token estimate: 4 characters per token, about 400 tokens per 640x480 image.
        usage = {"input_tokens": n_chars // 4 + 400 * n_images, "output_tokens": len(text) // 4}
        return ChatResponse(text=text, usage=usage, model_id=self.model, stop_reason="end_turn")
