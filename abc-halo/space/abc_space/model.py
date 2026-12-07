"""The served model behind an OpenAI-compatible endpoint: its state, and one reply per request.

The request is the chat the environment would send (system prompt, every turn, images inline) with the
contract's sampling settings; the reply is whatever the endpoint returns, executed like any other cell.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx
import yaml

#: How long a reachable endpoint's state is trusted before it is asked again.
_STATUS_TTL_S = 30.0


class ModelUnavailable(RuntimeError):
    """No endpoint configured, or it did not answer in time (cold start, down)."""


class ModelEndpoint:
    def __init__(
        self, base_url: str, model: str, api_key: str, contract: Path, timeout_s: float = 180.0
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        spec = yaml.safe_load(contract.read_text())
        self.temperature = float(spec.get("rollout_temperature", 0.7))
        self.max_tokens = int(spec.get("rollout_max_tokens", 1536))
        self.timeout_s = timeout_s
        self._status: tuple[float, dict[str, Any]] | None = None

    def __repr__(self) -> str:  # never the key
        return f"ModelEndpoint(model={self.model!r}, configured={self.configured})"

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.model)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key or 'EMPTY'}"}

    def status(self) -> dict[str, Any]:
        """``off`` (no endpoint configured), ``ready``, or ``cold`` with the reason, for the browser."""
        if not self.configured:
            return {"state": "off", "detail": "No model endpoint is configured for this Space."}
        if self._status and time.monotonic() - self._status[0] < _STATUS_TTL_S:
            return self._status[1]
        try:
            r = httpx.get(f"{self.base_url}/models", headers=self._headers(), timeout=5.0)
            r.raise_for_status()
            out = {"state": "ready", "detail": f"{self.model} is answering."}
        except Exception as exc:
            out = {
                "state": "cold",
                "detail": f"The model endpoint did not answer ({type(exc).__name__}); it may be starting.",
            }
        self._status = (time.monotonic(), out)
        return out

    def reply(self, messages: list[dict[str, Any]]) -> str:
        if not self.configured:
            raise ModelUnavailable("No model endpoint is configured for this Space.")
        body = {
            "model": self.model,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            r = httpx.post(
                f"{self.base_url}/chat/completions",
                json=body,
                headers=self._headers(),
                timeout=self.timeout_s,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""
        except Exception as exc:
            self._status = None
            raise ModelUnavailable(f"The model endpoint failed: {type(exc).__name__}") from None
