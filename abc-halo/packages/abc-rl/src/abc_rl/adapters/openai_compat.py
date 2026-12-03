"""Chat client for any OpenAI-compatible /chat/completions endpoint (vLLM, SGLang, Ollama).

Uses urllib only. Images go as ``image_url`` parts with data URLs. ``seed`` and
``temperature`` are forwarded; vLLM honours both, which repeated-attempt
studies from one initial state need.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

from .base import ChatResponse, ImagePart, Message, ProviderError, TextPart, image_base64

_DEFAULT_BASE_URL = "http://localhost:8000/v1"


class OpenAICompatChatClient:
    """Chat client for an OpenAI-compatible endpoint at ``base_url``."""

    provider = "openai"

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 300.0,
        image_format: str = "png",
        max_image_side_px: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ):
        if not model:
            raise ValueError("Expected a model id for the openai adapter, got ''")
        self.model = model
        base = base_url or os.environ.get("VLM_OPENAI_BASE_URL") or _DEFAULT_BASE_URL
        self.base_url = base.rstrip("/")
        # vLLM without --api-key accepts any bearer token.
        self._api_key = (
            api_key
            or os.environ.get("VLM_OPENAI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or "EMPTY"
        )
        self.timeout_s = timeout_s
        self.image_format = image_format
        self.max_image_side_px = max_image_side_px
        self.extra_body = dict(extra_body or {})

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "image_format": self.image_format,
            "max_image_side_px": self.max_image_side_px,
            "extra_body": self.extra_body,
        }

    def to_provider(self, system: str, messages: Sequence[Message]) -> list[dict[str, Any]]:
        """Translate neutral messages to the chat-completions ``messages`` list."""
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m.role == "assistant":
                out.append({"role": "assistant", "content": m.text})
                continue
            parts: list[dict[str, Any]] = []
            for p in m.parts:
                if isinstance(p, TextPart) and p.text:
                    parts.append({"type": "text", "text": p.text})
                elif isinstance(p, ImagePart):
                    media_type, data = image_base64(
                        p, fmt=self.image_format, max_side_px=self.max_image_side_px
                    )
                    url = f"data:{media_type};base64,{data}"
                    parts.append({"type": "image_url", "image_url": {"url": url}})
            out.append({"role": "user", "content": parts or [{"type": "text", "text": "(empty)"}]})
        return out

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            transient = e.code in (408, 409, 429) or e.code >= 500
            raise ProviderError(
                f"HTTP {e.code} from {self.base_url}: {detail}",
                transient=transient,
                status=e.code,
                provider=self.provider,
            ) from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise ProviderError(
                f"{type(e).__name__} contacting {self.base_url}: {e}",
                transient=True,
                provider=self.provider,
            ) from e

    def complete(
        self, system, messages, *, max_tokens=4096, temperature=None, seed=None
    ) -> ChatResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self.to_provider(system, messages),
            "max_tokens": int(max_tokens),
        }
        if temperature is not None:
            body["temperature"] = float(temperature)
        if seed is not None:
            body["seed"] = int(seed)
        body.update(self.extra_body)
        start_s = time.monotonic()
        data = self._post("/chat/completions", body)
        latency_s = time.monotonic() - start_s
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(
                f"Expected 'choices[0].message' in response, got {str(data)[:300]!r}",
                provider=self.provider,
            ) from e
        usage = data.get("usage") or {}
        return ChatResponse(
            text=message.get("content") or "",
            usage={
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
            },
            latency_s=latency_s,
            model_id=str(data.get("model", self.model)),
            stop_reason=str(choice.get("finish_reason")),
            reasoning=message.get("reasoning_content") or message.get("reasoning") or "",
            raw=data,
        )
