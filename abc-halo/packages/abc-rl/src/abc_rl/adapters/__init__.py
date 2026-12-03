"""Model adapters for the VLM policy; provider dependencies are imported only here.

Spec grammar, the part after ``vlm:`` in a policy spec:

    mock                          scripted replies, offline
    bridge[:<label>]              file bridge served by an external agent
    openai:<model>[@<base_url>]   OpenAI-compatible chat completions (vLLM, SGLang, Ollama)
"""

from __future__ import annotations

from typing import Any

from .base import ChatClient, ChatResponse, ImagePart, Message, ProviderError, TextPart

__all__ = [
    "ChatClient",
    "ChatResponse",
    "ImagePart",
    "Message",
    "ProviderError",
    "TextPart",
    "client_option_names",
    "make_chat_client",
    "parse_spec",
]

_CLIENT_OPTIONS: dict[str, frozenset[str]] = {
    "mock": frozenset({"replies", "errors"}),
    "bridge": frozenset({"bridge_dir", "poll_s", "timeout_s"}),
    "openai": frozenset(
        {"base_url", "api_key", "timeout_s", "image_format", "max_image_side_px", "extra_body"}
    ),
}


def parse_spec(spec: str) -> tuple[str, str, dict[str, Any]]:
    """Split ``openai:Qwen/X@http://h:8000/v1`` into ("openai", "Qwen/X", {"base_url": ...})."""
    spec = spec.strip().removeprefix("vlm:")
    adapter, _, rest = spec.partition(":")
    adapter = adapter.lower()
    if adapter not in _CLIENT_OPTIONS:
        raise ValueError(
            f"Unknown VLM adapter {adapter!r} in {spec!r}; expected one of {sorted(_CLIENT_OPTIONS)}"
        )
    if adapter == "openai":
        # Model ids may contain ':' (Ollama tags) but not '@'; the URL follows '@'.
        model, sep, base_url = rest.partition("@")
        return adapter, model, ({"base_url": base_url} if sep else {})
    return adapter, rest, {}


def client_option_names(adapter: str) -> frozenset[str]:
    return _CLIENT_OPTIONS.get(adapter, frozenset())


def make_chat_client(spec: str, **options: Any) -> ChatClient:
    """Build the chat client for an adapter spec; unknown options are ignored."""
    adapter, model, spec_options = parse_spec(spec)
    allowed = _CLIENT_OPTIONS[adapter]
    kwargs = {
        k: v for k, v in {**spec_options, **options}.items() if k in allowed and v is not None
    }
    if adapter == "mock":
        from .mock import MockChatClient

        return MockChatClient(model=model or "mock-1", **kwargs)
    if adapter == "bridge":
        from .bridge import BridgeChatClient

        return BridgeChatClient(model or "agent", **kwargs)
    from .openai_compat import OpenAICompatChatClient

    return OpenAICompatChatClient(model, **kwargs)
