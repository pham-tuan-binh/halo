"""Provider-neutral chat records and the ChatClient protocol used by the VLM policy.

Adapters translate these records to their provider format and turn provider
failures into ProviderError. Retries live in the policy, so every adapter
retries the same way. Only stdlib, numpy and pillow are imported here.
"""

from __future__ import annotations

import base64
import io
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np


class ProviderError(RuntimeError):
    """Model provider failure; the runner records it as an infrastructure failure.

    ``transient`` marks failures worth retrying (rate limit, 5xx, timeout,
    connection reset). A reply without usable code is a policy failure and never
    raises this.
    """

    def __init__(
        self,
        message: str,
        *,
        transient: bool = False,
        status: int | None = None,
        provider: str = "",
    ):
        super().__init__(message)
        self.transient = transient
        self.status = status
        self.provider = provider
        self.retries = 0


@dataclass(frozen=True)
class TextPart:
    """Text content of a message."""

    text: str


@dataclass(frozen=True)
class ImagePart:
    """One camera image: ``array`` (H, W, 3) uint8 or ``png`` bytes."""

    camera: str
    label: str = ""
    array: np.ndarray | None = None
    png: bytes | None = None


Part = TextPart | ImagePart


@dataclass(frozen=True)
class Message:
    """One chat message; ``parts`` keep text and images in reading order."""

    role: Literal["user", "assistant"]
    parts: tuple[Part, ...]

    @property
    def text(self) -> str:
        return "".join(p.text for p in self.parts if isinstance(p, TextPart))

    def n_images(self) -> int:
        return sum(1 for p in self.parts if isinstance(p, ImagePart))


@dataclass
class ChatResponse:
    """One model reply; ``raw`` is the provider object and is never serialized."""

    text: str
    usage: dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0
    model_id: str = ""
    stop_reason: str = ""
    reasoning: str = ""  # provider-side thinking text, when the provider returns it
    raw: Any = None


@runtime_checkable
class ChatClient(Protocol):
    """A chat model endpoint: ``provider`` and ``model`` name it in traces."""

    provider: str
    model: str

    def complete(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        max_tokens: int = 4096,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> ChatResponse: ...

    def describe(self) -> dict[str, Any]: ...


def encode_image(
    image: np.ndarray | bytes,
    *,
    fmt: str = "png",
    max_side_px: int | None = None,
    jpeg_quality: int = 90,
) -> tuple[str, bytes]:
    """Return ``(media_type, encoded bytes)`` for an RGB array or PNG bytes."""
    from PIL import Image

    if fmt not in ("png", "jpeg"):
        raise ValueError(f"Expected image format 'png' or 'jpeg', got {fmt!r}")
    if isinstance(image, (bytes, bytearray)):
        if fmt == "png" and max_side_px is None:
            return "image/png", bytes(image)
        pil = Image.open(io.BytesIO(image)).convert("RGB")
    else:
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.ndim != 3 or arr.shape[-1] < 3:
            raise ValueError(f"Expected image shape (H, W, 3), got {arr.shape}")
        pil = Image.fromarray(np.ascontiguousarray(arr[..., :3]).astype(np.uint8))
    if max_side_px and max(pil.size) > max_side_px:
        scale = max_side_px / max(pil.size)
        size = (max(1, round(pil.size[0] * scale)), max(1, round(pil.size[1] * scale)))
        pil = pil.resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    if fmt == "jpeg":
        pil.save(buf, format="JPEG", quality=jpeg_quality)
        return "image/jpeg", buf.getvalue()
    pil.save(buf, format="PNG")
    return "image/png", buf.getvalue()


def image_bytes(
    part: ImagePart, *, fmt: str = "png", max_side_px: int | None = None
) -> tuple[str, bytes]:
    """Encode an ImagePart; raise if it carries no data."""
    data = part.array if part.array is not None else part.png
    if data is None:
        raise ValueError(f"Image for camera {part.camera!r} has neither array nor png bytes")
    return encode_image(data, fmt=fmt, max_side_px=max_side_px)


def image_base64(
    part: ImagePart, *, fmt: str = "png", max_side_px: int | None = None
) -> tuple[str, str]:
    """Encode an ImagePart as ``(media_type, base64 text)`` for JSON APIs."""
    media_type, data = image_bytes(part, fmt=fmt, max_side_px=max_side_px)
    return media_type, base64.b64encode(data).decode("ascii")
