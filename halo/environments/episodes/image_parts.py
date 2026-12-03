"""An episode's image observations: the OpenAI ``image_url`` parts an environment puts in a user turn, the ids a rollout
records for the images each request carried, the compact form a finished trajectory crosses Ray in (each image's
bytes once, its parts pointing at them) and the cap on the images a view keeps."""

import base64
import hashlib
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from halo.environments.episodes.messages import Message, Trajectory

IMAGE_URL_PART_TYPE = "image_url"
# A compacted part's url: the scheme and the id of the image's bytes in ``Trajectory.images``.
COMPACT_IMAGE_SCHEME = "halo-image:"
# What an image a view drops leaves in its place, so the turn still reads as having shown one.
DROPPED_IMAGE_TEXT = "(an earlier image, no longer shown)"


def _is_image_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") == IMAGE_URL_PART_TYPE


def _part_url(part: dict[str, Any]) -> str:
    """The OpenAI form nests the url (``{"image_url": {"url": ...}}``); a bare string is accepted as vLLM does."""
    source = part.get(IMAGE_URL_PART_TYPE)
    url = source.get("url") if isinstance(source, dict) else source
    if not isinstance(url, str) or not url:
        raise ValueError(f"an image_url part carries no url: {sorted(part)}")
    return url


def image_id(url: str) -> str:
    """A compacted part's own id, else the SHA-256 of the url, which for a data URI is the id of its bytes."""
    if url.startswith(COMPACT_IMAGE_SCHEME):
        return url.removeprefix(COMPACT_IMAGE_SCHEME)
    return hashlib.sha256(url.encode()).hexdigest()


def content_image_ids(content: Any) -> list[str]:
    """The ids of a message content's image parts, in order; text content has none."""
    if not isinstance(content, list):
        return []
    return [image_id(_part_url(part)) for part in content if _is_image_part(part)]


def request_image_ids(messages: Sequence[dict[str, Any]]) -> tuple[str, ...]:
    """The ids of the images a chat request carries, in the order its render places their placeholders."""
    return tuple(i for message in messages for i in content_image_ids(message.get("content")))


def logged_content(content: Any) -> Any:
    """A parts list as its text, each image as ``[image <id prefix>]``; any other content as is."""
    if not isinstance(content, list):
        return content
    return "".join(
        f"[image {image_id(_part_url(part))[:12]}]" if _is_image_part(part) else str(part.get("text", ""))
        for part in content
        if isinstance(part, dict)
    )


def carries_images(trajectory: Trajectory | None) -> bool:
    if trajectory is None:
        return False
    return bool(trajectory.images) or any(content_image_ids(m.content) for m in trajectory.messages)


def _decoded_data_uri(url: str) -> bytes:
    header, sep, payload = url.partition(",")
    if not (sep and header.startswith("data:image/") and header.endswith(";base64")):
        raise ValueError(
            f"an image observation's url is {url[:48]!r}..., not a base64 data URI (data:image/<format>;base64,...): "
            "the trainer fetches nothing, so it could not read the pixels the engine was sent"
        )
    return base64.b64decode(payload, validate=True)


def compact_trajectory_images(trajectory: Trajectory) -> None:
    """Moves each image's bytes into ``trajectory.images`` once, by id, and points its parts there, so the record holds
    no base64 and no image twice. In place, on a finished episode only: the engine reads the original urls."""
    for message in trajectory.messages:
        if not isinstance(message.content, list) or not any(_is_image_part(p) for p in message.content):
            continue
        parts = []
        for part in message.content:
            if not _is_image_part(part) or _part_url(part).startswith(COMPACT_IMAGE_SCHEME):
                parts.append(part)
                continue
            url = _part_url(part)
            key = image_id(url)
            if key not in trajectory.images:
                trajectory.images[key] = _decoded_data_uri(url)
            parts.append({"type": IMAGE_URL_PART_TYPE, IMAGE_URL_PART_TYPE: {"url": COMPACT_IMAGE_SCHEME + key}})
        message.content = parts


def keep_last_images(messages: Sequence[Message], keep: int) -> list[Message]:
    """The messages with only their last ``keep`` image parts, every earlier one replaced by
    :data:`DROPPED_IMAGE_TEXT`; a message that loses none is passed through as is."""
    remaining = sum(len(content_image_ids(m.content)) for m in messages)
    view = []
    for message in messages:
        shown = len(content_image_ids(message.content))
        drop = min(max(remaining - keep, 0), shown)
        remaining -= shown
        if not drop:
            view.append(message)
            continue
        content = []
        for part in message.content:
            if _is_image_part(part) and drop:
                drop -= 1
                part = {"type": "text", "text": DROPPED_IMAGE_TEXT}
            content.append(part)
        view.append(replace(message, content=content))
    return view
