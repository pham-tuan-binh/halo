#!/usr/bin/env python
"""Image observations on the rollout side: the per-turn record of the images each request carried, the compact form a
finished trajectory crosses Ray in, and the view's cap on the images a prompt keeps."""

import base64
import io
import pickle

import pytest
from PIL import Image

from halo.environments.episodes.image_parts import (
    COMPACT_IMAGE_SCHEME,
    DROPPED_IMAGE_TEXT,
    compact_trajectory_images,
    content_image_ids,
    image_id,
    logged_content,
    request_image_ids,
)
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import TurnGeneration, step_context_from_generation
from tests.common.image_episodes import (
    ImageObservationEnvironment,
    image_turn,
    play_image_episode,
    png_data_uri,
)
from tests.common.tiny_processors import tiny_processor


def _three_image_history() -> list[Message]:
    return [
        image_turn("first", png_data_uri(1)),
        Message.assistant("one"),
        image_turn("second", png_data_uri(2)),
        Message.assistant("two"),
        image_turn("third", png_data_uri(3)),
    ]


def test_compaction_stores_each_image_once_as_bytes_and_keeps_its_id():
    """An image shown twice crosses Ray once, as raw bytes, and every part still names the image the engine saw."""
    shown_twice = png_data_uri(7)
    trajectory = Trajectory(
        messages=[image_turn("a", shown_twice), Message.assistant("x"), image_turn("b", shown_twice)]
    )
    before = [content_image_ids(m.content) for m in trajectory.messages]

    compact_trajectory_images(trajectory)
    compact_trajectory_images(trajectory)

    assert [content_image_ids(m.content) for m in trajectory.messages] == before
    assert list(trajectory.images) == [image_id(shown_twice)]
    assert trajectory.images[image_id(shown_twice)] == base64.b64decode(shown_twice.split(",", 1)[1])
    assert Image.open(io.BytesIO(trajectory.images[image_id(shown_twice)])).size == (64, 64)
    assert b"data:image" not in pickle.dumps(trajectory)
    assert trajectory.messages[0].content[1]["image_url"]["url"].startswith(COMPACT_IMAGE_SCHEME)


def test_compaction_refuses_an_image_the_trainer_could_not_read():
    trajectory = Trajectory(messages=[image_turn("a", "https://example.com/frame.png")])
    with pytest.raises(ValueError, match="not a base64 data URI"):
        compact_trajectory_images(trajectory)


def test_the_view_keeps_the_last_images_and_marks_the_dropped_ones():
    env = ImageObservationEnvironment(max_prompt_images=2)
    history = _three_image_history()

    view = env.observation_view(history)

    assert env.rewrites_history_in_view, "a capped view rewrites earlier turns, so only per-turn rows match it"
    assert [len(content_image_ids(m.content)) for m in view] == [0, 0, 1, 0, 1]
    assert view[0].content[1] == {"type": "text", "text": DROPPED_IMAGE_TEXT}
    assert content_image_ids(view[4].content) == [image_id(png_data_uri(3))]
    assert len(content_image_ids(history[0].content)) == 1, "the view must not edit the trajectory's own record"


def test_an_uncapped_view_shows_every_image_and_rewrites_nothing():
    env = ImageObservationEnvironment()
    view = env.observation_view(_three_image_history())
    assert not env.rewrites_history_in_view
    assert sum(len(content_image_ids(m.content)) for m in view) == 3


def test_the_image_cap_refuses_a_non_positive_count():
    with pytest.raises(ValueError, match="max_prompt_images"):
        ImageObservationEnvironment(max_prompt_images=0)


def test_a_text_request_stamps_no_image_ids():
    """A text episode's assistant turns carry exactly what they did before images existed."""
    request = [{"role": "user", "content": "2+2?"}]
    context = step_context_from_generation(
        None, TurnGeneration("4", [], "", 1, token_ids=[3]), prompt_image_ids=request_image_ids(request)
    )
    assert "prompt_image_ids" not in context


async def test_an_actor_episode_records_each_turns_images_and_ships_them_compact():
    """Through the real actor: each assistant turn names the images its own request carried (under the view's cap),
    and the result that crosses Ray holds each image once and no base64."""
    processor = tiny_processor("qwen3_5_moe")
    sent: list[list[dict]] = []

    result = await play_image_episode(processor, {"max_prompt_images": 1}, sent)

    assert result.error is None, result.error
    first, second = image_id(png_data_uri(1)), image_id(png_data_uri(2))
    assert [request_image_ids(request) for request in sent] == [(first,), (second,)]
    turns = [m for m in result.trajectory.messages if m.role == "assistant"]
    assert [m.prompt_image_ids for m in turns] == [(first,), (second,)]
    assert set(result.trajectory.images) == {first, second}
    assert b"data:image" not in pickle.dumps(result)


def test_the_completions_log_names_images_without_their_payload():
    content = [{"type": "text", "text": "look: "}, {"type": "image_url", "image_url": {"url": png_data_uri(1)}}]
    logged = logged_content(content)
    assert logged == f"look: [image {image_id(png_data_uri(1))[:12]}]"
    assert logged_content("plain") == "plain"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
