"""Image-observation episodes for CPU tests: an environment showing one image per user turn, and a fake chat engine
that expands each request's image placeholders with the tiny Qwen-VL processor, as vLLM returns its prompt ids."""

import asyncio
import base64
import io

import numpy as np
from PIL import Image

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration
from halo.environments.rollouts.ray_actors import EnvironmentActor

# The tiny processor resizes every image to 64x64: a (1, 4, 4) patch grid, 4 placeholders after the 2x2 merge.
IMAGE_SIDE = 64
PLACEHOLDERS_PER_IMAGE = 4
# What every fake turn samples: three ids of the tiny vocabulary, the last its eos.
SAMPLED_IDS = [4, 5, 1]


def png_data_uri(seed: int) -> str:
    """A seeded noise image as the PNG data URI an environment puts in an ``image_url`` part."""
    pixels = (np.random.RandomState(seed).rand(IMAGE_SIDE, IMAGE_SIDE, 3) * 255).astype("uint8")
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def image_turn(text: str, url: str) -> Message:
    return Message.user([{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}])


class ImageObservationEnvironment(EnvironmentBase):
    """Shows image ``seeds[0]`` on reset and the next seed after each turn, then ends; every episode grades 1."""

    def __init__(self, seeds: tuple[int, ...] = (1, 2), **kwargs):
        super().__init__(max_turns=len(seeds), **kwargs)
        self.seeds = seeds

    def _reset_single(self, prompt, context=None) -> Trajectory:
        trajectory = Trajectory()
        trajectory.add_message(image_turn(str(prompt), png_data_uri(self.seeds[0])))
        return trajectory

    def _step_single(self, trajectory, action, context=None) -> StepOutcome:
        turn = trajectory.num_turns
        done = turn >= len(self.seeds)
        if not done:
            trajectory.add_message(image_turn("Describe the image .", png_data_uri(self.seeds[turn])))
        return StepOutcome(trajectory, 0.0, done, False, {})

    def _grade_episode(self, trajectory, context=None) -> EpisodeGrade:
        return EpisodeGrade(objective=1.0)


def request_conversation(messages: list[dict]) -> tuple[list[dict], list[Image.Image]]:
    """A chat request as the processor's template reads it, and its images in placeholder order."""
    conversation, images = [], []
    for message in messages:
        content = message["content"]
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else []
        for part in content if isinstance(content, list) else []:
            if part["type"] == "image_url":
                payload = part["image_url"]["url"].split(",", 1)[1]
                images.append(Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB"))
                parts.append({"type": "image"})
            else:
                parts.append(part)
        conversation.append({"role": message["role"], "content": parts})
    return conversation, images


def processor_engine(processor, sent: list[list[dict]]):
    """An actor ``_generate`` stand-in: the prompt ids the processor expands from the request, as vLLM returns them,
    and :data:`SAMPLED_IDS`; each request is appended to ``sent``."""

    async def generate(client, url, messages, config, reasoning_effort=None) -> TurnGeneration:
        sent.append(messages)
        conversation, images = request_conversation(messages)
        text = processor.apply_chat_template(conversation, tokenize=False)
        encoded = processor(text=[text], images=[images] if images else None, return_tensors="pt")
        return TurnGeneration(
            "a square",
            [],
            "",
            len(SAMPLED_IDS),
            token_ids=list(SAMPLED_IDS),
            token_logprobs=[-1.0] * len(SAMPLED_IDS),
            prompt_token_ids=encoded["input_ids"][0].tolist(),
        )

    return generate


async def play_image_episode(processor, env_kwargs: dict | None = None, sent: list | None = None):
    """One episode of :class:`ImageObservationEnvironment` through the real actor off-cluster, against the processor
    engine."""
    cls = EnvironmentActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor.__init__(actor_id=0, env_type=(ImageObservationEnvironment, env_kwargs or {}), env_config={})
    actor._http_client = None
    actor._generate = processor_engine(processor, [] if sent is None else sent)
    return await actor.run_episode("Describe the image .", None, "http://engine", RolloutConfig(max_retries=0))


def image_episode(processor, env_kwargs: dict | None = None, sent: list | None = None):
    """:func:`play_image_episode` run to completion, for a suite without a coroutine runner."""
    return asyncio.run(play_image_episode(processor, env_kwargs, sent))
