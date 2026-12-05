"""Image rows for environmental GRPO CPU tests: each image-row family's tiny policy at its tiny processor's vocabulary,
and a trainer host whose row, stack and scoring paths are the real ones."""

import types
from collections import defaultdict
from collections.abc import Callable
from typing import NamedTuple

import torch
from transformers import Gemma4ImageProcessor, Gemma4Processor, Gemma4VideoProcessor
from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.turn_images import resolve_image_row_family
from halo.trainers.grpo.rollout.completions_logging import unbounded_completion_logs
from tests.common.image_episodes import ImageObservationEnvironment
from tests.common.tiny_models import (
    TINY_MOE_VLM_FAMILIES,
    TINY_QWEN3_VL_FAMILY,
    tiny_family_model,
    word_level_tokenizer,
)
from tests.common.tiny_processors import tiny_processor
from tests.common.world_metrics import attach_world_metrics

# Gemma 4's processor reads each marker off its tokenizer by attribute.
_GEMMA4_MARKERS = {
    "image_token": "<|image|>",
    "boi_token": "<|image>",
    "eoi_token": "<image|>",
    "audio_token": "<|audio|>",
    "boa_token": "<|audio>",
    "eoa_token": "<audio|>",
}
# The smallest soft-token budget the processor takes: a 64x64 frame resizes to 24x24 patches, 64 placeholders.
_GEMMA4_MAX_SOFT_TOKENS = 70


def tiny_vision_policy(processor) -> torch.nn.Module:
    """The tiny Qwen3-VL composite at ``processor``'s vocabulary and image placeholder, seeded."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_QWEN3_VL_FAMILY, processor.tokenizer)
    model.config.image_token_id = processor.image_token_id
    model.config.video_token_id = processor.video_token_id
    return model


def image_rows_host(model, processor, *, env=None, train_on_image_observations: bool = True):
    """A trainer stand-in whose tokenize, stack and scoring paths are real, scoring through ``model``'s full logits."""
    host = attach_world_metrics(object.__new__(DistributedAsyncEnvironmentalGRPOTrainer))
    host.model = model
    host.args = types.SimpleNamespace(
        per_device_train_batch_size=2, per_device_eval_batch_size=2, steps_per_generation=2
    )
    host.accelerator = types.SimpleNamespace(unwrap_model=lambda module: module, is_main_process=False)
    host.async_config = AsyncRolloutConfig(train_on_image_observations=train_on_image_observations)
    host._rollout_env = env or ImageObservationEnvironment()
    host._tokenizer = processor.tokenizer
    host._tokenizer.model_max_length = 512
    host._batch_errors = BatchBuildFence()
    host._warned_once = set()
    host._is_correction = False
    host._use_chunked_grpo_logprobs = True
    host._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    host._logs = unbounded_completion_logs()
    host.temperature = 1.0
    host.model_kwarg_keys = {"logits_to_keep"}
    host._entropy_bonus_enabled = False
    host.pad_token_id, host.eos_token_id = processor.tokenizer.pad_token_id, processor.tokenizer.eos_token_id
    if train_on_image_observations:
        host._image_rows = resolve_image_row_family(model, processor.image_processor)
        host._SCORED_BATCHES_CARRY_IMAGES = True
    return host


class ImageFamilyCase(NamedTuple):
    """A family's tiny processor and policy, the placeholders one test frame expands to, the policy's vision tower, how
    many images one tower call encodes, and a tower weight that takes a gradient only when a forward shows an image."""

    processor: object
    model: torch.nn.Module
    placeholders_per_image: int
    tower: torch.nn.Module
    tower_images: Callable[[torch.Tensor], int]
    tower_weight: Callable[[], torch.Tensor]


def tiny_image_setup():
    processor = tiny_processor("qwen3_5_moe")
    return processor, tiny_vision_policy(processor)


def _tiny_gemma4_processor() -> Gemma4Processor:
    tokenizer = word_level_tokenizer("user assistant Describe the image . A square of noise".split())
    tokenizer.add_special_tokens({"additional_special_tokens": list(_GEMMA4_MARKERS.values())})
    for name, token in _GEMMA4_MARKERS.items():
        setattr(tokenizer, name, token)
    tokenizer.image_token_id = tokenizer.convert_tokens_to_ids(_GEMMA4_MARKERS["image_token"])
    template = (
        "{% for m in messages %}{{ m['role'] }} {% for p in m['content'] %}{% if p['type'] == 'image' %}"
        f"{_GEMMA4_MARKERS['image_token']}"
        "{% else %}{{ p['text'] }} {% endif %}{% endfor %}<eos> {% endfor %}"
    )
    return Gemma4Processor(
        feature_extractor=Gemma4AudioFeatureExtractor(),
        image_processor=Gemma4ImageProcessor(max_soft_tokens=_GEMMA4_MAX_SOFT_TOKENS),
        tokenizer=tokenizer,
        video_processor=Gemma4VideoProcessor(),
        chat_template=template,
    )


def _tiny_gemma4_policy(processor: Gemma4Processor) -> torch.nn.Module:
    """The tiny Gemma 4 composite at ``processor``'s vocabulary, its image tokens attending each other as the released
    checkpoints' do (``use_bidirectional_attention: vision``), seeded."""
    torch.manual_seed(0)
    model = tiny_family_model(
        TINY_MOE_VLM_FAMILIES["gemma4"],
        processor.tokenizer,
        overrides={"max_position_embeddings": 512, "use_bidirectional_attention": "vision"},
    )
    model.config.image_token_id = processor.image_token_id
    model.config.video_token_id = processor.video_token_id
    return model


def image_family_cases() -> dict[str, ImageFamilyCase]:
    """One case per image-row family, keyed by its ``model_type``."""
    qwen_processor, qwen = tiny_image_setup()
    gemma_processor = _tiny_gemma4_processor()
    gemma = _tiny_gemma4_policy(gemma_processor)
    return {
        "qwen3_vl": ImageFamilyCase(
            qwen_processor,
            qwen,
            4,
            qwen.model.visual,
            lambda pixels: pixels.size(0) // 16,
            lambda: qwen.model.visual.patch_embed.proj.weight.grad,
        ),
        "gemma4": ImageFamilyCase(
            gemma_processor,
            gemma,
            64,
            gemma.model.vision_tower,
            lambda pixels: pixels.size(0),
            lambda: gemma.model.vision_tower.patch_embedder.input_proj.weight.grad,
        ),
    }
