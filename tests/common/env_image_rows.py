"""Image rows for environmental GRPO CPU tests: the tiny Qwen3-VL policy at the tiny Qwen-VL processor's vocabulary, and
a trainer host whose row, stack and scoring paths are the real ones."""

import types
from collections import defaultdict

import torch

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.turn_images import resolve_image_row_family
from halo.trainers.grpo.rollout.completions_logging import unbounded_completion_logs
from tests.common.image_episodes import ImageObservationEnvironment
from tests.common.tiny_models import TINY_QWEN3_VL_FAMILY, tiny_family_model
from tests.common.tiny_processors import tiny_processor
from tests.common.world_metrics import attach_world_metrics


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


def tiny_image_setup():
    processor = tiny_processor("qwen3_5_moe")
    return processor, tiny_vision_policy(processor)
