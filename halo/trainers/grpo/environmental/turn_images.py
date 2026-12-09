"""The pixel inputs of environmental GRPO's per-turn rows under ``train_on_image_observations``: each vision family's
processor call and placeholder count, a turn's images rebuilt from its trajectory, the round's stacked image tensors
and their per-row selection, which every scoring forward takes beside its rows."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
from trl.trainer.utils import split_pixel_values_by_grid, unsplit_pixel_values_by_grid

from halo.data.vlm_render import decode_image
from halo.environments.episodes.messages import Message, Trajectory
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)

# The batch keys a stacked round's images ride under, as TRL's GRPO loss forward reads them.
PIXEL_VALUES_KEY = "pixel_values"
IMAGE_GRID_KEY = "image_grid_thw"
IMAGE_POSITIONS_KEY = "image_position_ids"
# Each family's per-image layout beside its pixels: Qwen's (t, h, w) patch grid, or Gemma 4's per-patch positions.
GRID_KEYS = (IMAGE_GRID_KEY, IMAGE_POSITIONS_KEY)
NUM_IMAGES_KEY = "num_images"
TOKEN_TYPES_KEY = "mm_token_type_ids"
# The per-token type a placeholder takes in ``mm_token_type_ids`` (text 0, image 1, video 2).
IMAGE_TOKEN_TYPE = 1
# The full-logits scorer's own knobs, passed through untouched.
_SCORER_KNOBS = frozenset({"compute_entropy", "compute_aux_loss"})


class TurnImages(NamedTuple):
    """One row's images, in its prompt's placeholder order: their patches and their family's grid (one of
    :data:`GRID_KEYS`)."""

    pixel_values: torch.Tensor
    grid: torch.Tensor


def _grid_patches(grid: torch.Tensor) -> torch.Tensor:
    return grid.prod(dim=-1)


def _positioned_patches(positions: torch.Tensor) -> torch.Tensor:
    # The processor pads each image's patches to a fixed budget at position (-1, -1).
    return (positions != -1).all(dim=-1).sum(dim=-1)


@dataclass(frozen=True)
class ImageRowFamily:
    """A vision family's rows: its image processor, the placeholder id its prompts expand per image, the batch key of its
    grid, each image's patch count read off that grid and the patches one placeholder pools."""

    model_type: str
    image_processor: Any
    image_token_id: int
    grid_key: str
    image_patches: Callable[[torch.Tensor], torch.Tensor]
    patches_per_placeholder: int

    def build_images(self, images: Sequence[Any]) -> TurnImages:
        encoded = self.image_processor(images=list(images), return_tensors="pt")
        return TurnImages(encoded[PIXEL_VALUES_KEY], encoded[self.grid_key])

    def placeholder_count(self, grid: torch.Tensor) -> int:
        return int((self.image_patches(grid) // self.patches_per_placeholder).sum())


def _qwen_vl_family(config, image_processor) -> ImageRowFamily:
    return ImageRowFamily(
        config.model_type,
        image_processor,
        config.image_token_id,
        IMAGE_GRID_KEY,
        _grid_patches,
        config.vision_config.spatial_merge_size**2,
    )


def _gemma4_family(config, image_processor) -> ImageRowFamily:
    return ImageRowFamily(
        config.model_type,
        image_processor,
        config.image_token_id,
        IMAGE_POSITIONS_KEY,
        _positioned_patches,
        config.vision_config.pooling_kernel_size**2,
    )


# The families whose image rows are built and checked: each reads its own config's placeholder and pooling.
_FAMILY_BUILDERS: dict[str, Callable[[Any, Any], ImageRowFamily]] = {
    "gemma4": _gemma4_family,
    "qwen3_vl": _qwen_vl_family,
    "qwen3_5": _qwen_vl_family,
}
IMAGE_ROW_MODEL_TYPES = tuple(sorted(_FAMILY_BUILDERS))


def resolve_image_row_family(model, image_processor) -> ImageRowFamily:
    """Raises for a family no builder covers, or a run without the checkpoint's image processor."""
    config = base_transformers_model(model).config
    builder = _FAMILY_BUILDERS.get(config.model_type)
    if builder is None:
        raise ValueError(
            f"train_on_image_observations: true, but model_type {config.model_type!r} has no image-row builder; "
            f"only {list(IMAGE_ROW_MODEL_TYPES)} rebuild a turn's pixel inputs and check its placeholder count. "
            "Train a supported family, or set train_on_image_observations: false."
        )
    if image_processor is None:
        raise ValueError(
            "train_on_image_observations: true, but the trainer got no image_processor: the checkpoint ships no "
            "processor, or the run loads its text tower only (text_only_model). Load the multimodal checkpoint."
        )
    return builder(config, image_processor)


def reject_image_rows_under_tensor_parallel(parallelism_config) -> None:
    """A TP or ETP group re-broadcasts each micro-batch's tensors in place from its leader after TRL's per-rank shuffle,
    and a micro-batch's patch tensors differ in size between siblings holding different rows."""
    if parallelism_config.is_tp_mode or parallelism_config.is_expert_tp_mode:
        raise ValueError(
            "train_on_image_observations: true is refused under tensor or expert-tensor parallelism: the group's "
            "micro-batch re-broadcast from its leader sends tensors in place, and pixel_values and image_grid_thw "
            "change size with the rows each sibling's shuffle drew. Train on FSDP2 data parallelism."
        )


def build_turn_images(
    family: ImageRowFamily,
    trajectory: Trajectory,
    message: Message,
    prompt_ids: Sequence[int],
    cache: dict[str, TurnImages],
) -> TurnImages | None:
    """The images ``message``'s request carried, rebuilt from ``trajectory``'s compacted bytes; ``None`` for a turn that
    showed none. Raises ``ValueError`` when ``prompt_ids`` hold another count of placeholders than the processor makes
    of those images: the row would run its tower against the wrong tokens. ``cache`` keeps one encode per image."""
    ids = message.prompt_image_ids or ()
    for image_id in ids:
        if image_id not in cache:
            if image_id not in trajectory.images:
                raise ValueError(
                    f"the turn's request carried image {image_id}, which its trajectory holds no bytes of: the record "
                    "was not compacted from the observation that showed it (compact_trajectory_images)"
                )
            cache[image_id] = family.build_images([decode_image(trajectory.images[image_id]).convert("RGB")])
    expected = sum(family.placeholder_count(cache[i].grid) for i in ids)
    found = sum(1 for token in prompt_ids if token == family.image_token_id)
    if found != expected:
        raise ValueError(
            f"a {family.model_type} turn's engine prompt holds {found} image placeholder tokens, and the trainer's "
            f"image processor makes {expected} of its {len(ids)} image(s): the engine and the trainer resize the "
            "images differently (processor version, min_pixels/max_pixels), or the engine returned its prompt ids "
            "unexpanded. Serve the checkpoint's own preprocessor config, and for a Qwen family send images already "
            "at a multiple of the patch grid."
        )
    if not ids:
        return None
    return TurnImages(torch.cat([cache[i].pixel_values for i in ids]), torch.cat([cache[i].grid for i in ids]))


def stack_turn_images(
    rows_images: Sequence[TurnImages | None], prompt_completion_ids: torch.Tensor, family: ImageRowFamily
) -> dict[str, Any]:
    """The batch keys of a round's images, row-aligned through ``num_images``: TRL's buffer shuffle and split, and
    :func:`select_image_rows`, move each row's patches and grids with it."""
    held = [images for images in rows_images if images is not None]
    return {
        PIXEL_VALUES_KEY: torch.cat([images.pixel_values for images in held]),
        family.grid_key: torch.cat([images.grid for images in held]),
        NUM_IMAGES_KEY: [0 if images is None else images.grid.size(0) for images in rows_images],
        TOKEN_TYPES_KEY: (prompt_completion_ids == family.image_token_id).to(torch.int32) * IMAGE_TOKEN_TYPE,
    }


def select_image_rows(images: dict[str, Any], rows: Sequence[int]) -> dict[str, Any] | None:
    """The image keys of ``rows``, in that order, on the device of the round's token types (a round keeps its patches on
    the host); ``None`` where they show no image, as a vision tower given no patch has nothing to encode."""
    num_images = [images[NUM_IMAGES_KEY][i] for i in rows]
    if not any(num_images):
        return None
    (grid_key,) = (key for key in GRID_KEYS if key in images)
    split = split_pixel_values_by_grid({key: images[key] for key in (PIXEL_VALUES_KEY, grid_key, NUM_IMAGES_KEY)})
    index = torch.tensor(list(rows), dtype=torch.long, device=images[TOKEN_TYPES_KEY].device)
    selected = unsplit_pixel_values_by_grid(
        {key: [split[key][i] for i in rows] for key in (PIXEL_VALUES_KEY, grid_key)}
    )
    selected = {key: value.to(index.device) for key, value in selected.items()}
    return {**selected, NUM_IMAGES_KEY: num_images, TOKEN_TYPES_KEY: images[TOKEN_TYPES_KEY][index]}


class TurnImageScoringMixin:
    """Mixed in ahead of ``GRPOTrainer``: its full-logits scorer slices a batch's images into chunks of rows, and a
    chunk showing no image forwards without the image keys, which an empty patch tensor would send through the
    tower."""

    def _full_logits_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, **kwargs):
        num_images = kwargs.get(NUM_IMAGES_KEY)
        if num_images is None:
            return super()._full_logits_logps(
                model, input_ids, attention_mask, logits_to_keep, batch_size=batch_size, **kwargs
            )
        images = {
            key: value
            for key in (PIXEL_VALUES_KEY, *GRID_KEYS, NUM_IMAGES_KEY, TOKEN_TYPES_KEY)
            if (value := kwargs.pop(key, None)) is not None
        }
        unread = sorted(key for key, value in kwargs.items() if value is not None and key not in _SCORER_KNOBS)
        if unread:
            raise RuntimeError(f"the image-row scorer got modality inputs it does not slice: {unread}")
        rows = input_ids.size(0)
        batch_size = batch_size or rows
        scored = []
        for start in range(0, rows, batch_size):
            chunk = range(start, min(start + batch_size, rows))
            chunk_images = select_image_rows(images, chunk) or {}
            scored.append(
                super()._full_logits_logps(
                    model,
                    input_ids[start : chunk.stop],
                    attention_mask[start : chunk.stop],
                    logits_to_keep,
                    batch_size=len(chunk),
                    **kwargs,
                    **chunk_images,
                )
            )
        logps = torch.cat([part[0] for part in scored])
        entropies = None if scored[0][1] is None else torch.cat([part[1] for part in scored])
        aux = None if scored[0][2] is None else torch.stack([part[2] for part in scored]).mean()
        return logps, entropies, aux
