#!/usr/bin/env python
"""Environmental GRPO on image observations: per-turn rows rebuilt with the images each request carried, the
placeholder-count check, the refusals of every path that would train a row image-blind, the stacked round's images
through scoring and TRL's buffer shuffle, and the loss forward on a tiny Qwen3-VL and a tiny Gemma 4 that must see
them."""

import types

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3Config
from trl.trainer.grpo_trainer import GRPOTrainer
from trl.trainer.utils import (
    shuffle_sequence_dict,
    split_pixel_values_by_grid,
    split_tensor_dict,
    unsplit_pixel_values_by_grid,
)

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.data.vlm_render import decode_image
from halo.environments.episodes.episode_keys import EPISODE_INVALID_REASON_KEY
from halo.environments.episodes.image_parts import image_id
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental.step_batch import _row_on_device
from halo.trainers.grpo.environmental.trajectory_tokenize import single_trajectory_row
from halo.trainers.grpo.environmental.turn_images import (
    IMAGE_GRID_KEY,
    IMAGE_POSITIONS_KEY,
    NUM_IMAGES_KEY,
    PIXEL_VALUES_KEY,
    TOKEN_TYPES_KEY,
    TurnImages,
    reject_image_rows_under_tensor_parallel,
    resolve_image_row_family,
    select_image_rows,
    stack_turn_images,
)
from tests.common.env_grpo_batch import batch_host, build, episode
from tests.common.env_grpo_batch import row as text_row
from tests.common.env_image_rows import image_family_cases, image_rows_host
from tests.common.image_episodes import SAMPLED_IDS, image_episode, png_data_uri

CPU = torch.device("cpu")
_BLOCKERS = {
    "train_on_sampled_tokens": {"train_on_sampled_tokens": False},
    "packed_microbatch_tokens": {"packed_microbatch_tokens": 4096},
    "routing_replay": {"routing_replay": "recompute"},
    "score_centering_top_k": {"score_centering_top_k": 16},
    "loss_forward_importance_weights": {"loss_forward_importance_weights": True},
    "isr_engine_reference": {"isr_engine_reference": True},
}


@pytest.fixture(scope="module")
def cases():
    return image_family_cases()


@pytest.fixture(params=["qwen3_vl", "gemma4"])
def case(request, cases):
    return cases[request.param]


@pytest.fixture(scope="module")
def tiny(cases):
    return cases["qwen3_vl"].processor, cases["qwen3_vl"].model


def _rows(host, results: list[RolloutResult]):
    rows = host._tokenize_step_rows(results)
    return [_row_on_device(row, CPU) for per_traj in rows for row in per_traj]


def test_image_rows_are_off_by_default_and_refused_beside_every_blind_path(subtests):
    assert AsyncRolloutConfig().train_on_image_observations is False
    AsyncRolloutConfig(train_on_image_observations=True)
    assert _BLOCKERS
    for knob, fields in _BLOCKERS.items():
        with subtests.test(knob), pytest.raises(ValueError, match=knob):
            AsyncRolloutConfig(train_on_image_observations=True, **fields)


def test_only_a_supported_vision_family_with_its_image_processor_builds_rows(tiny, cases):
    processor, model = tiny
    family = resolve_image_row_family(model, processor.image_processor)
    assert (family.image_token_id, family.grid_key, family.patches_per_placeholder) == (
        processor.image_token_id,
        IMAGE_GRID_KEY,
        4,
    )
    gemma = cases["gemma4"]
    family = resolve_image_row_family(gemma.model, gemma.processor.image_processor)
    assert (family.image_token_id, family.grid_key, family.patches_per_placeholder) == (
        gemma.processor.image_token_id,
        IMAGE_POSITIONS_KEY,
        9,
    )

    dense_qwen35 = torch.nn.Module()
    dense_qwen35.config = Qwen3_5Config()
    assert resolve_image_row_family(dense_qwen35, processor.image_processor).model_type == "qwen3_5"

    text_model = torch.nn.Module()
    text_model.config = Qwen3Config()
    with pytest.raises(ValueError, match="no image-row builder"):
        resolve_image_row_family(text_model, processor.image_processor)
    with pytest.raises(ValueError, match="no image_processor"):
        resolve_image_row_family(model, None)


def test_each_turn_row_carries_exactly_the_images_its_request_showed(case):
    """Uncapped, turn 2's prompt shows both frames; capped to one, only the second: the row follows the engine."""
    processor, model = case.processor, case.model
    for cap, expected in ((None, [[1], [1, 2]]), (1, [[1], [2]])):
        env_kwargs = {} if cap is None else {"max_prompt_images": cap}
        result = image_episode(processor, env_kwargs)
        host = image_rows_host(model, processor)
        rows = _rows(host, [result])
        host._batch_errors.reject()

        assert [row.completion_ids.tolist() for row in rows] == [SAMPLED_IDS, SAMPLED_IDS]
        for row, seeds in zip(rows, expected, strict=True):
            assert row.images.grid.size(0) == len(seeds)
            placeholders = int((row.prompt_ids == processor.image_token_id).sum())
            assert placeholders == case.placeholders_per_image * len(seeds)
            reference = processor.image_processor(
                images=[_decoded(result, seed) for seed in seeds], return_tensors="pt"
            )
            torch.testing.assert_close(row.images.pixel_values, reference["pixel_values"])
            torch.testing.assert_close(row.images.grid, reference[host._image_rows.grid_key])


def _decoded(result: RolloutResult, seed: int):
    return decode_image(result.trajectory.images[image_id(png_data_uri(seed))]).convert("RGB")


def test_a_placeholder_count_the_processor_does_not_make_fails_the_step(case):
    """An engine that resized differently would run the tower against the wrong tokens: the step raises."""
    processor, model, expected = case.processor, case.model, case.placeholders_per_image
    result = image_episode(processor)
    turn = next(m for m in result.trajectory.messages if m.role == "assistant")
    first = turn.prompt_token_ids.index(processor.image_token_id)
    turn.prompt_token_ids = turn.prompt_token_ids[:first] + turn.prompt_token_ids[first + 1 :]
    host = image_rows_host(model, processor)

    _rows(host, [result])

    with pytest.raises(
        ValueError,
        match=rf"holds {expected - 1} image placeholder tokens, and the trainer's image processor makes "
        rf"{expected} ",
    ):
        host._batch_errors.reject()


def test_an_image_episode_without_image_rows_fails_the_step(tiny):
    processor, model = tiny
    result = image_episode(processor)
    host = image_rows_host(model, processor, train_on_image_observations=False)

    _rows(host, [result])

    with pytest.raises(ValueError, match="train_on_image_observations is false"):
        host._batch_errors.reject()


def test_a_turn_without_sampled_ids_drops_the_episode_instead_of_re_rendering_it(tiny):
    """The fallback would re-render the trajectory as text, its placeholders unexpanded and no pixels behind them."""
    processor, model = tiny
    result = image_episode(processor)
    next(m for m in result.trajectory.messages if m.role == "assistant").token_ids = None
    host = image_rows_host(model, processor)
    host._tokenize_trajectory = lambda _: pytest.fail("an image episode reached the whole-trajectory re-render")

    rows = _rows(host, [result])

    host._batch_errors.reject()
    assert len(rows) == 1 and not rows[0].loss_mask.any() and rows[0].images is None
    assert "shows images" in result.trajectory.info[EPISODE_INVALID_REASON_KEY]


def test_an_unreadable_image_fails_the_step_on_every_rank(tiny):
    """A decode error is recorded on the fence like a count mismatch, never raised on the one rank that hit it."""
    processor, model = tiny
    result = image_episode(processor)
    result.trajectory.images[image_id(png_data_uri(1))] = b"not a png"
    host = image_rows_host(model, processor)

    _rows(host, [result])

    with pytest.raises(ValueError, match="UnidentifiedImageError"):
        host._batch_errors.reject()


def test_tensor_parallel_image_rows_are_refused():
    """Each TP sibling shuffles its own rows, and the leader's in-place re-broadcast cannot resize patch tensors."""
    reject_image_rows_under_tensor_parallel(types.SimpleNamespace(is_tp_mode=False, is_expert_tp_mode=False))
    for mode in ("is_tp_mode", "is_expert_tp_mode"):
        flags = {"is_tp_mode": False, "is_expert_tp_mode": False, mode: True}
        with pytest.raises(ValueError, match="tensor or expert-tensor parallelism"):
            reject_image_rows_under_tensor_parallel(types.SimpleNamespace(**flags))


def test_a_turn_without_engine_prompt_ids_fails_the_step(tiny):
    processor, model = tiny
    result = image_episode(processor)
    next(m for m in result.trajectory.messages if m.role == "assistant").prompt_token_ids = None
    host = image_rows_host(model, processor)

    _rows(host, [result])

    with pytest.raises(ValueError, match="without the engine's prompt token ids"):
        host._batch_errors.reject()


def test_the_whole_trajectory_render_refuses_an_image_episode(tiny):
    processor, model = tiny
    result = image_episode(processor)
    host = image_rows_host(model, processor)

    (row,) = single_trajectory_row(host._tokenize_trajectory(result))

    assert not row.loss_mask.any()
    with pytest.raises(ValueError, match="whole-trajectory re-render"):
        host._batch_errors.reject()


def test_stacked_images_follow_their_rows_through_selection():
    """Rows showing 0, 1 and 2 images of two sizes: a permutation of rows takes each row's own patches and grids."""
    small, wide = torch.tensor([[1, 2, 2]]), torch.tensor([[1, 2, 4]])
    rows = [
        None,
        TurnImages(torch.full((4, 3), 1.0), small),
        TurnImages(torch.cat([torch.full((8, 3), 2.0), torch.full((4, 3), 3.0)]), torch.cat([wide, small])),
    ]
    ids = torch.tensor([[0, 9, 0], [9, 9, 0], [9, 0, 0]])
    images = stack_turn_images(rows, ids, types.SimpleNamespace(image_token_id=9, grid_key=IMAGE_GRID_KEY))

    assert images[NUM_IMAGES_KEY] == [0, 1, 2]
    assert images[TOKEN_TYPES_KEY].tolist() == [[0, 1, 0], [1, 1, 0], [1, 0, 0]]
    picked = select_image_rows(images, [2, 0, 1])
    assert picked[NUM_IMAGES_KEY] == [2, 0, 1]
    assert picked[IMAGE_GRID_KEY].tolist() == [[1, 2, 4], [1, 2, 2], [1, 2, 2]]
    assert picked[PIXEL_VALUES_KEY][:, 0].tolist() == [2.0] * 8 + [3.0] * 4 + [1.0] * 4
    assert picked[TOKEN_TYPES_KEY].tolist() == [[1, 0, 0], [0, 1, 0], [1, 1, 0]]
    assert select_image_rows(images, [0]) is None, "a selection showing no image must send no patch tensor"


def test_stacked_patch_positions_follow_their_rows_through_selection():
    """Gemma 4's layout, one padded patch block and one position block per image: a permutation of rows takes each
    row's own blocks."""

    def frames(*values: float) -> TurnImages:
        return TurnImages(
            torch.stack([torch.full((6, 3), value) for value in values]),
            torch.stack([torch.full((6, 2), int(value)) for value in values]),
        )

    family = types.SimpleNamespace(image_token_id=9, grid_key=IMAGE_POSITIONS_KEY)
    images = stack_turn_images([frames(1.0), None, frames(2.0, 3.0)], torch.tensor([[9], [0], [9]]), family)

    assert set(images) == {PIXEL_VALUES_KEY, IMAGE_POSITIONS_KEY, NUM_IMAGES_KEY, TOKEN_TYPES_KEY}
    picked = select_image_rows(images, [2, 1, 0])
    assert picked[NUM_IMAGES_KEY] == [2, 0, 1]
    assert picked[PIXEL_VALUES_KEY][:, 0, 0].tolist() == [2.0, 3.0, 1.0]
    assert picked[IMAGE_POSITIONS_KEY][:, 0, 0].tolist() == [2, 3, 1]
    assert IMAGE_GRID_KEY not in picked


def test_a_round_keeps_its_patches_on_the_host_until_a_chunk_selects_them():
    """Each turn row repeats its trajectory's image history, so a round on the device keeps its patches on the host and
    a scoring chunk moves only its own rows' patches, to the device of the round's token ids."""
    device = torch.device("meta")
    image_row = text_row([4, 5])._replace(images=TurnImages(torch.ones(4, 3), torch.tensor([[1, 2, 2]])))
    rows = [_row_on_device(r, device) for r in (image_row, text_row([6, 7]))]

    assert rows[0].completion_ids.device == device
    assert rows[0].images.pixel_values.device == CPU and rows[0].images.grid.device == CPU
    ids = torch.tensor([[9, 4, 5], [0, 6, 7]], device=device)
    family = types.SimpleNamespace(image_token_id=9, grid_key=IMAGE_GRID_KEY)
    images = stack_turn_images([row.images for row in rows], ids, family)
    assert images[PIXEL_VALUES_KEY].device == CPU, "the stacked round must not hold its patches on the device"
    picked = select_image_rows(images, [1, 0])
    assert picked[PIXEL_VALUES_KEY].device == device and picked[IMAGE_GRID_KEY].device == device
    assert picked[NUM_IMAGES_KEY] == [0, 1]
    assert picked[TOKEN_TYPES_KEY].device == device


def test_the_step_batch_hands_the_loss_forward_its_images():
    """The batch TRL's loss reads carries the stacked image keys beside the rows, a text row counting no image."""
    image_row = text_row([4, 5])._replace(images=TurnImages(torch.ones(4, 3), torch.tensor([[1, 2, 2]])))
    host = batch_host([image_row, text_row([6, 7])], torch.zeros(2, 2), training=True)
    host._image_rows = types.SimpleNamespace(image_token_id=4, grid_key=IMAGE_GRID_KEY)
    referenced = []
    host._compute_ref_logps = lambda ids, mask, keep, order, plan=None, images=None: referenced.append(images)

    batch = build(host, [episode(1.0), episode(0.0)])

    assert batch[NUM_IMAGES_KEY] == [1, 0]
    torch.testing.assert_close(batch[PIXEL_VALUES_KEY], torch.ones(4, 3))
    assert batch[IMAGE_GRID_KEY].tolist() == [[1, 2, 2]]
    assert batch[TOKEN_TYPES_KEY].tolist() == [[0, 1, 0], [0, 0, 0]]
    assert referenced[0][NUM_IMAGES_KEY] == [1, 0], "the reference pass must score the rows with their images"


def _trl_micro_batches(batch: dict, chunks: int) -> list[dict]:
    """TRL 1.14's buffer refill in ``_prepare_inputs``: split the patches by row, shuffle, split, merge back."""
    torch.manual_seed(3)
    shuffled = shuffle_sequence_dict(split_pixel_values_by_grid(batch))
    return [unsplit_pixel_values_by_grid(part) for part in split_tensor_dict(shuffled, chunks)]


def _trl_loss_forward(host, model, micro: dict):
    """The scoring call TRL 1.14's ``_compute_loss`` makes on a micro-batch."""
    ids = torch.cat([micro["prompt_ids"], micro["completion_ids"]], dim=1)
    mask = torch.cat([micro["prompt_mask"], micro["completion_mask"]], dim=1)
    modality = [
        name
        for name in GRPOTrainer._full_logits_logps.__code__.co_varnames[
            : GRPOTrainer._full_logits_logps.__code__.co_argcount
        ]
        if name not in ("self", "model", "input_ids", "attention_mask", "logits_to_keep", "batch_size")
        and name not in ("compute_entropy", "compute_aux_loss")
    ]
    kwargs = {name: micro.get(name) for name in modality}
    return host._get_per_token_logps_and_entropies(
        model, ids, mask, micro["completion_ids"].size(1), compute_entropy=True, compute_aux_loss=False, **kwargs
    )


def _round(processor, model, seeds: tuple[tuple[int, int], ...]):
    host = image_rows_host(model, processor)
    results = [image_episode(processor, {"seeds": s}) for s in seeds]
    rows = _rows(host, results)
    # A dummy row, as rank padding adds: no image, fully masked.
    (inert,) = single_trajectory_row(host._masked_trajectory_tensors())
    rows.append(_row_on_device(inert, CPU))
    host._batch_errors.reject()
    return host, host._stack_rows(rows, CPU)


def test_the_round_trains_on_its_images_end_to_end(case):
    """Two episodes of two image turns plus a dummy row: the no-grad pass scores them in a dealt order, TRL's buffer
    shuffles and splits them, and each micro-batch's loss forward reproduces its rows' scores, with every image reaching
    the tower and the tower taking a gradient."""
    processor, model = case.processor, case.model
    host, step = _round(processor, model, ((1, 2), (3, 4)))
    assert step.images[NUM_IMAGES_KEY] == [1, 2, 1, 2, 0]

    seen: list[int] = []
    hook = case.tower.register_forward_pre_hook(
        lambda _m, args, kwargs: seen.append(case.tower_images(args[0] if args else kwargs["pixel_values"])),
        with_kwargs=True,
    )
    order = torch.tensor([3, 0, 4, 2, 1])
    model.eval()
    with torch.no_grad():
        scored = host._scored_rows(
            model,
            step.prompt_completion_ids[order],
            step.attention_mask[order],
            step.logits_to_keep,
            order,
            images=step.images,
        )
    assert sum(seen) == 6, "the no-grad pass must encode every image of the round once"

    batch = {
        "row": torch.arange(5),
        "prompt_ids": step.prompt_ids,
        "prompt_mask": step.prompt_mask,
        "completion_ids": step.completion_ids,
        "completion_mask": step.completion_mask,
        **step.images,
    }
    model.train()
    seen.clear()
    for micro in _trl_micro_batches(batch, chunks=1)[:1] + _trl_micro_batches(batch, chunks=5):
        model.zero_grad()
        logps, _, _ = _trl_loss_forward(host, model, micro)
        torch.testing.assert_close(logps.detach(), scored[micro["row"]], atol=1e-5, rtol=1e-4)
        loss = -(logps * micro["completion_mask"]).sum()
        loss.backward()
        tower = case.tower_weight()
        shows_images = sum(micro[NUM_IMAGES_KEY]) > 0
        assert (tower is not None and bool(tower.abs().sum() > 0)) == shows_images
    hook.remove()
    assert 0 not in seen, "a micro-batch with no image must forward no empty patch tensor"


def test_the_scores_read_the_pixels_not_only_the_placeholders(case):
    """Same text, same token ids, other frames: a row's log-probs move with its images, and drop to the image-blind
    values when the image keys are withheld. A family whose image tokens attend each other reads that from the token
    types: zeroed, the row scores causally."""
    processor, model = case.processor, case.model
    model.eval()
    scores = []
    for seeds in ((1, 2), (5, 6)):
        host, step = _round(processor, model, (seeds,))
        with torch.no_grad():
            scores.append(
                host._scored_rows(
                    model,
                    step.prompt_completion_ids,
                    step.attention_mask,
                    step.logits_to_keep,
                    None,
                    images=step.images,
                )
            )
    with torch.no_grad():
        blind = host._scored_rows(model, step.prompt_completion_ids, step.attention_mask, step.logits_to_keep, None)
    real = step.completion_mask.bool()
    assert (scores[0] - scores[1])[real].abs().max() > 1e-4
    assert (scores[1] - blind)[real].abs().max() > 1e-4
    if getattr(model.config.get_text_config(), "use_bidirectional_attention", None) == "vision":
        causal = {**step.images, TOKEN_TYPES_KEY: torch.zeros_like(step.images[TOKEN_TYPES_KEY])}
        with torch.no_grad():
            causal_scores = host._scored_rows(
                model, step.prompt_completion_ids, step.attention_mask, step.logits_to_keep, None, images=causal
            )
        assert (scores[1] - causal_scores)[real].abs().max() > 1e-4


def test_the_image_scorers_refuse_inputs_they_cannot_carry(tiny):
    """A packed or replayed pass forwards no pixels, and the chunking scorer slices only the image keys it knows."""
    processor, model = tiny
    host = image_rows_host(model, processor)
    ids = torch.zeros(1, 4, dtype=torch.long)
    images = {NUM_IMAGES_KEY: [1]}
    for packed_or_replayed in ({"plan": object()}, {"replay": object()}):
        with pytest.raises(RuntimeError, match="packed or replayed scoring pass"):
            host._scored_rows(model, ids, torch.ones_like(ids), 2, None, images=images, **packed_or_replayed)
    with pytest.raises(RuntimeError, match=r"does not slice: \['image_sizes'\]"):
        host._full_logits_logps(model, ids, torch.ones_like(ids), 2, num_images=[0], image_sizes=torch.ones(1, 2))


def test_a_text_batch_scored_by_a_text_only_trainer_still_refuses_images(tiny):
    """The bug trap stays: a trainer whose batches are text-only raises on a batch carrying modality inputs."""
    processor, model = tiny
    host = image_rows_host(model, processor, train_on_image_observations=False)
    ids = torch.zeros(1, 4, dtype=torch.long)
    with pytest.raises(RuntimeError, match="_SCORED_BATCHES_CARRY_IMAGES"):
        host._get_per_token_logps_and_entropies(
            model, ids, torch.ones_like(ids), 2, pixel_values=torch.zeros(4, 1536), num_images=[1]
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
