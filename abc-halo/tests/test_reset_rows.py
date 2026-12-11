"""Reset-state rows: train scenes only, and a row's ``reset`` reaches the episode and its slices."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

from abc_rl.resets.generate import TRAIN_SEEDS, ResetGenerator  # noqa: E402
from conftest import HALO_AVAILABLE  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
_HELDOUT_ROWS = _ROOT / "tests/fixtures/heldout56.jsonl"
_STUDY = _ROOT / "baseline-sample/resets"


def _make_dataset_module():
    spec = importlib.util.spec_from_file_location(
        "make_dataset", _ROOT / "dataset/scripts/make_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_dataset"] = module  # its dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


def test_reset_seeds_are_the_dataset_train_split():
    assert _make_dataset_module()._SEED_RANGES["train"] == TRAIN_SEEDS


@pytest.mark.parametrize(
    ("task", "seed", "preset", "match"),
    [
        ("sort_lego", 0, "mild", "catalogue task"),
        ("dish_rack", 0, "mild", "catalogue task"),
        ("spell_cat", 0, "mild", "catalogue task"),
        ("handover", 10_000, "mild", "train seed"),
        ("handover", 25_000, "mild", "train seed"),
        ("handover", 0, "heldout", "heldout band"),
    ],
)
def test_generator_refuses_held_out_scenes(task, seed, preset, match):
    with pytest.raises(ValueError, match=match):
        ResetGenerator(task, seed, preset)


def _study_rows() -> list[dict]:
    rows = []
    for path in sorted(_STUDY.glob("**/rows*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows


def test_study_rows_share_no_scene_with_the_held_out_suite():
    rows = _study_rows()
    if not rows:
        pytest.skip("no reset-state study rows committed yet")
    held = {
        (r["task"], int(r["seed"])) for r in map(json.loads, _HELDOUT_ROWS.read_text().splitlines())
    }
    scenes = {(r["task"], int(r["seed"])) for r in rows}
    assert not scenes & held
    assert all(TRAIN_SEEDS[0] <= s < TRAIN_SEEDS[1] for _, s in scenes)
    assert all(r["perturbation"] != "heldout" for r in rows)
    assert all(r["reset"]["task"] == r["task"] and r["reset"]["seed"] == r["seed"] for r in rows)


@pytest.mark.skipif(not HALO_AVAILABLE, reason="Halo is not importable in this venv")
def test_rows_without_reset_carry_no_reset_slices(isolated_registry):
    from test_abc_halo_environment import _env, _reset, _row

    env = _env()
    eid, step = _reset(env, _row())
    slices = step.trajectory.info["slices"]
    assert "reset_type" not in slices and "reset_bin" not in slices
    env.cleanup([eid])


@pytest.mark.slow
@pytest.mark.skipif(not HALO_AVAILABLE, reason="Halo is not importable in this venv")
def test_reset_row_starts_from_its_state_and_is_sliced(isolated_registry):
    from test_abc_halo_environment import _env, _reply, _reset, _row, _step

    with ResetGenerator("handover", 2, "mild") as g:
        state = g.generate("near_goal", 2)
    env = _env(backend="abc", image_size=[480, 640])
    eid, step = _reset(env, _row(seed=2, perturbation="mild", reset=state.to_dict()))
    info = step.trajectory.info
    assert info["slices"]["reset_type"] == "near_goal"
    assert info["slices"]["reset_bin"] == f"near_goal:{state.difficulty}"
    assert info["abc"]["reset"]["index"] == 2
    assert info["abc"]["reset_reward"] == pytest.approx(state.native_reward)
    assert state.situation in str(step.observation[-1]["content"])
    step = _step(env, eid, _reply("done()"))
    assert step.done and step.trajectory.total_reward == pytest.approx(0.0, abs=0.02)
    env.cleanup([eid])
