"""Demonstrations from ABC trajectories never share a scene with the eval or held-out suites."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from abc_rl.traj2code.source import HELDOUT_DATASET_TASKS, SOURCE_TASKS
from abc_rl.traj2code.stages import MIN_SOURCE_SEED

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    root = _SCRIPTS if (_SCRIPTS / f"{name}.py").exists() else _SCRIPTS.parent / "dataset/scripts"
    spec = importlib.util.spec_from_file_location(name, root / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_source_seeds_lie_above_every_catalogue_split():
    bands = _load("make_dataset")._SEED_RANGES
    assert MIN_SOURCE_SEED >= max(hi for _, hi in bands.values())


def test_pipeline_tasks_are_training_families_only():
    traj = _load("make_traj_dataset")
    assert set(traj.TASKS.values()) <= set(SOURCE_TASKS)
    assert not set(traj.TASKS.values()) & HELDOUT_DATASET_TASKS
    from abc_rl.tasks import get_task

    for ds in traj.TASKS.values():
        assert get_task(SOURCE_TASKS[ds].task).tier == "core"


def _rows_files() -> list[Path]:
    root = Path(__file__).resolve().parents[1] / "runs" / "traj2code"
    if not root.exists():
        return []
    return sorted(p for split in ("train", "val") for p in root.glob(f"*/rows/{split}.jsonl"))


@pytest.mark.parametrize("path", _rows_files() or [None])
def test_built_rows_share_no_scene_with_the_eval_suites(path):
    if path is None:
        pytest.skip("no traj2code rows on this host (abc-halo/runs/traj2code/*/rows)")
    heldout_tasks = ("sort_lego", "dish_rack", "spell_bair", "spell_xdof", "spell_agi")
    for line in path.open():
        row = json.loads(line)
        assert row["seed"] >= MIN_SOURCE_SEED, row["id"]
        assert not row["task"].startswith(heldout_tasks), row["id"]
        assert row["perturbation"] != "heldout", row["id"]
