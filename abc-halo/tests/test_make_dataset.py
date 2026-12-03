"""Dataset generator: deterministic, disjoint seeds, balanced, excluded seeds left out."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_dataset.py"


def _make(out: Path, *args: str) -> dict[str, list[dict]]:
    subprocess.run(
        [sys.executable, str(_SCRIPT), "--out", str(out), *args], check=True, capture_output=True
    )
    return {
        p.stem: [json.loads(line) for line in p.read_text().splitlines()]
        for p in out.glob("*.jsonl")
    }


@pytest.fixture(scope="module")
def rows(tmp_path_factory) -> dict[str, list[dict]]:
    return _make(tmp_path_factory.mktemp("ds"), "--generator-seed", "0")


def test_same_generator_seed_writes_identical_files(tmp_path, rows):
    again = _make(tmp_path / "again", "--generator-seed", "0")
    assert again == rows
    fresh = _make(tmp_path / "fresh", "--generator-seed", "1")
    assert {r["id"] for r in fresh["eval"]} != {r["id"] for r in rows["eval"]}


def test_split_seed_ranges_are_disjoint(rows):
    seeds = {
        split: {(r["task"], r["seed"]) for r in split_rows} for split, split_rows in rows.items()
    }
    assert all(r["seed"] < 10_000 for r in rows["train"])
    assert all(10_000 <= r["seed"] < 20_000 for r in rows["eval"])
    assert all(20_000 <= r["seed"] < 30_000 for r in rows["heldout"])
    assert not seeds["train"] & seeds["eval"] and not seeds["eval"] & seeds["heldout"]


def test_held_out_families_appear_only_in_heldout(rows):
    for split in ("train", "eval"):
        assert not {r["family"] for r in rows[split]} & {"lego_sorting", "dish_rack"}
        assert not {r["task"] for r in rows[split]} & {"spell_bair", "spell_xdof", "spell_agi"}
    assert {"sort_lego", "dish_rack", "spell_agi"} <= {r["task"] for r in rows["heldout"]}
    assert {r["perturbation"] for r in rows["heldout"]} == {"heldout"}


def test_train_rows_are_balanced_per_family(rows):
    per_family: dict[str, int] = {}
    for r in rows["train"]:
        per_family[r["family"]] = per_family.get(r["family"], 0) + 1
    assert max(per_family.values()) - min(per_family.values()) <= 1
    assert {r["perturbation"] for r in rows["train"]} == {"none", "mild", "strong"}


def test_excluded_seeds_are_never_drawn(tmp_path):
    rows = _make(tmp_path, "--splits", "train", "--train-rows", "4000", "--balance", "task")
    handover = {r["seed"] for r in rows["train"] if r["task"] == "handover"}
    assert len(handover) == 400 and not handover & {1, 6, 9}


def test_rows_carry_the_environment_context_and_no_template_marker(rows):
    fields = {"task", "seed", "perturbation", "sdk_profile", "max_physics_steps"}
    for split_rows in rows.values():
        for r in split_rows:
            assert fields <= set(r) and "{abc_prompt}" not in r["prompt"]
