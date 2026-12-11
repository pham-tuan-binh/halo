"""Dataset generator with --rung-mix: rung rows, disjoint seeds, held-out rung family."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "dataset" / "scripts" / "make_dataset.py"
_MIX = "reach_above=0.4,reach=0.3,touch=0.2,full=0.1"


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
    return _make(tmp_path_factory.mktemp("rungs"), "--rung-mix", _MIX, "--train-rows", "400")


def test_rung_rows_follow_the_mix(rows):
    train = rows["train"]
    assert {r["rung"] for r in train} == {"reach_above", "reach", "touch", "full"}
    share = sum(r["rung"] == "reach_above" for r in train) / len(train)
    assert share == pytest.approx(0.4, abs=0.03)
    assert all(r["task"].endswith("." + r["rung"]) for r in train if r["rung"] != "full")


def test_rung_rows_keep_seed_ranges_disjoint(rows):
    assert all(r["seed"] < 10_000 for r in rows["train"])
    assert all(10_000 <= r["seed"] < 20_000 for r in rows["eval"])
    assert all(20_000 <= r["seed"] < 30_000 for r in rows["heldout"])


def test_lego_rungs_are_held_out(rows):
    for split in ("train", "eval"):
        assert "lego_sorting" not in {r["family"] for r in rows[split]}
    held = {r["task"] for r in rows["heldout"] if r["family"] == "lego_sorting"}
    assert {"sort_lego.reach_above", "sort_lego.reach"} <= held
    assert {r["perturbation"] for r in rows["heldout"]} == {"heldout"}


def test_rung_mix_is_deterministic(tmp_path, rows):
    assert _make(tmp_path / "again", "--rung-mix", _MIX, "--train-rows", "400") == rows


def test_unknown_rung_in_the_mix_is_refused(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        _make(tmp_path / "bad", "--rung-mix", "wave=1.0")
