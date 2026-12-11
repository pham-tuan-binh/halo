"""Teacher demonstrations use the training split only and never meet the held-out suite."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "dataset" / "scripts"


def _teacher_module():
    spec = importlib.util.spec_from_file_location(
        "make_teacher_dataset", _SCRIPTS / "make_teacher_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _draw(**overrides):
    m = _teacher_module()
    args = argparse.Namespace(
        generator_seed=0,
        episodes=600,
        seed_range=m.TRAIN_SEEDS,
        rungs="reach_above=0.35,reach=0.35,touch=0.15,grasp_lift=0.15",
        perturbations="none=0.2,mild=0.4,strong=0.4",
        interface="minimal_v2",
        unaided_share=0.5,
        noised_share=0.25,
        noise_scale=1.0,
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return m._draw(args)


def _suite(tmp_path: Path, split: str) -> list[dict]:
    out = tmp_path / split
    subprocess.run(
        [
            sys.executable,
            str(_SCRIPTS / "make_dataset.py"),
            "--out",
            str(out),
            "--splits",
            split,
            "--heldout-rows",
            "400",
            "--eval-rows",
            "200",
            "--rung-mix",
            "reach_above=0.3,reach=0.3,touch=0.2,grasp_lift=0.1,full=0.1",
        ],
        check=True,
        capture_output=True,
    )
    return [json.loads(line) for line in (out / f"{split}.jsonl").read_text().splitlines()]


def test_demonstrations_share_no_task_seed_pair_with_the_heldout_or_eval_suites(tmp_path):
    demos = _draw()
    pairs = {(d["task"], d["seed"]) for d in demos}
    for split in ("heldout", "eval"):
        suite = {(r["task"], r["seed"]) for r in _suite(tmp_path, split)}
        assert suite and not pairs & suite, split
    assert max(d["seed"] for d in demos) < 10_000
    assert not {d["perturbation"] for d in demos} & {"heldout"}
    assert not any(
        d["task"].startswith(("sort_lego", "dish_rack", "spell_bair", "spell_xdof", "spell_agi"))
        for d in demos
    )


def test_draw_is_deterministic_and_balanced_over_families():
    a, b = _draw(), _draw()
    assert a == b
    fams = {}
    for d in a:
        fams[d["family"]] = fams.get(d["family"], 0) + 1
    assert max(fams.values()) - min(fams.values()) <= 1


def test_draw_refuses_seeds_outside_the_train_split_and_the_heldout_band():
    with pytest.raises(ValueError):
        _draw(seed_range=(9_000, 12_000))
    with pytest.raises(ValueError):
        _draw(perturbations="mild=0.5,heldout=0.5")


def test_unaided_share_splits_the_two_profiles():
    demos = _draw(unaided_share=0.5)
    share = sum(d["interface"] == "minimal_v2_unaided" for d in demos) / len(demos)
    assert 0.4 < share < 0.6
    assert {d["interface"] for d in _draw(unaided_share=1.0)} == {"minimal_v2_unaided"}
    assert all(d["aided"] for d in _draw(unaided_share=0.0))


def test_noised_share_tags_every_episode():
    demos = _draw(noised_share=0.25)
    tags = {d["reading_source"] for d in demos}
    assert tags == {"true", "noised"}
    share = sum(d["reading_source"] == "noised" for d in demos) / len(demos)
    assert 0.15 < share < 0.35
    assert all(d["noise_scale"] == 0.0 for d in demos if d["reading_source"] == "true")


def test_states_refuse_reset_rows_outside_the_train_split(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        json.dumps(
            {
                "id": "reset-handover-12000-x",
                "task": "handover",
                "seed": 12000,
                "perturbation": "mild",
            }
        )
        + "\n"
    )
    args = argparse.Namespace(
        rows=[str(rows)],
        out=str(tmp_path / "o"),
        interface="minimal_v2",
        unaided_share=0.5,
        max_states=0,
        workers=1,
        seed=0,
    )
    with pytest.raises(SystemExit):
        _teacher_module().states(args)


def test_teacher_from_student_states_refuses_starts_outside_the_train_split(tmp_path):
    starts = tmp_path / "starts.jsonl"
    starts.write_text(
        json.dumps({"state_id": "x", "task": "handover.reach", "seed": 15000, "reset": {}}) + "\n"
    )
    args = argparse.Namespace(starts=str(starts), interface="minimal_v2", round=1, check_view="top")
    with pytest.raises(SystemExit):
        _teacher_module()._from_starts(args)


def test_ladder_demonstrations_with_full_tasks_avoid_the_heldout_and_eval_suites(tmp_path):
    from abc_rl.teacher.privileged import FULL_TASKS  # noqa: PLC0415

    demos = _draw(
        rungs="touch=0.2,grasp_lift=0.2,carry_to=0.3,full=0.3",
        perturbations="mild=0.5,strong=0.5",
        noised_share=0.0,
        unaided_share=0.8,
    )
    full = [d for d in demos if d["rung"] == "full"]
    assert full and {d["task"] for d in full} <= set(FULL_TASKS)
    assert {d["rung"] for d in demos} == {"touch", "grasp_lift", "carry_to", "full"}
    pairs = {(d["task"], d["seed"]) for d in demos}
    for split in ("heldout", "eval"):
        suite = {(r["task"], r["seed"]) for r in _suite(tmp_path, split)}
        assert suite and not pairs & suite, split
    assert max(d["seed"] for d in demos) < 10_000


def test_check_modes_tag_episodes_without_changing_the_draw():
    m = _teacher_module()
    base = dict(explicit_check_readings=True, noised_share=0.0)
    plain = _draw(**base)
    args = argparse.Namespace(generator_seed=0, carried_share=0.5, big_miss_share=0.3)
    moded = m._check_modes(_draw(**base), args)
    assert [(d["task"], d["seed"]) for d in plain] == [(d["task"], d["seed"]) for d in moded]
    modes = [d["tags"]["target_mode"] for d in moded]
    assert set(modes) == {"carried", "reread"} and 0.4 < modes.count("carried") / len(modes) < 0.6
    big = [d for d in moded if d["tags"].get("first_move") == "big_miss"]
    assert 0.2 < len(big) / len(moded) < 0.4
    assert all(0.3 <= d["first_gain"] <= 0.5 and d["id"].endswith("-bigmiss") for d in big)
    none = argparse.Namespace(generator_seed=0, carried_share=0.0, big_miss_share=0.0)
    assert m._check_modes(_draw(**base), none) == plain


def test_v6_outcome_needs_the_teachers_own_claim_to_match_the_settled_state():
    m = _teacher_module()
    base = {"verify_stop": True, "phases": ["probe1", "verify"]}
    ok = {
        **base,
        "done_message": "The left grasp point is at the mug: 1.2 cm",
        "summary": {"settled_success": True},
    }
    assert m.outcome(ok) == "success"
    assert m.outcome({**ok, "summary": {"settled_success": False}}) == "wrong_claim"
    give_up = {
        **base,
        "done_message": "Not completed: it reads 4.1 cm off",
        "summary": {"settled_success": False},
    }
    assert m.outcome(give_up) == "honest_failure"
    assert m.outcome({**give_up, "summary": {"settled_success": True}}) == "wrong_claim"
    assert (
        m.outcome({**base, "done_message": None, "summary": {"settled_success": True}}) == "no_stop"
    )
    kept = m.kept_episodes([ok, give_up, {**ok, "summary": {"settled_success": False}}], 0.5)
    assert [r["kind"] for r in kept] == ["success", "honest_failure"]


def test_draw_carries_the_check_view_and_wrist_moments_into_every_spec():
    demos = _draw(check_view="wrist", episodes=40)
    assert {d["check_view"] for d in demos} == {"wrist"}
    m = _teacher_module()
    specs = m._check_modes(_draw(episodes=10), argparse.Namespace(wrist_moments=True))
    assert all(s["wrist_moments"] and s["tags"]["wrist"] == "moments" for s in specs)
