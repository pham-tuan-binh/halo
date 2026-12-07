"""The one-version data step (``dataset/``): the draw is a stable prefix, the split follows the seed, the
selection rules and the content scan say no where they must."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.draw import draw_specs  # noqa: E402
from dataset.select import checks_per_approach, content_problems, outcome  # noqa: E402

CFG = {
    "generator_seed": 7,
    "seeds": {"train": [0, 9000], "validation_every": 20},
    "mix": {
        "scratch": {"reach": 0.3, "grasp_lift": 0.3, "full": 0.1},
        "goal": {"reach": 0.1},
        "offnominal": {"carry_to": 0.1},
        "approach": {"grasp_lift": 0.05},
        "midtask": {"full_bottle": 0.05},
    },
    "families": ["bottles", "clutter", "handover", "relative", "spell"],
    "goal_kinds": {"hold": 0.5, "near": 0.5},
    "offnominal_kinds": {"far": 0.3, "near": 0.35, "half_closed": 0.15, "hover": 0.2},
    "perturbations": {"mild": 0.5, "strong": 0.5},
    "landing_offset_m": {"reach": {0: 0.2, 0.01: 0.8}, "grasp": {0.02: 1.0}},
    "carried_share": 0.5,
    "stale_first_read": {
        "reach": {"share": 0.35, "units": [40, 90]},
        "grasp": {"share": 0.4, "units": [10, 45]},
    },
    "wrist": {"moments": True, "recovery": "rise_reread"},
}


def test_the_draw_is_a_prefix_and_never_repeats_a_task_seed_pair():
    small, large = draw_specs(CFG, 60), draw_specs(CFG, 300)
    assert small == large[:60]
    assert len({(s["task"], s["seed"]) for s in large}) == 300
    assert len({s["id"] for s in large}) == 300


def test_the_draw_covers_the_mix_and_keeps_to_the_train_band():
    specs = draw_specs(CFG, 400)
    assert {s["start_kind"] for s in specs} == {
        "scratch",
        "goal",
        "offnominal",
        "approach",
        "midtask",
    }
    assert all(0 <= s["seed"] < 9000 for s in specs)
    assert all((s["split"] == "validation") == (s["seed"] % 20 == 0) for s in specs)
    assert all(s["start_sub"] == "hover" for s in specs if s["start_kind"] == "approach")
    assert all(not s["stale_read_units"] for s in specs if s["start_kind"] == "goal")
    stale = [s for s in specs if s["rung"] == "grasp_lift" and s["stale_read_units"]]
    assert stale and all(
        10 <= s["stale_read_units"] <= 45 and s["target_mode"] == "carried" for s in stale
    )


def test_grasp_rungs_draw_their_own_landing_offset():
    specs = draw_specs(CFG, 200)
    assert {
        s["landing_offset_m"] for s in specs if s["rung"] in ("grasp_lift", "carry_to", "full")
    } == {0.02}
    assert {s["landing_offset_m"] for s in specs if s["rung"] == "reach"} <= {0.0, 0.01}


def test_switching_the_recovery_off_removes_injected_stale_readings_on_grasp_rungs():
    off = draw_specs({**CFG, "wrist": {"moments": True, "recovery": "off"}}, 300)
    assert not any(
        s["stale_read_units"] for s in off if s["rung"] in ("grasp_lift", "carry_to", "full")
    )
    assert any(s["stale_read_units"] for s in off if s["rung"] == "reach")


def test_checks_are_counted_per_approach():
    assert (
        checks_per_approach(
            ["probe1", "go", "check", "check", "wrist_grasp", "check", "check", "check"]
        )
        == 3
    )
    assert checks_per_approach(["go"] + ["check"] * 6 + ["grasp"]) == 6
    assert checks_per_approach(["grasp", "carry_check", "carry_check", "check"]) == 2


@pytest.mark.parametrize(
    ("summary", "message", "expected"),
    [
        ({"settled_success": True}, "Holding the cube: 1.0 cm.", "success"),
        ({"settled_success": False}, "Not completed: it slipped out.", "honest_give_up"),
        ({"settled_success": False}, "Holding the cube: 1.0 cm.", "wrong_claim"),
        ({"settled_success": True}, "Not completed: it slipped out.", "wrong_claim"),
        ({"settled_success": False}, None, "no_stop"),
        ({"infrastructure_failure": True}, None, "not_played"),
    ],
)
def test_outcome_compares_the_claim_with_the_settled_state(summary, message, expected):
    assert outcome({"summary": summary, "done_message": message, "phases": ["go"]}) == expected


def test_the_content_scan_refuses_asserts_one_sided_checks_and_unchecked_claims():
    assert content_problems(["assert err < 0.02\nprint(1)"]) == ["assert"]
    assert content_problems(["if x:\n    print('close enough')\n"]) == [
        "check without a correcting branch"
    ]
    assert content_problems(["done('Holding the cube.')"]) == ["claim without a live check"]
    good = "w = getattr(robot.state(), ARM).gripper_width_m\nif w > 0.005:\n    done('Holding it.')\nelse:\n    done('x')"
    assert content_problems([good]) == []
