"""The one-version data step (``dataset/``): the draw is a stable prefix, the split follows the seed, the
selection rules and the content scan say no where they must."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.draw import draw_specs  # noqa: E402
from dataset.select import (  # noqa: E402
    checks_per_approach,
    content_problems,
    misstated_rereads,
    outcome,
    privileged_numbers,
)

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


def _probe_doc(cell: str, plan: str, top: float = 0.0447) -> dict:
    episode = {
        "target": {"top_z_m": top},
        "params": {"work_h_m": 0.11, "above_m": 0.075, "servo_above_m": 0.035},
    }
    first = {"episode": episode, "readings": [{"kind": "object", "value": [295, 517]}]}
    return {
        "turns": [
            {"input_cell": cell, "policy_output": {"raw_text": plan, "teacher": first}},
            {
                "input_cell": "go((p[0], p[1], 0.08))",  # after the height reading: allowed
                "policy_output": {
                    "raw_text": "8 cm above its top",
                    "teacher": {"readings": [{"kind": "height", "value": [0.045]}]},
                },
            },
        ]
    }


def test_the_scan_flags_heights_and_distances_the_model_has_not_measured():
    # the bulk-36k first cell: probe height = true top + servo_above, and a metric offset in the plan
    leak = _probe_doc(
        "s = track[0]\ngo((s[0], s[1], 0.08), grip=1.0)",
        "In this view the left gripper is 2 cm to its left, 8 cm above its top.",
    )
    assert [p.split(" ")[0] for p in privileged_numbers(leak)] == ["height", "metric"]
    # the fixed first cell: a rise from the start pose, a situation in image terms
    fixed = _probe_doc(
        "s = track[0]\ngo((s[0], s[1], min(s[2] + 0.03, 0.3)), grip=1.0)",
        "In the first image the left grasp point appears left of and above the bottle.",
    )
    assert privileged_numbers(fixed) == []
    # the configured working height is no leak even when it equals top + a constant
    assert privileged_numbers(_probe_doc("go((s[0], s[1], 0.11))", "", top=0.035)) == []
    assert privileged_numbers(_probe_doc("go((s[0], s[1], 0.115))", "", top=0.04))


def test_a_re_read_called_the_same_must_state_the_same_numbers():
    def doc(now: str) -> dict:
        texts = [
            "The gripper now hides most of the apple, so I keep the reading from the earlier, "
            "separated view: x=359, y=566.",
            "Not lined up: the wrist camera shows the apple, but not between the fingers.",
            f"Read again from the top view, the apple is at {now}, the same as before, so the "
            "reading was right and the miss came from where the move landed.",
        ]
        return {"turns": [{"policy_output": {"raw_text": t}} for t in texts]}

    assert misstated_rereads(doc("(372, 563)")) == [
        "re-read (372, 563) called the same as (359, 566)"
    ]
    assert misstated_rereads(doc("image coordinates (359, 566)")) == []


def _turn(cell="", stdout="", wrist=(), readings=()):
    return {
        "input_cell": cell,
        "cell": {"status": "ok", "stdout": stdout},
        "policy_output": {"teacher": {"wrist": list(wrist), "readings": list(readings)}},
    }


def test_a_negative_call_then_a_fresh_reading_is_a_prefix_and_a_misjudged_reading_is_not():
    from dataset.prefixes import cut_point

    neg = {"moment": "pre_close", "state": "seen"}
    target = {"name": "target", "kind": "object", "value": [500, 400], "truth": [500, 400]}
    doc = {
        "turns": [
            _turn(readings=[target]),
            _turn("go()"),
            _turn("rise()", wrist=[neg]),
            _turn("check()", wrist=[neg], readings=[target]),
            _turn("done('Not completed: x')"),
        ]
    }
    assert cut_point(doc, {"reread_shifts": [0.002]}, 0.01) == ("negative_prefix", 4)
    assert (
        cut_point(doc, {"reread_shifts": [0.02]}, 0.01) is None
    )  # the object had moved before the re-read
    wrong = {**target, "value": [530, 400]}
    doc["turns"][0] = _turn(readings=[wrong])
    assert cut_point(doc, {}, 0.01) is None


def test_an_empty_close_then_reopen_and_look_is_a_prefix():
    from dataset.prefixes import cut_point

    close = _turn("robot.gripper(**{ARM: 0.0})", "finger gap (mm): 1.2")
    reopen = _turn("robot.gripper(**{ARM: 1.0})\nshow(robot.look(ARM + '_wrist'), 'wrist')")
    doc = {"turns": [_turn(), close, reopen, _turn("x")]}
    assert cut_point(doc, {}, 0.01) == ("empty_close_prefix", 3)


def test_prefixes_are_added_until_the_negative_share_is_reached_full_tasks_first():
    from dataset.prefixes import pick_prefixes

    found = [
        {
            "id": f"n{i}",
            "kind": "negative_prefix",
            "rung": "full" if i < 2 else "grasp_lift",
            "family": "abcde"[i % 5],
            "decisions": 1,
            "negatives": 1,
        }
        for i in range(30)
    ]
    found += [
        {
            "id": f"e{i}",
            "kind": "empty_close_prefix",
            "rung": "grasp_lift",
            "family": "a",
            "decisions": 1,
            "negatives": 0,
        }
        for i in range(10)
    ]
    picked = pick_prefixes(
        found, decisions=100, negatives=5, target=0.25, empty_per_negative=0.5, seed=0
    )
    d = 100 + sum(p["decisions"] for p in picked)
    n = 5 + sum(p["negatives"] for p in picked)
    assert n / d >= 0.25 and picked[0]["rung"] == "full" and picked[1]["rung"] == "full"
    assert any(p["kind"] == "empty_close_prefix" for p in picked)


def test_the_budget_keeps_tiers_in_priority_order():
    from dataset.budget import apply_budget

    def row(rung, kind="episode", tok=100):
        return {"rung": rung, "row_kind": kind, "tokens_exact": tok, "messages": "[]"}

    rows = (
        [row("full")] * 3
        + [row("grasp_lift")] * 3
        + [row("reach")] * 10
        + [row("x", "perception")] * 10
    )
    wq = [{"tokens_exact": 10, "negative": i % 2 == 0} for i in range(10)]
    kept, kept_wq, cut = apply_budget(
        rows, wq, budget=1000, wrist_share=0.15, negative_share=0.5, seed=0
    )
    assert (
        sum(r["rung"] == "full" for r in kept) == 3
        and sum(r["rung"] == "grasp_lift" for r in kept) == 3
    )
    assert sum(r["tokens_exact"] for r in kept) + sum(q["tokens_exact"] for q in kept_wq) <= 1000
    assert (
        cut["subsampled_tier"] == 4
        and abs(sum(q["negative"] for q in kept_wq) - len(kept_wq) / 2) <= 1
    )


def test_each_wording_fix_gives_what_the_fixed_teacher_writes():
    from abc_rl.teacher.plans import goal_name

    from dataset.revise import _region, revise_plan
    from dataset.scans import plan_problems

    # 1: "between" after an empty close says what the view and the gap show
    old = (
        "In the wrist image the jar is between the fingers. The fingers closed to 1.2 mm: nothing was "
        "between them, so my position for the object is off."
    )
    assert plan_problems(old) == ["between, then empty"]
    new, done = revise_plan(old, "grasp", empty_gap=True)
    assert new.startswith(
        "In the wrist image the jar lines up with the fingertips, but they closed on nothing. The fingers"
    )
    assert done == ["between, then empty"] and plan_problems(new) == []
    # a held object after the close is still "between the fingers"
    held = "In the wrist image the jar is between the fingers. Finger gap 55.7 mm, not closed."
    assert revise_plan(held, "grasp", empty_gap=False) == (held, [])
    # 2 and 4: the verify turn states its stop rule once and opens its second sentence afresh
    old = (
        "Fresh look: the can is at (287, 488), not at (343, 438). I trust this image over my earlier "
        "reading. Fresh look: the can at x=287, y=488, the left grasp point at x=338, y=416. Offset = "
        "target minus gripper, computed; under 2.0 cm I stop: call done() with the measured error, "
        "otherwise I step by it and look again. The cell decides from these two readings: under 2.0 cm "
        "I call done() stating the error, else I step by it."
    )
    assert set(plan_problems(old)) == {"stop rule twice", "'Fresh look:' twice"}
    new, _ = revise_plan(old, "verify", empty_gap=False)
    assert "earlier reading. Reading this view: the can at x=287" in new
    assert new.endswith("otherwise I step by it and look again.") and plan_problems(new) == []
    # 3: the carry goal is a noun phrase, whatever the region
    for region, short in [
        ("over the opening of the bin", "opening of the bin"),
        ("in the bin", "in the bin"),
        ("over the goal", "goal"),
        (
            "to the left of the mug (about one object width away from it, not off to the side)",
            "to the left of the mug (about one object width away from it, not off to the side)",
        ),
        (
            "over the middle of the table, between the two arms (within 5 cm of the line midway "
            "between the arm bases)",
            "middle of the table, between the two arms (within 5 cm of the line midway between "
            "the arm bases)",
        ),
    ]:
        assert _region(short).split(" (")[0] == region.split(" (")[0]
        old = f"In this image {short} is at (598, 563) and the left grasp point at (1, 2)."
        new, _ = revise_plan(old, "carry_check", empty_gap=False)
        assert (
            new
            == f"In this image {goal_name(region)} is at (598, 563) and the left grasp point at (1, 2)."
        )
        assert plan_problems(new) == [] and revise_plan(new, "carry_check", False)[1] == []


def test_an_episode_with_no_turns_passes_the_wording_scans_and_revision():
    from dataset.revise import revise_doc
    from dataset.scans import episode_problems

    assert episode_problems({"turns": []}) == []
    assert revise_doc({"turns": []})[1] == {}
