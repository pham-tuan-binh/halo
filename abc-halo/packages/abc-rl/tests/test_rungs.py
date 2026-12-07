"""Rung objectives on synthetic snapshots, target designators and the rung catalogue."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from abc_rl.rung_scene import RungInstruction
from abc_rl.rungs import (
    THRESHOLDS,
    ObjectBox,
    Region,
    RungPlan,
    RungScorer,
    RungState,
    designators,
    falloff,
    half_designators,
    is_reachable_target,
    segment_distance,
)
from abc_rl.tasks import RUNG_LADDERS, RUNG_TASKS, TASKS, get_task, rung_tasks, tasks_in

HOME = {"left": (0.20, 0.31, 0.34), "right": (0.16, -0.29, 0.36)}
CAN = ObjectBox((0.29, 0.09, 0.0), (0.33, 0.13, 0.10))  # 4 cm wide, 10 cm tall, centre (0.31, 0.11)
CUP = ObjectBox((0.28, -0.22, 0.0), (0.34, -0.16, 0.08))


def _state(tools=None, objects=None, touch=None, support=None, region=None) -> RungState:
    return RungState(
        tools=tools or HOME,
        objects=objects or {"can": CAN, "cup": CUP},
        touch=touch or {},
        support=support if support is not None else {"can": True, "cup": True},
        region=region,
    )


def _moved(box: ObjectBox, dx=0.0, dy=0.0, dz=0.0) -> ObjectBox:
    d = np.array([dx, dy, dz])
    return ObjectBox(tuple(np.add(box.lo, d)), tuple(np.add(box.hi, d)))


def _scorer(rung: str, targets=None, reset=None) -> RungScorer:
    targets = targets or {"any": "can"}
    scorer = RungScorer(RungPlan(rung, targets, dict.fromkeys(targets, "x")), reset or _state())
    scorer.score(reset or _state())  # the env scores the reset state first
    return scorer


def test_segment_distance_is_zero_on_the_segment_and_euclidean_off_it():
    assert segment_distance((0.3, 0.1, 0.15), (0.3, 0.1), 0.1, 0.2) == 0.0
    assert segment_distance((0.3, 0.1, 0.25), (0.3, 0.1), 0.1, 0.2) == pytest.approx(0.05)
    assert segment_distance((0.33, 0.14, 0.15), (0.3, 0.1), 0.1, 0.2) == pytest.approx(0.05)


def test_falloff_is_one_inside_tolerance_and_zero_at_radius():
    assert falloff(0.02, 0.03, 0.15) == 1.0
    assert falloff(0.09, 0.03, 0.15) == pytest.approx(0.5)
    assert falloff(0.20, 0.03, 0.15) == 0.0


@pytest.mark.parametrize("rung", ["reach_above", "reach", "touch", "grasp_lift", "carry_to"])
def test_reset_state_scores_zero(rung):
    region = Region((0.3, 0.0), 0.0, (0.1, 0.05))
    reset = _state(region=region)
    score = _scorer(rung, reset=reset).score(reset)
    assert score.objective == 0.0 and not score.success


def test_reach_both_reset_scores_zero():
    score = _scorer("reach_both", {"left": "can", "right": "cup"}).score(_state())
    assert score.objective == 0.0 and not score.success


def test_reach_above_succeeds_when_hovering_over_the_target():
    tools = {**HOME, "left": (0.31, 0.11, 0.10 + 0.075)}
    score = _scorer("reach_above").score(_state(tools=tools))
    assert score.success and score.objective == 1.0


def test_reach_above_fails_at_the_object_itself():
    tools = {**HOME, "left": (0.31, 0.11, 0.06)}
    assert not _scorer("reach_above").score(_state(tools=tools)).success


def test_reach_succeeds_between_mid_height_and_top():
    tools = {**HOME, "right": (0.315, 0.105, 0.07)}
    assert _scorer("reach").score(_state(tools=tools)).success


def test_reach_partial_credit_decreases_with_distance():
    near = _scorer("reach").score(_state(tools={**HOME, "left": (0.31, 0.17, 0.09)}))
    far = _scorer("reach").score(_state(tools={**HOME, "left": (0.31, 0.19, 0.09)}))
    assert 1.0 > near.objective > far.objective > 0.0 and not near.success


def test_reach_with_the_target_knocked_away_scores_zero():
    tools = {**HOME, "left": (0.31, 0.11, 0.07)}
    objects = {"can": _moved(CAN, dy=0.10), "cup": CUP}
    score = _scorer("reach").score(_state(tools=tools, objects=objects))
    assert score.objective == 0.0 and not score.success


def test_reach_with_a_neighbour_pushed_is_penalised():
    tools = {**HOME, "left": (0.31, 0.11, 0.07)}
    objects = {"can": CAN, "cup": _moved(CUP, dx=0.055)}
    score = _scorer("reach").score(_state(tools=tools, objects=objects))
    assert 0.0 < score.objective < 1.0 and not score.success


def test_reach_both_needs_each_arm_on_its_own_target():
    one = {"left": (0.31, 0.11, 0.175), "right": HOME["right"]}
    both = {"left": (0.31, 0.11, 0.175), "right": (0.31, -0.19, 0.155)}
    swapped = {"left": (0.31, -0.19, 0.155), "right": (0.31, 0.11, 0.175)}
    scorer = _scorer("reach_both", {"left": "can", "right": "cup"})
    assert scorer.score(_state(tools=one)).objective == pytest.approx(0.5)
    assert scorer.score(_state(tools=both)).success
    assert scorer.score(_state(tools=swapped)).objective == 0.0


def test_touch_needs_a_finger_contact():
    tools = {**HOME, "left": (0.31, 0.13, 0.07)}
    palm = {"can": {"left": frozenset({"palm"})}}
    finger = {"can": {"left": frozenset({"lf"})}}
    scorer = _scorer("touch")
    assert not scorer.score(_state(tools=tools, touch=palm)).success
    assert scorer.score(_state(tools=tools, touch=finger)).success


def test_touch_that_knocks_the_object_away_scores_zero():
    finger = {"can": {"left": frozenset({"lf"})}}
    objects = {"can": _moved(CAN, dx=0.09), "cup": CUP}
    score = _scorer("touch").score(_state(objects=objects, touch=finger))
    assert score.objective == 0.0 and not score.success


def test_grasp_lift_requires_hold_and_height():
    pinch = {"can": {"right": frozenset({"lf", "rf"})}}
    up = {"can": _moved(CAN, dz=0.06), "cup": CUP}
    lifted = _state(objects=up, touch=pinch, support={"can": False, "cup": True})
    on_table = _state(touch=pinch)
    dropped = _state(objects=up, support={"can": False, "cup": True})
    scorer = _scorer("grasp_lift")
    assert scorer.score(lifted).success and scorer.score(lifted).objective == 1.0
    assert scorer.score(on_table).objective == pytest.approx(0.5)
    assert not scorer.score(on_table).success
    assert scorer.score(dropped).objective == 0.0


def test_one_finger_contact_holds_only_when_nothing_else_supports_the_object():
    one_finger = {"can": {"left": frozenset({"lf"})}}
    up = {"can": _moved(CAN, dz=0.06), "cup": CUP}
    scorer = _scorer("grasp_lift")
    assert scorer.score(_state(objects=up, touch=one_finger, support={"can": False})).success
    assert scorer.score(_state(touch=one_finger)).objective == 0.0


def test_carry_to_needs_the_object_inside_the_region():
    region = Region((0.30, 0.0), 0.0, (0.10, 0.05))
    pinch = {"can": {"left": frozenset({"lf", "rf"})}}
    support = {"can": False, "cup": True}
    inside = {"can": _moved(CAN, dx=-0.01, dy=-0.11, dz=0.08), "cup": CUP}
    outside = {"can": _moved(CAN, dz=0.08), "cup": CUP}
    scorer = _scorer("carry_to", reset=_state(region=region))
    hit = scorer.score(_state(objects=inside, touch=pinch, support=support, region=region))
    miss = scorer.score(_state(objects=outside, touch=pinch, support=support, region=region))
    assert hit.success and hit.objective == 1.0
    assert not miss.success and 0.5 <= miss.objective < 1.0


def test_region_distance_respects_yaw():
    region = Region((0.0, 0.0), np.pi / 2, (0.10, 0.02))
    assert region.contains((0.0, 0.09))
    assert not region.contains((0.09, 0.0))
    assert region.distance((0.05, 0.0)) == pytest.approx(0.03)


def test_rung_plan_rejects_wrong_targets():
    with pytest.raises(ValueError, match="needs targets"):
        RungPlan("reach_both", {"any": "can"}, {"any": "x"})
    with pytest.raises(ValueError, match="Expected rung"):
        RungPlan("wave", {"any": "can"}, {"any": "x"})


def test_spatial_designators_need_a_clear_margin():
    centers = {"a": (0.30, 0.40), "b": (0.30, 0.38), "c": (0.20, -0.30)}
    out = dict((p, n) for n, p in designators(centers, "bottle")["spatial"])
    assert "the bottle farthest to the left" not in out  # a leads b by 2 cm only
    assert out["the bottle farthest to the right"] == "c"
    assert out["the bottle closest to the robot"] == "c"


def test_label_designators_skip_duplicate_labels():
    centers = {"a": (0.3, 0.1), "b": (0.3, -0.1), "c": (0.2, 0.3)}
    labels = {"a": "apple", "b": "apple", "c": "mug"}
    assert designators(centers, "object", labels=labels)["label"] == [("c", "the mug")]


def test_single_object_is_named_by_label_only():
    out = designators({"a": (0.3, 0.1)}, "object", labels={"a": "can"})
    assert out == {"spatial": [], "label": [("a", "the can")]}


def test_half_designators_stay_on_their_half():
    centers = {"a": (0.30, 0.20), "b": (0.20, 0.30), "c": (0.25, -0.20)}
    for name, _ in half_designators(centers, "object", "left"):
        assert name in {"a", "b"}
    assert {n for n, _ in half_designators(centers, "object", "right")} == {"c"}


def test_targets_must_be_reachable_and_away_from_home():
    homes = [HOME["left"], HOME["right"]]
    assert is_reachable_target((0.30, 0.0), homes)
    assert not is_reachable_target((0.52, 0.0), homes)  # beyond top-down reach
    assert not is_reachable_target((0.22, 0.29), homes)  # under the left home tool point


def test_every_core_scene_has_a_rung_ladder_and_the_lego_family_is_held_out():
    core = {t.name for t in tasks_in("core") if t.family != "spell"} | {"spell_cat"}
    assert core <= set(RUNG_LADDERS)
    assert {t.tier for t in rung_tasks("heldout")} == {"heldout"}
    assert {t.family for t in rung_tasks("heldout")} == {"lego_sorting"}
    assert not {t.family for t in rung_tasks("heldout")} & {t.family for t in rung_tasks("core")}


def test_rung_tasks_resolve_by_name_and_keep_their_scene():
    spec = get_task("bottle_throw.grasp_lift")
    assert spec.rung == "grasp_lift" and spec.base_task == "bottle_throw"
    assert spec.abc_task == TASKS["bottle_throw"].abc_task and spec.family == "bottles"
    assert get_task("spell.reach").abc_task == "spell_cat"
    assert spec.to_dict()["rung"] == "grasp_lift"
    assert spec.default_limits.max_turns <= 12


def test_rung_tasks_stay_out_of_the_base_catalogue():
    assert not set(RUNG_TASKS) & set(TASKS)
    assert all(t.rung is None for t in tasks_in("core", "stretch", "heldout"))


def test_rung_instruction_without_an_installed_scorer_raises():
    with pytest.raises(ValueError, match="no rung scorer installed"):
        get_task("handover.reach").render_instruction("inhand transfer the item to other side")


def test_thresholds_match_the_documented_values():
    assert THRESHOLDS.reach_tol_m == 0.03 and THRESHOLDS.lift_m == 0.05
    assert THRESHOLDS.reach_falloff_m == 0.10
    assert (THRESHOLDS.above_min_m, THRESHOLDS.above_max_m) == (0.05, 0.10)


def test_a_scene_still_moving_after_reset_has_no_rung():
    from abc_rl.rung_scene import RungUnavailable, plan_rung

    class _Moving:
        def scene_config(self):
            return {"objects_moving_at_reset": {"bottle_3_joint": 6.6}}

    with pytest.raises(RungUnavailable, match="still moving"):
        plan_rung(get_task("bottle_throw.reach"), _Moving(), seed=19)


def test_rung_instruction_survives_pickle():
    text = RungInstruction("Bring one gripper to the cup.", "reach")
    back = pickle.loads(pickle.dumps(text))
    assert isinstance(back, RungInstruction)
    assert (str(back), back.rung) == ("Bring one gripper to the cup.", "reach")
