"""Handover event logic on synthetic and recorded contact series."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from abc_rl.diagnostics import (
    ContactTimeline,
    EpisodeDiagnostics,
    ObjectSample,
    StepSample,
    analyze_object,
    handover_verdict,
)

_DATA = Path(__file__).parent / "data"
_DT_S = 1 / 30
_OBJ = "task_object_joint"
_PINCH = frozenset({"lf", "rf"})
_TOUCH = frozenset({"palm"})
_NONE: frozenset[str] = frozenset()


def _series(rows: list[tuple[frozenset, frozenset, bool, float, int]]) -> ContactTimeline:
    """rows: (left_parts, right_parts, support, height_m, repeat)."""
    tl = ContactTimeline()
    i = 0
    for left, right, support, height_m, repeat in rows:
        for _ in range(repeat):
            o = ObjectSample(
                (0.3, 0.0, height_m), height_m, {"left": left, "right": right}, support
            )
            tl.add(StepSample(t=i * _DT_S, step=i * 17, objects={_OBJ: o}, turn=1))
            i += 1
    return tl


def _fall(height_m: float, n: int) -> list:
    """Rows of an untouched object in free fall from ``height_m``."""
    return [(_NONE, _NONE, False, height_m - 4.905 * (k * _DT_S) ** 2, 1) for k in range(n)]


def _verdict(tl: ContactTimeline, native_success: bool) -> str:
    return handover_verdict(tl, _OBJ, native_success=native_success, start_side="left")["verdict"]


def _completed_rows() -> list:
    return [
        (_NONE, _NONE, True, 0.02, 10),  # resting
        (_PINCH, _NONE, True, 0.02, 5),  # left grasps on the table
        (_PINCH, _NONE, False, 0.15, 20),  # lifted
        (_PINCH, _PINCH, False, 0.15, 10),  # both hold in the air
        (_NONE, _PINCH, False, 0.15, 20),  # left released, right retains
        (_NONE, _PINCH, True, 0.02, 5),  # right sets it down
        (_NONE, _NONE, True, 0.02, 10),  # released on the table
    ]


def test_completed_handover_with_native_success_is_completed():
    tl = _series(_completed_rows())
    hv = handover_verdict(tl, _OBJ, native_success=True, start_side="left")
    assert hv["verdict"] == "completed"
    assert hv["giver"] == "left" and hv["receiver"] == "right"
    types = [e["type"] for e in hv["events"]]
    assert "receiver_retained" in types and "giver_released" in types
    a = analyze_object(tl, _OBJ)
    assert a["lifted"] and a["placed"] and a["both_hold_s"] > 0.3


def test_completed_transfer_without_native_success_is_not_placed():
    assert _verdict(_series(_completed_rows()), native_success=False) == "transferred_not_placed"


def test_receiver_touch_then_giver_keeps_holding_is_touched_only():
    rows = [
        (_NONE, _NONE, True, 0.02, 5),
        (_PINCH, _NONE, False, 0.15, 20),
        (_PINCH, _TOUCH, False, 0.15, 10),  # receiver only brushes it
        (_PINCH, _NONE, False, 0.15, 10),
        (_PINCH, _NONE, True, 0.02, 5),
    ]
    assert _verdict(_series(rows), native_success=False) == "receiver_touched_only"


def test_receiver_holds_briefly_then_object_falls_is_dropped():
    rows = [
        (_NONE, _NONE, True, 0.02, 5),
        (_PINCH, _NONE, False, 0.15, 20),
        (_PINCH, _PINCH, False, 0.15, 5),
        (_NONE, _PINCH, False, 0.15, 3),  # receiver holds 0.1 s < retain_s
        *_fall(0.15, 5),
        (_NONE, _NONE, True, 0.02, 10),
    ]
    tl = _series(rows)
    assert _verdict(tl, native_success=False) == "dropped_during_transfer"
    assert analyze_object(tl, _OBJ)["n_drops"] == 1


def test_native_success_without_grasp_is_pushed_or_thrown():
    rows = [
        (_NONE, _NONE, True, 0.02, 5),
        (_TOUCH, _NONE, True, 0.02, 20),
        (_NONE, _NONE, True, 0.02, 5),
    ]
    assert _verdict(_series(rows), native_success=True) == "pushed_or_thrown"


def test_native_success_after_throw_is_pushed_or_thrown():
    rows = [
        (_NONE, _NONE, True, 0.02, 5),
        (_PINCH, _NONE, False, 0.2, 20),
        *_fall(0.2, 6),  # thrown
        (_NONE, _NONE, True, 0.02, 5),
    ]
    assert _verdict(_series(rows), native_success=True) == "pushed_or_thrown"


def test_no_contact_is_never_grasped():
    assert (
        _verdict(_series([(_NONE, _NONE, True, 0.02, 30)]), native_success=False) == "never_grasped"
    )


def test_grasp_without_other_arm_is_grasped_no_transfer():
    rows = [(_NONE, _NONE, True, 0.02, 5), (_PINCH, _NONE, False, 0.15, 30)]
    assert _verdict(_series(rows), native_success=False) == "grasped_no_transfer"


def test_hold_hysteresis_survives_single_finger_frames():
    rows = [
        (_PINCH, _NONE, False, 0.15, 5),
        (frozenset({"lf"}), _NONE, False, 0.15, 5),  # one finger loses contact briefly
        (_PINCH, _NONE, False, 0.15, 5),
    ]
    a = analyze_object(_series(rows), _OBJ)
    assert set(a["_held_code"]) == {1}


def test_object_far_above_table_is_flagged_lost():
    rows = [(_NONE, _NONE, False, 5.0, 10)]
    out = EpisodeDiagnostics(("handover",)).summarize()
    assert out["available"] is False
    d = EpisodeDiagnostics(("handover",))
    for s in _iter_samples(_series(rows)):
        d.add(s)
    assert d.summarize({"success": False})["object_lost_at_reset"] is True


def _iter_samples(tl: ContactTimeline):
    for i in range(len(tl)):
        touch = {
            "left": frozenset({"lf", "rf"}) if tl.pinch_l[_OBJ][i] else _NONE,
            "right": frozenset({"lf", "rf"}) if tl.pinch_r[_OBJ][i] else _NONE,
        }
        o = ObjectSample(tl.pos[_OBJ][i], tl.height[_OBJ][i], touch, tl.support[_OBJ][i])
        yield StepSample(tl.t[i], tl.step[i], {_OBJ: o}, tl.turn[i])


def test_summary_series_has_held_by_strip():
    d = EpisodeDiagnostics(("handover", "grasp"))
    for s in _iter_samples(_series(_completed_rows())):
        d.add(s)
    out = d.summarize({"success": True, "start_side": "left"}, series=True)
    assert out["handover_verdict"] == "completed"
    codes = [seg[2] for seg in out["objects"][_OBJ]["held_by"]]
    assert codes == ["none", "left", "both", "right", "none"]


def test_summary_merges_object_and_handover_events_in_time_order():
    d = EpisodeDiagnostics(("handover", "grasp"))
    for s in _iter_samples(_series(_completed_rows())):
        d.add(s)
    out = d.summarize({"success": True, "start_side": "left"})
    per_source = len(out["objects"][_OBJ]["events"]) + len(out["handover"]["events"])
    assert len(out["events"]) == per_source > 0
    assert [e["t"] for e in out["events"]] == sorted(e["t"] for e in out["events"])
    assert {e["object"] for e in out["events"]} == {_OBJ}


def _relay_rows() -> list:
    return [
        (_NONE, _NONE, True, 0.02, 5),
        (_PINCH, _NONE, False, 0.15, 20),  # left lifts
        (_PINCH, _NONE, True, 0.02, 5),  # left puts it down mid-table
        (_NONE, _NONE, True, 0.02, 5),  # nobody holds it
        (_NONE, _PINCH, True, 0.02, 5),  # right grasps on the table
        (_NONE, _PINCH, False, 0.15, 20),  # right lifts
        (_NONE, _PINCH, True, 0.02, 5),
        (_NONE, _NONE, True, 0.02, 5),
    ]


def test_transfer_through_the_table_is_relay_not_push():
    tl = _series(_relay_rows())
    hv = handover_verdict(tl, _OBJ, native_success=True, start_side="left")
    assert hv["verdict"] == "transferred_via_table"
    assert "receiver_relay_lift" in [e["type"] for e in hv["events"]]
    assert _verdict(tl, native_success=False) == "transferred_via_table"


def test_in_air_exchange_with_giver_brushing_is_not_relay():
    rows = [
        (_NONE, _NONE, True, 0.02, 5),
        (_PINCH, _NONE, False, 0.15, 20),
        (_PINCH, _PINCH, False, 0.15, 10),
        (_TOUCH, _PINCH, False, 0.15, 3),  # giver opens but its palm still brushes
        (_NONE, _PINCH, False, 0.15, 20),
    ]
    assert _verdict(_series(rows), native_success=False) != "transferred_via_table"


def test_contact_flicker_while_hanging_on_a_finger_is_not_a_drop():
    # Seed 7 ladle: hooked on the receiver's finger and raised 3 cm/s; contacts flicker.
    rows = [(_NONE, _NONE, True, 0.02, 5), (_PINCH, _NONE, False, 0.15, 10)]
    rows += [
        ((_NONE if k % 4 else frozenset({"lf"})), _NONE, False, 0.15 + 0.03 * k * _DT_S, 1)
        for k in range(20)
    ]
    assert analyze_object(_series(rows), _OBJ)["n_drops"] == 0


def test_contact_flicker_while_lowering_is_not_a_drop():
    # Seed 5 rolling pin: fingers lose contact for 0.1 s while the arm lowers it at 2 cm/s.
    rows = [(_NONE, _NONE, True, 0.02, 5), (_PINCH, _NONE, False, 0.15, 10)]
    rows += [(_NONE, _NONE, False, 0.05 - 0.02 * k * _DT_S, 1) for k in range(4)]
    rows += [(_PINCH, _NONE, False, 0.047, 5), (_NONE, _NONE, True, 0.02, 5)]
    assert analyze_object(_series(rows), _OBJ)["n_drops"] == 0


def test_receiver_closing_its_pinch_just_after_release_is_a_transfer():
    # Seed 11 whisk: the receiver holds it between palm and one finger, the giver lets
    # go, and the second finger lands 0.1 s later; the object never falls.
    palm_lf = frozenset({"palm", "lf"})
    rows = [
        (_NONE, _NONE, True, 0.02, 5),
        (_PINCH, _NONE, False, 0.10, 20),
        (_PINCH, palm_lf, False, 0.10, 30),
        (_NONE, palm_lf, False, 0.098, 3),
        (_NONE, _PINCH, False, 0.096, 40),
        (_NONE, _PINCH, True, 0.02, 5),
    ]
    assert _verdict(_series(rows), native_success=False) == "transferred_not_placed"


def test_receiver_that_never_pinches_lets_the_object_drop():
    palm_lf = frozenset({"palm", "lf"})
    rows = [(_NONE, _NONE, True, 0.02, 5), (_PINCH, _NONE, False, 0.10, 20)]
    rows += [(_PINCH, palm_lf, False, 0.10, 20), (_NONE, palm_lf, False, 0.10, 3)]
    rows += [*_fall(0.10, 5), (_NONE, _NONE, True, 0.02, 5)]
    assert _verdict(_series(rows), native_success=False) == "dropped_during_transfer"


def test_exchange_with_one_end_on_the_table_is_a_transfer_not_a_relay():
    # Seed 5 rolling pin: both hold it while one end touches the table, the giver lets
    # go, and the receiver carries it clear of the table before placing it.
    rows = [
        (_NONE, _NONE, True, 0.02, 5),
        (_PINCH, _NONE, False, 0.10, 20),
        (_PINCH, _PINCH, True, 0.06, 30),
        (_NONE, _PINCH, True, 0.06, 20),
        (_NONE, _PINCH, False, 0.09, 15),
        (_NONE, _PINCH, True, 0.02, 5),
        (_NONE, _NONE, True, 0.02, 5),
    ]
    assert _verdict(_series(rows), native_success=False) == "transferred_not_placed"


def test_exchange_on_the_table_without_carrying_is_not_retained():
    rows = [
        (_NONE, _NONE, True, 0.02, 5),
        (_PINCH, _NONE, False, 0.10, 20),
        (_PINCH, _PINCH, True, 0.02, 20),
        (_NONE, _PINCH, True, 0.02, 20),  # receiver only ever holds it on the table
        (_NONE, _NONE, True, 0.02, 5),
    ]
    assert _verdict(_series(rows), native_success=False) == "receiver_touched_only"


def test_tumbling_fall_without_free_fall_acceleration_is_a_drop():
    # A tumbling object's centre descends at a steady 0.5 m/s, not at g (seed 30 whisk).
    rows = [(_NONE, _NONE, True, 0.02, 5), (_PINCH, _NONE, False, 0.10, 20)]
    rows += [(_NONE, _NONE, False, 0.10 - 0.017 * k, 1) for k in range(5)]
    rows += [(_NONE, _NONE, True, 0.02, 10)]
    assert analyze_object(_series(rows), _OBJ)["n_drops"] == 1


def test_placement_released_at_table_height_is_not_a_drop():
    rows = [(_NONE, _NONE, True, 0.02, 5), (_PINCH, _NONE, False, 0.10, 20)]
    rows += [(_PINCH, _NONE, False, 0.03, 5), (_TOUCH, _NONE, False, 0.028, 2)]
    rows += [(_NONE, _NONE, True, 0.02, 10)]
    assert analyze_object(_series(rows), _OBJ)["n_drops"] == 0


def test_rest_height_ignores_an_object_still_falling_at_the_first_sample():
    rows = [*_fall(0.66, 10), (_NONE, _NONE, True, 0.03, 10), (_PINCH, _NONE, False, 0.10, 10)]
    a = analyze_object(_series(rows), _OBJ)
    assert a["initial_height_m"] == 0.03 and a["lifted"]


# Recorded episodes: full contact series written by `abc-rl run` to timeline.json, with the
# verdict a reviewer assigned from the video frames.


def _recorded(name: str) -> tuple[ContactTimeline, dict]:
    with gzip.open(_DATA / f"{name}.json.gz", "rt") as f:
        doc = json.load(f)
    return ContactTimeline.from_dict(doc["timeline"]), doc["native"]


def _recorded_verdict(name: str) -> dict:
    tl, native = _recorded(name)
    return handover_verdict(
        tl, _OBJ, native_success=bool(native["success"]), start_side=native["start_side"]
    )


def test_recorded_whisk_slipping_out_at_the_exchange_is_dropped_during_transfer():
    # Drop controller, seed 30: the giver opens before the receiver arrives; the whisk
    # slides off a finger and lands 7.7 cm lower. Read as grasped_no_transfer before.
    assert _recorded_verdict("handover_drop_s30_slide_out")["verdict"] == "dropped_during_transfer"


def test_recorded_regrasp_and_drag_after_a_drop_is_transferred_via_table():
    # Seed 23: the dish brush falls at the exchange and the receiver drags it across in a
    # pinch, never more than 14 mm up. Native success; read as pushed_or_thrown before.
    hv = _recorded_verdict("handover_s23_relay")
    assert hv["verdict"] == "transferred_via_table"
    assert "receiver_relay_lift" in [e["type"] for e in hv["events"]]


def test_recorded_object_launched_at_spawn_still_counts_its_lift():
    # Seed 27: the dish brush is 0.66 m above the table and falling at the first sample.
    tl, native = _recorded("handover_s27_launched_at_reset")
    a = analyze_object(tl, _OBJ)
    assert a["initial_height_m"] < 0.05 and a["lifted"]
    assert (
        _recorded_verdict("handover_s27_launched_at_reset")["verdict"] == "transferred_not_placed"
    )


def test_timeline_round_trips_through_json():
    tl, _ = _recorded("handover_drop_s30_slide_out")
    again = ContactTimeline.from_dict(json.loads(json.dumps(tl.to_dict())))
    assert again.touch_l == tl.touch_l and again.support == tl.support and again.t == tl.t
