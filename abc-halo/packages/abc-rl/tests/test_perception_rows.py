"""Perception questions: answers equal the recorded truth; negatives and baselines behave."""

from __future__ import annotations

import json
import random

from abc_rl.adapters.sft_perception import QUESTION_KINDS, _qa, blind_baseline


def _truth(tool_left=(200, 500), tool_right=(800, 520), target=(620, 440), held=(), angle=35.0):
    return {
        "time_s": 1.0,
        "tools": {"left": list(tool_left), "right": list(tool_right)},
        "target": {
            "designator": "the mug",
            "uv": list(target),
            "half": "right",
            "angle_deg": angle,
            "aspect": 2.0,
            "held_by": list(held),
        },
        "objects": [{"label": "the lemon", "uv": [300, 300]}],
        "labels": ["the lemon", "the mug"],
    }


def test_every_kind_answers_from_the_truth():
    rng = random.Random(0)
    first, last = _truth(tool_right=(760, 560)), _truth(held=("right",))
    for kind in QUESTION_KINDS:
        qa = _qa(kind, [first, last], rng, ["the whisk", "the mug"])
        assert qa is not None, kind
        q, a, label = qa
        assert q and a
        if kind == "target":
            assert label == [620, 440] and "(620, 440)" in a
        if kind == "offset":
            arm_tool = last["tools"]["left" if "left" in q else "right"]
            assert label == [620 - arm_tool[0], 440 - arm_tool[1]]
        if kind == "moved":
            assert label == [40, -40]
        if kind == "absent":
            assert label == "absent" and "the whisk" in q and "not visible" in a
        if kind == "angle":
            assert label == 35


def test_angle_is_not_asked_for_a_round_object_nor_motion_for_one_image():
    rng = random.Random(0)
    assert _qa("angle", [_truth(angle=None)], rng, []) is None
    assert _qa("moved", [_truth()], rng, []) is None


def test_blind_baseline_scores_the_mean_and_the_majority():
    rows = [
        {"question": "target", "label": json.dumps([100, 100])},
        {"question": "target", "label": json.dumps([300, 100])},
        {"question": "absent", "label": json.dumps("absent")},
        {"question": "half", "label": json.dumps("left")},
    ]
    b = blind_baseline(rows)
    assert (
        b["target"]["blind_answer"] == [200, 100] and b["target"]["blind_mean_error_units"] == 100.0
    )
    assert b["presence"]["classes"] == {"present": 2, "absent": 1}
    assert b["half"]["blind_accuracy"] == 1.0


def test_history_redaction_hides_every_stated_image_coordinate():
    from abc_rl.adapters.sft_abc_code import redact_coordinates

    text = "target at (412, 263), gripper x=390, y=301; offset (-10, 30)\npix[0] = (412, 263)"
    out = redact_coordinates(text)
    assert "412" not in out and "263" not in out and "390" not in out and "-10" not in out
    assert out.count("(…)") == 3 and "x=…" in out
    assert redact_coordinates("go((p[0] + 0.035, p[1], 0.14))") == "go((p[0] + 0.035, p[1], 0.14))"
