"""Perception questions: answers equal the recorded truth; negatives and baselines behave."""

from __future__ import annotations

import json
import random

import pytest
from abc_rl.adapters.sft_perception import (
    QUESTION_KINDS,
    _qa,
    blind_baseline,
    is_target_hidden,
    label_pool,
    perception_rows,
)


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


def test_a_target_hidden_under_a_gripper_is_not_re_read():
    rng = random.Random(0)
    near = _truth()
    near["target"]["tool_dist_m"] = {"left": 0.30, "right": 0.03}
    far = _truth()
    far["target"]["tool_dist_m"] = {"left": 0.30, "right": 0.12}
    assert is_target_hidden(near["target"]) and not is_target_hidden(far["target"])
    for kind in ("target", "offset", "angle"):
        assert _qa(kind, [near], rng, []) is None, kind
        assert _qa(kind, [far], rng, []) is not None, kind
    assert _qa("grippers", [near], rng, []) is not None
    held = _truth(held=("right",))
    held["target"]["tool_dist_m"] = {"left": 0.30, "right": 0.01}
    assert not is_target_hidden(held["target"])  # a held object is asked about as held
    assert not is_target_hidden(_truth()["target"])  # truths recorded before the field


def test_unknown_question_kinds_are_refused(tmp_path):
    with pytest.raises(ValueError, match="Expected kinds"):
        perception_rows(
            tmp_path,
            environment_kwargs={},
            max_turns=7,
            image_prefix="x",
            per_turn=2,
            absent_pool=[],
            seed=0,
            kinds=["target", "offsets"],
        )


def test_a_reading_of_an_image_missing_from_the_row_is_counted():
    from abc_rl.adapters.sft_abc_code import unseen_image_readings  # noqa: PLC0415

    image = {"type": "image", "image": "a.png"}
    dropped = {"type": "text", "text": "(image omitted from older turns)"}
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [{"type": "text", "text": "t"}, dropped]},
        {"role": "assistant", "content": "The mug is at (412, 263).\n```python\nx = 1\n```"},
        {"role": "user", "content": [{"type": "text", "text": "t"}, image]},
        {"role": "assistant", "content": "Mug x=410, y=260; gripper (300, 280)."},
        {"role": "user", "content": [{"type": "text", "text": "t"}]},
        {"role": "assistant", "content": "Close enough.\n```python\nmove((0.1, 0.2))\n```"},
        {"role": "user", "content": [{"type": "text", "text": "no image"}]},
        {"role": "assistant", "content": "Target at x=1, y=2."},
    ]
    assert unseen_image_readings(msgs) == [2, 8]  # code-only numbers are not readings


def test_full_history_rows_rebuild_each_turn_with_its_own_images():
    from abc_rl.adapters.sft_abc_code import full_history_rows  # noqa: PLC0415

    system = {"role": "system", "content": "S turns"}

    def user(t, image):
        parts = [{"type": "text", "text": f"obs {t} Turns remaining: {7 - t}. "}]
        return {"role": "user", "content": parts + [image]}

    img = lambda t: {"type": "image", "image": f"i{t}.png"}  # noqa: E731
    gone = {"type": "text", "text": "(image omitted from older turns)"}
    replies = ["A at (1, 2)", "B at (3, 4)", "This is the last turn and the goal is not confirmed."]
    rows = []
    for t in (1, 2, 3):
        msgs = [system]
        for k in range(1, t + 1):
            msgs.append(user(k, img(k) if k == t else gone))
            msgs.append({"role": "assistant", "content": replies[k - 1] if k == t else "(…)"})
        rows.append(
            {
                "episode": "e",
                "turn": t,
                "id": f"e-t0{t}",
                "messages": __import__("json").dumps(msgs),
            }
        )
    out = full_history_rows(
        rows[::-1],
        system_fn=lambda s: s.replace(" turns", ""),
        user_text_fn=lambda s: s.split(" Turns")[0],
        contract="v3",
    )
    assert len(out) == 1
    msgs = __import__("json").loads(out[0]["messages"])
    assert msgs[0]["content"] == "S"
    assert [m["content"] for m in msgs if m["role"] == "assistant"] == replies[:2]  # stop dropped
    assert [m["content"][1]["image"] for m in msgs if m["role"] == "user"] == ["i1.png", "i2.png"]
    assert out[0]["unseen_image_readings"] == 0 and out[0]["n_images"] == 2


def test_absent_questions_name_objects_of_the_same_scene_only():
    def ep(task, labels):
        truth = {"labels": labels}
        turn = {"policy_output": {"teacher": {"image_truth": [truth]}}}
        return {"task": task, "turns": [turn]}

    pool = label_pool(
        [
            ep("bottle_placement.reach", ["the bottle closest to the bin"]),
            ep("put_relative.full", ["the red cube"]),
            ep("put_relative.reach", ["the blue bowl"]),
        ]
    )
    assert pool == {
        "bottle_placement": ["the bottle closest to the bin"],
        "put_relative": ["the blue bowl", "the red cube"],
    }
