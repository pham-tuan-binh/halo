"""How a re-executed cell result is compared with the recorded one, and how a reply splits."""

from __future__ import annotations

from abc_space.replay import compare_results, split_reply


def test_identical_results_are_same() -> None:
    assert compare_results("ok 0.31s", "ok 0.31s") == {"verdict": "same"}


def test_last_digit_difference_is_rounding() -> None:
    out = compare_results("pos [0.1573, -0.2879]", "pos [0.1574, -0.2879]")
    assert out["verdict"] == "rounding" and abs(out["max_number_gap"] - 1e-4) < 1e-9


def test_large_number_difference_differs() -> None:
    assert compare_results("moved 120 steps", "moved 130 steps")["verdict"] == "differs"


def test_different_text_differs() -> None:
    assert compare_results("status: ok", "status: error")["verdict"] == "differs"


def test_split_reply_takes_plan_and_first_cell() -> None:
    plan, cell = split_reply("Go above it.\n\n```python\nrobot.move(left=p)\n```\nthen look")
    assert plan == "Go above it." and cell == "robot.move(left=p)"
