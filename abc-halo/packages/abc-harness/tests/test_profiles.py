"""SDK profiles: ``minimal`` hides calibration and geometry helpers; ``full`` is unchanged."""

from __future__ import annotations

from pathlib import Path

import pytest
from abc_harness import FakeBackend
from abc_harness.contract import SessionLimits
from abc_harness.description import describe_sdk
from abc_harness.profiles import PROFILES, get_profile
from abc_harness.session import HarnessSession

_GOLDEN_FULL = Path(__file__).parent / "data" / "sdk_description_full.txt"
_HIDDEN_NAMES = ("annotate", "Frame")
_HIDDEN_WORDS = (
    "pixel_to_world",
    "deproject",
    "project(",
    "intrinsics",
    "cam_to_workspace",
    "depth=True",
    "robot.info()",
    "workspace_bounds",
    "Nominal reachable workspace",
)


def _session(profile: str, mode: str = "inprocess") -> HarnessSession:
    return HarnessSession(FakeBackend(), sandbox=mode, sdk_profile=profile)


def test_full_description_is_unchanged():
    text = describe_sdk(FakeBackend().info(), SessionLimits())
    assert text == _GOLDEN_FULL.read_text()
    with _session("full") as s:
        assert s.sdk_description == text


def test_minimal_description_hides_calibration_and_says_cameras_are_uncalibrated():
    with _session("minimal") as s:
        text = s.sdk_description
    for word in _HIDDEN_WORDS + ("annotate(",):
        assert word not in text, word
    assert "The cameras are uncalibrated" in text
    assert "may differ between episodes" in text


def test_unknown_profile_lists_the_valid_ones():
    with pytest.raises(ValueError, match="full.*minimal"):
        get_profile("tiny")


@pytest.mark.parametrize("mode", ["inprocess", "subprocess"])
def test_minimal_namespace_hides_the_removed_names(mode):
    present = "\n".join(f"{name}" for name in PROFILES["minimal"].names)
    with _session("minimal", mode) as s:
        assert s.run_cell(present).status == "ok"
        for name in _HIDDEN_NAMES:
            r = s.run_cell(name)
            assert r.status == "error" and "NameError" in r.error, name


def test_full_namespace_is_unchanged():
    from abc_harness.sdk import SDK_NAMES

    assert set(SDK_NAMES) == set(PROFILES["full"].names) >= set(_HIDDEN_NAMES)


@pytest.mark.parametrize("mode", ["inprocess", "subprocess"])
@pytest.mark.parametrize(
    "expression",
    [
        "robot.look('top').intrinsics",
        "robot.look('top').cam_to_workspace",
        "robot.look('top').depth",
        "robot.look('top').pixel_to_world(1, 1)",
        "robot.look('top').deproject(1, 1)",
        "robot.look('top').project((0.3, 0, 0))",
        "robot.info()",
    ],
)
def test_minimal_robot_hides_calibration_attributes(mode, expression):
    with _session("minimal", mode) as s:
        r = s.run_cell(expression)
    assert r.status == "error"
    assert "AttributeError" in r.error


def test_minimal_look_refuses_depth_in_the_parent():
    with _session("minimal") as s:
        r = s.run_cell("robot._call('look', camera='top', depth=True)")
    # private attributes are blocked first; the parent refuses depth even if reached
    assert r.status == "error"
    server = s._server
    with pytest.raises(Exception, match="depth images are not available"):
        server.handle("look", {"camera": "top", "depth": True})
    with pytest.raises(Exception, match="not available"):
        server.handle("info", {})


def test_minimal_look_payload_carries_no_calibration():
    with _session("minimal") as s:
        payload = s._server.handle("look", {"camera": "top"})
    assert set(payload) == {"camera", "rgb", "time_s"}


def test_minimal_profile_still_moves_and_shows():
    with _session("minimal") as s:
        r = s.run_cell(
            "s = robot.state()\n"
            "img = robot.look('top')\n"
            "robot.move(left=s.left.pose.offset(dz=0.05), left_gripper=1.0)\n"
            "show(img, 'top')\n"
            "print(img.width, img.height, img.rgb.shape)"
        )
    assert r.status == "ok", r.error
    assert len(r.motions) == 1 and len(r.images) == 1


def test_minimal_description_example_runs():
    with _session("minimal") as s:
        example = s.sdk_description.split("```python\n", 1)[1].split("```", 1)[0]
        r = s.run_cell(example)
    assert r.status == "ok", r.error
    assert len(r.images) == 1


def test_full_profile_keeps_calibration():
    with _session("full") as s:
        r = s.run_cell(
            "f = robot.look('top')\nprint(len(f.intrinsics), f.pixel_to_world(1, 1).shape)"
        )
    assert r.status == "ok", r.error
    assert r.stdout.strip() == "4 (3,)"
