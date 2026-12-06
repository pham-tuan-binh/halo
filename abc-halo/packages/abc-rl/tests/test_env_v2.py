"""The ``minimal_v2`` interface in the episode environment: motion warnings, frozen SDK text,
no evaluator or calibration data in observations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from abc_harness.contract import BackendInfo, MotionResult, SessionLimits
from abc_harness.description import describe_sdk
from abc_rl.backend.core import GRIPPER_MAX_WIDTH_M, OPERATOR_NOTES
from abc_rl.env import EVALUATOR_KEYS, AbcCodeEnv, EnvConfig, _motion_warnings
from abc_rl.env_fake import KinematicFakeBackend, fake_backend_factory

_GOLDEN = Path(__file__).parent / "golden" / "sdk_description_minimal_v2.txt"
_GOLDEN_UNAIDED = Path(__file__).parent / "golden" / "sdk_description_minimal_v2_unaided.txt"
_BLOCKED = (
    "Executed 1 waypoint(s) in 1.20 s. The left arm is 6.2 cm / 10 degrees away from its "
    "commanded pose (probably blocked by contact)."
)


def _config(**kw) -> EnvConfig:
    base = dict(
        backend="fake",
        sandbox="inprocess",
        image_size=(60, 80),
        video_size=(60, 80),
        sdk_profile="minimal_v2",
        record_video=False,
    )
    base.update(kw)
    return EnvConfig(**base)


def _abc_info() -> BackendInfo:
    """The parts of ``AbcBackend.info()`` the ``minimal_v2`` text reads."""
    return BackendInfo(
        name="abc-sim/mujoco",
        cameras=("top", "left_wrist", "right_wrist"),
        image_size=(480, 640),
        has_depth=False,
        physics_dt_s=0.002,
        control_dt_s=0.034,
        workspace_bounds={},
        max_tool_speed_m_s=0.25,
        gripper_max_width_m=GRIPPER_MAX_WIDTH_M,
        extra={"operator_notes": list(OPERATOR_NOTES)},
    )


def test_minimal_v2_description_is_frozen():
    text = describe_sdk(_abc_info(), SessionLimits(), "minimal_v2")
    assert text == _GOLDEN.read_text()


def test_minimal_v2_unaided_description_is_frozen():
    text = describe_sdk(_abc_info(), SessionLimits(), "minimal_v2_unaided")
    assert text == _GOLDEN_UNAIDED.read_text()


@pytest.mark.parametrize("profile", ["minimal_v2", "minimal_v2_unaided"])
def test_minimal_v2_description_states_no_camera_calibration(profile):
    text = describe_sdk(_abc_info(), SessionLimits(), profile).lower()
    for word in ("intrinsic", "focal", "fovy", "pixel_to_world", "cam_to_workspace", "deproject"):
        assert word not in text, word
    assert "uncalibrated" in text


def test_motion_warnings_keeps_only_the_warning_sentences():
    assert _motion_warnings(_BLOCKED) == [
        "WARNING: The left arm is 6.2 cm / 10 degrees away from its commanded pose "
        "(probably blocked by contact)."
    ]
    assert _motion_warnings("Executed 1 waypoint(s) in 0.50 s.") == []


class _Blocked(KinematicFakeBackend):
    def execute(self, waypoints):
        r = super().execute(waypoints)
        return MotionResult(**{**r.__dict__, "message": _BLOCKED})


def _blocked_factory(**kw):
    backend = fake_backend_factory(**kw)
    backend.__class__ = _Blocked
    return backend


def _feedback(profile: str) -> str:
    with AbcCodeEnv(_config(sdk_profile=profile, backend_factory=_blocked_factory)) as env:
        env.reset("handover", 0)
        obs, *_ = env.step("robot.move(left=(0.3, 0.2, 0.1))")
    return obs.feedback


def test_v2_feedback_repeats_a_successful_motions_warning():
    assert "WARNING: The left arm is 6.2 cm" in _feedback("minimal_v2")


def test_minimal_feedback_is_unchanged():
    assert "WARNING" not in _feedback("minimal")


def test_v2_episode_moves_by_position_and_leaks_no_evaluator_state():
    with AbcCodeEnv(_config(auto_views=("top",))) as env:
        obs, _ = env.reset("handover", 0)
        assert "robot.reachable(arm, position)" in obs.sdk_description
        obs, _, _, _, info = env.step(
            "print(robot.reachable('left', (0.3, 0.2, 0.1)))\nrobot.move(left=(0.3, 0.2, 0.1))"
        )
    assert info["cell"]["status"] == "ok", obs.feedback
    assert "True" in obs.feedback
    d = obs.to_dict()
    text = json.dumps(d)
    for word in (*EVALUATOR_KEYS, "task_reward", "intrinsics", "cam_to_workspace"):
        assert f'"{word}"' not in text, word
    assert all(set(im.meta) <= {"camera", "time_s", "height", "width"} for im in obs.images)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("profile", "painted"), [("minimal_v2", True), ("minimal_v2_unaided", False)]
)
def test_only_the_aided_profile_paints_the_fingers(profile, painted):
    from abc_harness.markers import marker_position

    with AbcCodeEnv(EnvConfig(sdk_profile=profile, record_video=False, auto_views=("top",))) as env:
        obs, _ = env.reset("handover.reach_above", 3154)
        top = obs.images[0].array
    found = [marker_position(top, arm) is not None for arm in ("left", "right")]
    assert found == [painted, painted]


def test_minimal_v3_unaided_description_is_frozen_and_adds_only_kinematics():
    golden = Path(__file__).parent / "golden" / "sdk_description_minimal_v3_unaided.txt"
    v3 = describe_sdk(_abc_info(), SessionLimits(), "minimal_v3_unaided")
    assert v3 == golden.read_text()
    v2 = describe_sdk(_abc_info(), SessionLimits(), "minimal_v2_unaided")
    head, _, tail = v2.partition("## Limits")
    assert v3.startswith(head) and "## Kinematics" in v3
    assert v2.split("## This robot")[1] == v3.split("## This robot")[1]  # same robot facts
    for word in ("intrinsic", "focal", "fovy", "pixel_to_world", "cam_to_workspace", "object pose"):
        assert word not in v3.lower(), word
