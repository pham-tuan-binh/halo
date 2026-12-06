"""The ``minimal_v3_unaided`` kinematics queries: IK / FK / limits / conditioning plan only, joint
moves execute, both sandboxes serve them, and the v2 profiles cannot reach them."""

from __future__ import annotations

import math
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from abc_harness.contract import Pose, SessionLimits  # noqa: E402
from abc_harness.fake import FakeBackend  # noqa: E402
from abc_harness.geometry import top_down  # noqa: E402
from abc_harness.sandbox.server import BackendServer  # noqa: E402
from abc_harness.session import HarnessSession  # noqa: E402
from abc_rl.backend import AbcBackend  # noqa: E402

TASK = "inhand_transfer_item_to_other_side"


@pytest.fixture(scope="module")
def backend():
    b = AbcBackend(TASK, 0, enable_depth=False)
    yield b
    b.close()


def test_ik_then_fk_returns_the_target_and_nothing_moves(backend):
    before = backend.get_state()
    steps = backend.physics_steps
    target = (0.35, 0.15, 0.10)
    sol = backend.solve_ik("left", Pose(target, top_down(0.0)))
    assert sol["ok"] and len(sol["joints"]) == 6
    pose = backend.forward_kinematics("left", sol["joints"])
    assert math.dist(pose.position, target) < 0.003
    assert backend.physics_steps == steps
    assert backend.get_state().left.joints == before.left.joints


def test_ik_failures_say_why(backend):
    far = backend.solve_ik("left", Pose((1.5, 0.2, 0.1), top_down(0.0)))
    assert not far["ok"] and far["reason"] == "out_of_reach"
    assert far["nearest_reachable_position"] and "out of reach" in far["message"]
    low = backend.solve_ik("left", Pose((0.3, 0.2, -0.05), top_down(0.0)))
    assert not low["ok"] and low["reason"] == "below_table"


def test_limits_and_quality_describe_the_arm(backend):
    lo, hi = backend.joint_limits("right")
    assert len(lo) == len(hi) == 6 and all(a < b for a, b in zip(lo, hi, strict=True))
    q = backend.get_state().right.joints
    qual = backend.kinematic_quality("right", q)
    assert qual["manipulability"] >= 0 and qual["min_singular_value"] >= 0
    assert qual["limit_margin_rad"] == pytest.approx(
        min(min(a - b, c - a) for a, b, c in zip(q, lo, hi, strict=True)), abs=1e-6
    )
    assert qual["closest_limit_joint"].startswith("joint")


def test_joint_move_goes_to_the_joints_and_refuses_out_of_range():
    b = AbcBackend(TASK, 1, enable_depth=False)
    try:
        sol = b.solve_ik("right", Pose((0.35, -0.15, 0.12), top_down(0.0)))
        r = b.execute_joints("right", sol["joints"])
        assert r.status == "ok" and r.physics_steps > 0
        assert math.dist(b.get_state().right.pose.position, (0.35, -0.15, 0.12)) < 0.02
        lo, _ = b.joint_limits("right")
        bad = list(sol["joints"])
        bad[0] = lo[0] - 0.5
        steps = b.physics_steps
        r = b.execute_joints("right", bad)
        assert r.status == "unreachable" and r.failure["reason"] == "joint_limit"
        assert b.physics_steps == steps
    finally:
        b.close()


_CELL = """
sol = robot.ik("left", (0.35, 0.15, 0.10))
print("ok", sol.ok, len(sol.joints), sol.quat is not None)
p = robot.fk("left", sol.joints)
print("fk", round(math.dist(p.position, (0.35, 0.15, 0.10)), 3))
lo, hi = robot.joint_limits("left")
print("limits", len(lo), len(hi))
print("quality", sorted(robot.quality("left")))
print("orients", "down" in robot.orientations("left", (0.35, 0.15, 0.10)))
far = robot.ik("left", (1.5, 0.2, 0.1))
print("far", far.ok, far.reason, bool(far))
robot.move_joints("left", sol.joints)
print("moved", round(math.dist(robot.state().left.pose.position, (0.35, 0.15, 0.10)), 2) < 0.02)
try:
    robot.move_joints("left", [9.0] * 6)
except UnreachableError as e:
    print("refused", "outside their range" in str(e))
"""


@pytest.mark.parametrize("sandbox", ["inprocess", "subprocess"])
def test_a_v3_cell_uses_every_call_in_either_sandbox(sandbox):
    b = AbcBackend(TASK, 2, enable_depth=False)
    s = HarnessSession(b, SessionLimits(), sandbox, sdk_profile="minimal_v3_unaided")
    try:
        out = s.run_cell(_CELL)
        assert out.status == "ok", out.error
        lines = out.stdout.splitlines()
        assert lines == [
            "ok True 6 True",
            "fk 0.0",
            "limits 6 6",
            "quality ['closest_limit_joint', 'limit_margin_rad', 'manipulability', 'min_singular_value']",
            "orients True",
            "far False out_of_reach False",
            "moved True",
            "refused True",
        ], out.stdout
        assert "robot.ik(arm, position" in s.sdk_description
    finally:
        s.close()
        b.close()


def test_v2_profiles_cannot_reach_the_kinematics_calls():
    b = AbcBackend(TASK, 3, enable_depth=False)
    s = HarnessSession(b, SessionLimits(), "inprocess", sdk_profile="minimal_v2_unaided")
    try:
        out = s.run_cell("print(hasattr(robot, 'ik'), hasattr(robot, 'move_joints'))")
        assert out.stdout.strip() == "False False"
        server = s._server
        with pytest.raises(Exception, match="not available"):
            server.handle("ik", {"arm": "left", "position": [0.3, 0.1, 0.1], "quat": None})
        assert "robot.ik" not in s.sdk_description
    finally:
        s.close()
        b.close()


def test_v3_refuses_a_backend_without_kinematics():
    with pytest.raises(ValueError, match="solve_ik"):
        BackendServer(FakeBackend(), profile="minimal_v3_unaided")


def test_quality_drops_near_a_singular_stretched_pose(backend):
    folded = backend.kinematic_quality("left", backend.get_state().left.joints)["manipulability"]
    sol = backend.solve_ik("left", Pose((0.62, 0.31, 0.05), None))
    stretched = backend.kinematic_quality("left", sol["joints"] if sol["ok"] else np.zeros(6))
    assert stretched["manipulability"] < folded
