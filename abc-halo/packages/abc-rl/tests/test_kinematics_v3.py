"""The ``minimal_v3_unaided`` kinematics queries: IK / FK / limits / conditioning plan only, joint
moves execute, both sandboxes serve them, and the v2 profiles cannot reach them."""

from __future__ import annotations

import math
import os
import types

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from abc_harness.contract import Pose, SessionLimits  # noqa: E402
from abc_harness.fake import FakeBackend  # noqa: E402
from abc_harness.geometry import top_down  # noqa: E402
from abc_harness.sandbox.server import BackendServer  # noqa: E402
from abc_harness.session import HarnessSession  # noqa: E402
from abc_rl.backend import AbcBackend  # noqa: E402
from abc_rl.teacher.cells import NEAREST_MARK, CellWriter, Style  # noqa: E402
from abc_rl.teacher.interface import get_interface  # noqa: E402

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


def test_quality_drops_as_the_elbow_straightens(backend):
    home = list(backend.get_state().left.joints)
    straight = [*home[:2], 0.05, *home[3:]]  # joint3 (the elbow) almost straight, near its limit
    a = backend.kinematic_quality("left", home)
    b = backend.kinematic_quality("left", straight)
    assert b["manipulability"] < 0.5 * a["manipulability"]
    assert b["min_singular_value"] < a["min_singular_value"]
    assert b["closest_limit_joint"] == "joint3" and b["limit_margin_rad"] < 0.06


def test_ik_without_orientation_gives_the_nearest_reachable_point_when_out_of_reach():
    b = AbcBackend(TASK, 4, enable_depth=False)
    s = HarnessSession(b, SessionLimits(), "inprocess", sdk_profile="minimal_v3_unaided")
    try:
        out = s.run_cell(
            "sol = robot.ik('left', (0.776, 0.454, 0.115))\n"
            "n = sol.nearest_reachable_position\n"
            "print(sol.ok, sol.reason, n is not None and math.dist(n, (0.776, 0.454, 0.115)) < 0.02)\n"
            "print(robot.ik('left', (0.3, 0.2, 0.1)).nearest_reachable_position)"
        )
        assert out.stdout.splitlines() == ["False out_of_reach True", "None"], out.stdout
    finally:
        s.close()
        b.close()


def test_an_offset_target_out_of_reach_is_planned_as_commanded():
    b = AbcBackend(TASK, 5, enable_depth=False)
    try:
        b.set_execution_offset(
            1.0, seed=0
        )  # a 1 m shift (clipped at 2.5 sigma) leaves the arm's reach
        b._offset_rng = types.SimpleNamespace(normal=lambda mu, sigma, n: np.array([1.0, 1.0]))
        target = (0.35, 0.15, 0.12)
        r = b.execute([{"left": {"pose": {"position": target, "quat": list(top_down(0.0))}}}])
        assert r.status == "ok" and b.execution_offset_fallbacks == 1
        assert math.dist(b.get_state().left.pose.position, target) < 0.02
    finally:
        b.close()


_NEAR_CELL = """
ARM = 'left'
YAW = None
{go}
p0 = (0.79, 0.31, 0.12)  # about 1 cm past what the left arm reaches
r = {name}(p0)
print('moved', r.status, r.physics_steps > 0)
"""


def test_the_v3_teacher_go_moves_to_a_nearby_reachable_point_and_v2_go_has_no_ik():
    style = Style.sample(np.random.default_rng(0))
    v2 = "\n".join(CellWriter(style, get_interface("minimal_v2_unaided"), "left")._go_def())
    v3 = "\n".join(CellWriter(style, get_interface("minimal_v3_unaided"), "left")._go_def())
    assert "robot.ik" not in v2 and "robot.ik" in v3 and NEAREST_MARK in v3
    b = AbcBackend(TASK, 6, enable_depth=False)
    s = HarnessSession(b, SessionLimits(), "inprocess", sdk_profile="minimal_v3_unaided")
    try:
        out = s.run_cell(_NEAR_CELL.format(go=v3, name=style.names["go"]))
        assert out.status == "ok", out.error
        assert NEAREST_MARK in out.stdout and "out_of_reach" in out.stdout
        # The far rim: the planner solves it, the arm may still be blocked short of it.
        assert out.stdout.splitlines()[-1] == "moved ok True"
    finally:
        s.close()
        b.close()
