"""Tests for the ABC-Sim backend: frames, IK, motion, budget, cameras, determinism."""

from __future__ import annotations

import math
import os

# MuJoCo picks its GL backend at first import; render headless through EGL.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from abc_harness.contract import ArmTarget, Pose, RobotBackend, Waypoint  # noqa: E402
from abc_rl.backend import AbcBackend, top_down_quat  # noqa: E402
from abc_rl.backend.geometry import mat_to_quat, quat_to_mat  # noqa: E402

TASK = "inhand_transfer_item_to_other_side"


@pytest.fixture(scope="module")
def backend():
    b = AbcBackend(TASK, 0, enable_depth=True)
    yield b
    b.close()


def _fresh(seed: int = 0, **kw) -> AbcBackend:
    return AbcBackend(TASK, seed, enable_depth=kw.pop("enable_depth", False), **kw)


def _move(b: AbcBackend, arm: str, pos, quat=None, gripper=None, duration_s=None):
    quat = top_down_quat(0.0) if quat is None else quat
    return b.execute(
        [Waypoint(**{arm: ArmTarget(Pose(tuple(pos), quat), gripper)}, duration_s=duration_s)]
    )


def test_backend_satisfies_contract_protocol(backend):
    assert isinstance(backend, RobotBackend)
    info = backend.info()
    assert info.cameras == ("top", "left_wrist", "right_wrist")
    assert info.image_size == (480, 640)
    assert abs(info.control_dt_s - 0.034) < 1e-9


def test_workspace_frame_puts_arm_bases_on_x_zero_and_table_at_z_zero(backend):
    left, right = backend.arm_base_W["left"], backend.arm_base_W["right"]
    assert abs(left[0]) < 1e-9 and abs(right[0]) < 1e-9
    assert left[1] == pytest.approx(0.31) and right[1] == pytest.approx(-0.31)
    # The arm mounts sit 1 cm above the table plane.
    assert left[2] == pytest.approx(0.01)


def test_tool_frame_closing_axis_is_plus_y_and_approach_is_plus_z(backend):
    kin = backend.kin
    m, d = kin.model, kin.data
    q = backend._home["left"]
    _, R = kin.fk("left", q)
    pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_lf_down")
    finger = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_left_finger")
    palm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_link_6")
    positions = []
    for finger_m in (0.0, 0.04):
        d.qpos[m.jnt_qposadr[finger]] = finger_m
        tool_pos, _ = kin.fk("left", q)
        positions.append(d.xpos[pad].copy())
    motion = R.T @ (positions[1] - positions[0])
    assert motion[1] == pytest.approx(0.04, abs=1e-6)
    assert abs(motion[0]) < 1e-6 and abs(motion[2]) < 1e-6
    palm_in_tool = R.T @ (d.xpos[palm] - tool_pos)
    assert palm_in_tool[2] < -0.1


def test_ik_round_trip_recovers_forward_kinematics(backend):
    kin = backend.kin
    rng = np.random.default_rng(0)
    for arm in ("left", "right"):
        for _ in range(5):
            q = backend._home[arm] + rng.uniform(-0.4, 0.4, 6)
            q = np.clip(q, kin.lo[arm], kin.hi[arm])
            p, R = kin.fk(arm, q)
            r = kin.solve(arm, p, R, backend._home[arm], backend._home[arm])
            assert r.ok
            p2, R2 = kin.fk(arm, r.q)
            assert np.linalg.norm(p2 - p) < 0.002


def test_ik_solves_reachable_poses_from_home_for_both_arms(backend):
    # Random in-limit left configurations above the table and their y-mirrors for the
    # right arm: an exact solution exists for every target.
    kin, mirror = backend.kin, np.array([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0])
    rng = np.random.default_rng(0)
    misses, n = 0, 0
    while n < 60:
        q = kin.lo["left"] + rng.random(6) * (kin.hi["left"] - kin.lo["left"])
        p_l, R_l = kin.fk("left", q)
        x_m, y_m, z_m = backend.world_to_W(p_l)
        if not (0.05 < x_m < 0.6 and abs(y_m) < 0.6 and 0.0 < z_m < 0.4):
            continue
        if np.any(mirror * q < kin.lo["right"]) or np.any(mirror * q > kin.hi["right"]):
            continue
        n += 1
        p_r, R_r = kin.fk("right", mirror * q)
        for arm, p, R in (("left", p_l, R_l), ("right", p_r, R_r)):
            misses += not kin.solve(arm, p, R, backend._home[arm], backend._home[arm]).ok
    assert misses <= 1, misses  # 8 restarts missed 24 of 600; 24 mirrored restarts miss 3


@pytest.mark.parametrize("arm", ["left", "right"])
def test_mirrored_forward_approach_is_reachable(arm):
    # scripted's report: approach +x, closing +y at (0.4, 0, 0.32) from home. The 180-degree
    # rotation about the approach needs joint 6 at +-pi, beyond its +-2.09 rad limit.
    b = AbcBackend("put_bottles", 0, enable_depth=False)
    try:
        R = np.column_stack([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        target = ArmTarget(Pose((0.4, 0.0, 0.32), tuple(mat_to_quat(R))))
        assert b.execute([Waypoint(**{arm: target})]).status == "ok"
    finally:
        b.close()


def test_check_reports_reachability_without_moving(backend):
    before = backend.get_state()
    far = backend.check([Waypoint(right=ArmTarget(Pose((3.0, 0.0, 0.1))))])
    near = backend.check([Waypoint(left=ArmTarget(Pose((0.3, 0.2, 0.15), top_down_quat())))])
    assert far.status == "unreachable" and far.failure["reason"] == "out_of_reach"
    assert near.status == "ok" and near.physics_steps == 0 and "nothing executed" in near.message
    after = backend.get_state()
    assert after.physics_steps == before.physics_steps
    assert after.left.pose.position == before.left.pose.position


@pytest.mark.parametrize("tilt_deg", [0.0, 15.0, 30.0, 45.0])
def test_ik_solves_mirrored_targets_for_both_arms(backend, tilt_deg):
    s, c = math.sin(math.radians(tilt_deg)), math.cos(math.radians(tilt_deg))
    for arm, sign in (("left", 1.0), ("right", -1.0)):
        # Approach tilted toward the other arm, closing axis along W x (scripted's repro).
        z = np.array([0.0, -sign * s, -c])
        y = np.array([sign, 0.0, 0.0])
        R = np.column_stack([np.cross(y, z), y, z])
        p = backend.W_to_world((0.28, sign * 0.065, 0.12))
        r = backend.kin.solve(arm, p, R, backend._home[arm], backend._home[arm])
        assert r.ok, (arm, r.pos_err_m, r.rot_err_rad)


def test_execute_reaches_target_within_2mm_and_points_down():
    b = _fresh()
    for arm, pos in (("left", (0.35, 0.20, 0.10)), ("right", (0.30, -0.25, 0.05))):
        r = _move(b, arm, pos, top_down_quat(0.3))
        assert r.ok, r.message
        st = b.get_state().arm(arm)
        assert np.linalg.norm(np.subtract(st.pose.position, pos)) < 0.002
        approach = quat_to_mat(st.pose.quat)[:, 2]
        assert approach @ np.array([0, 0, -1.0]) > math.cos(math.radians(1.5))
        assert r.tracking_error[arm]["pos_m"] < 0.002
    b.close()


def test_gripper_open_is_one_and_closed_is_zero():
    b = _fresh()
    st = b.get_state()
    assert st.left.gripper > 0.95 and st.left.gripper_width_m == pytest.approx(0.0958, abs=0.002)
    r = b.execute([Waypoint(left=ArmTarget(gripper=0.0), right=ArmTarget(gripper=0.5))])
    assert r.ok
    st = b.get_state()
    assert st.left.gripper < 0.02 and st.left.gripper_width_m < 0.003
    assert st.right.gripper == pytest.approx(0.5, abs=0.03)
    b.close()


def test_unreachable_target_executes_nothing():
    b = _fresh()
    before = b.get_state()
    r = b.execute(
        [
            Waypoint(left=ArmTarget(Pose((0.3, 0.2, 0.1), top_down_quat(0.0)))),
            Waypoint(left=ArmTarget(Pose((1.2, 0.3, 0.1), top_down_quat(0.0)))),
        ]
    )
    assert r.status == "unreachable"
    assert r.physics_steps == 0 and b.physics_steps == 0
    assert r.failure["waypoint"] == 1 and r.failure["arm"] == "left"
    assert r.failure["reason"] == "out_of_reach"
    assert "out of reach" in r.message and "closest reachable" in r.message
    assert r.state.left.joints == before.left.joints
    b.close()


def test_target_below_table_is_rejected():
    b = _fresh()
    r = _move(b, "right", (0.3, -0.2, -0.05))
    assert r.status == "unreachable" and r.failure["reason"] == "below_table"
    b.close()


def test_budget_stops_exactly_at_budget_and_later_calls_do_not_step():
    calls = []
    b = _fresh(physics_budget=100, on_control_step=lambda be: calls.append(be.physics_steps))
    r = _move(b, "left", (0.35, 0.2, 0.1))
    assert r.status == "budget_exhausted"
    assert r.physics_steps == 100 and b.physics_steps == 100
    assert calls[-1] == 100 and len(calls) == math.ceil(100 / 17)
    r2 = _move(b, "left", (0.30, 0.2, 0.1))
    assert r2.status == "budget_exhausted" and r2.physics_steps == 0
    b.close()


def test_finish_makes_execute_return_episode_over():
    b = _fresh()
    b.finish()
    r = b.execute([b.home_waypoint()])
    assert r.status == "episode_over" and r.physics_steps == 0
    b.close()


def test_requested_duration_too_short_is_stretched():
    b = _fresh()
    r = _move(b, "left", (0.30, 0.15, 0.08), duration_s=0.05)
    assert r.ok and "stretched" in r.message
    assert r.duration_s > 0.5
    b.close()


def _deproject(frame, u: int, v: int) -> np.ndarray:
    fx, fy, cx, cy = frame.intrinsics
    z = float(frame.depth[v, u])
    p_cam = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])
    T = frame.cam_to_workspace
    return T[:3, :3] @ p_cam + T[:3, 3]


def _project(frame, p) -> tuple[float, float]:
    fx, fy, cx, cy = frame.intrinsics
    T = frame.cam_to_workspace
    pc = T[:3, :3].T @ (np.asarray(p) - T[:3, 3])
    return fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy


@pytest.mark.parametrize("point", [(0.55, 0.0, 0.0), (0.45, -0.45, 0.0), (0.50, 0.35, 0.0)])
def test_top_camera_projection_and_depth_agree_on_table_points(backend, point):
    frame = backend.render("top", depth=True)
    u, v = _project(frame, point)
    p = _deproject(frame, int(round(u)), int(round(v)))
    # One pixel at ~1.2 m is ~3 mm, so allow 5 mm.
    assert np.linalg.norm(p - np.array(point)) < 0.005


def test_wrist_camera_deprojects_table_pixels_onto_the_table_plane():
    b = _fresh(enable_depth=True)
    assert _move(b, "left", (0.30, 0.20, 0.15)).ok
    frame = b.render("left_wrist", depth=True)
    # With top_down(0) the wrist camera looks back toward the bases; the upper
    # image rows show only the table top.
    for u, v in ((320, 120), (150, 60), (500, 60)):
        p = _deproject(frame, u, v)
        assert abs(p[2]) < 0.003
        uu, vv = _project(frame, p)
        assert abs(uu - u) < 0.5 and abs(vv - v) < 0.5
    b.close()


def test_render_unknown_camera_lists_valid_ids(backend):
    with pytest.raises(ValueError, match="top"):
        backend.render("front")


def test_same_seed_gives_identical_scene_and_trajectory():
    finals = []
    for _ in range(2):
        b = _fresh(seed=3)
        h = b.scene_config()["initial_state_hash"]
        _move(b, "left", (0.30, 0.20, 0.08), gripper=0.2)
        finals.append((h, np.array(b.sim.data.qpos).copy()))
        b.close()
    assert finals[0][0] == finals[1][0]
    assert np.array_equal(finals[0][1], finals[1][1])


def test_two_instances_do_not_share_state():
    a, b = _fresh(seed=4), _fresh(seed=4)
    other = _fresh(seed=5)
    _move(a, "right", (0.30, -0.20, 0.08))
    _move(other, "left", (0.30, 0.20, 0.08))
    _move(b, "right", (0.30, -0.20, 0.08))
    assert np.array_equal(np.array(a.sim.data.qpos), np.array(b.sim.data.qpos))
    assert a.scene_config()["randomization"] != other.scene_config()["randomization"]
    for x in (a, b, other):
        x.close()


@pytest.mark.slow
def test_bottles_task_resets_and_moves():
    b = AbcBackend("put_plastic_bottles_in_bin", 0, enable_depth=False)
    assert "bottles" in b.instruction
    assert _move(b, "left", (0.30, 0.20, 0.12)).ok
    assert b.evaluate()["success"] is False
    b.close()
