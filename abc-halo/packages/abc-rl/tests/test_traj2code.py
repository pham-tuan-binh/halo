"""traj2code pieces that need no simulator: task mapping, chunking, retargeting, cell numbers."""

from __future__ import annotations

import math

import numpy as np
import pytest
from abc_rl.traj2code import chunk, offpath, source
from abc_rl.traj2code.demo import _num, _vec
from abc_rl.traj2code.expert import ExpertTrack
from abc_rl.traj2code.script import Script, object_axis

DOWN = (0.0, 0.0, 1.0, 0.0)  # top_down(0)


def test_heldout_dataset_tasks_are_refused():
    for name in (
        "lego_blocks_sorting",
        "sim_load_the_plates_into_the_dish_rack",
        "sim_spell_agi",
        "sim_spell_xdof",
        "sim_spell_bair",
    ):
        with pytest.raises(ValueError):
            source.get_source(name)
    assert {t.family for t in source.SOURCE_TASKS.values()} == {
        "handover",
        "bottles",
        "clutter",
        "relative",
    }


def _track() -> ExpertTrack:
    """Right arm: approach (0-40), descend (40-60), close (60-70), lift+carry (70-120), open (120)."""
    T = 160
    t = np.arange(T)
    right = np.zeros((T, 3))
    right[:, 0] = 0.30
    right[:, 1] = np.interp(t, [0, 40, 60, 120, 160], [-0.30, -0.10, -0.10, 0.20, 0.20])
    right[:, 2] = np.interp(
        t, [0, 40, 60, 70, 90, 120, 160], [0.30, 0.10, 0.03, 0.03, 0.15, 0.15, 0.25]
    )
    left = np.tile([0.2, 0.3, 0.35], (T, 1))
    cmd = np.where((t >= 60) & (t < 120), 0.0, 1.0)
    state = np.where((t >= 63) & (t < 120), 0.3, 1.0)
    obj = np.tile([0.30, -0.10, 0.02], (T, 1)).astype(float)
    held = (t >= 70) & (t < 120)
    obj[held] = right[held] - [0, 0, 0.01]
    obj[t >= 120] = obj[119] * [1, 1, 0] + [0, 0, 0.02]
    quat = {a: np.tile(DOWN, (T, 1)) for a in ("left", "right")}
    return ExpertTrack(
        "ep",
        "bottle_placement",
        123456,
        {"left": left, "right": right},
        quat,
        {"left": np.ones(T), "right": cmd},
        {"left": np.ones(T), "right": state},
        {"bottle_1_joint": obj},
    )


def test_grips_find_the_held_object_and_the_stall_frame():
    tr = _track()
    (g,) = chunk.grips(tr, start="command")
    assert (g.arm, g.start, g.end, g.obj) == ("right", 60, 120, "bottle_1_joint")
    (g,) = chunk.grips(tr, start="stall")
    assert g.start == 63  # the measured opening stops falling three frames after the command


def test_phases_are_named_and_ordered():
    ph = chunk.phases(_track(), grip_start="command")
    names = [p.name for p in ph]
    assert names[:3] == ["approach", "descend", "close"]
    assert (
        names.index("lift") < names.index("carry") < names.index("release") < names.index("retreat")
    )
    assert next(p for p in ph if p.name == "release").extra["kind"] == "place"


def test_fit_keys_stays_within_tolerance():
    tr = _track()
    keys = chunk.fit_keys(tr.pos["right"], tr.quat["right"], 0, 159, tol_m=0.01, rot_w_m=0.05)
    P = tr.pos["right"]
    for a, b in zip(keys[:-1], keys[1:], strict=True):
        for k in range(a + 1, b):
            s = (k - a) / (b - a)
            assert np.linalg.norm(P[k] - (P[a] + s * (P[b] - P[a]))) <= 0.01 + 1e-9


def test_segments_cut_at_gripper_events():
    tr = _track()
    segs = chunk.segments(tr, chunk.phases(tr, grip_start="command"))
    assert [[e.name for e in s.events] for s in segs][:2] == [["close"], ["release"]]
    assert all(set(wp) == {"right"} for s in segs for wp in s.waypoints)


def test_nudge_retarget_is_rigid():
    k = chunk.KeyPose(5, (0.4, 0.1, 0.05), DOWN)
    sc = Script(
        "bottles",
        "right",
        "b",
        "bottle",
        k,
        (0, 0, -1),
        (0, 1, 0),
        0.06,
        0.5,
        0.3,
        0.05,
        held=[{"right": k}],
    )
    n = offpath.Nudge(centre=k.pos, shift=(0.03, -0.02, 0.0), yaw=math.radians(20))
    out = offpath.retarget(sc, n)
    assert np.allclose(out.grasp.pos, (0.43, 0.08, 0.05))  # the centre only shifts
    assert math.isclose(out.axis_yaw, 0.3 + math.radians(20))
    assert np.allclose(out.closing, (-math.sin(math.radians(20)), math.cos(math.radians(20)), 0.0))
    same = offpath.retarget(sc, offpath.Nudge(k.pos, (0.0, 0.0, 0.0), 0.0))
    assert np.allclose(same.held[0]["right"].pos, k.pos) and np.allclose(same.grasp.quat, DOWN)


def test_object_axis_of_a_long_object():
    rng = np.random.default_rng(0)
    pts = np.c_[
        rng.uniform(-0.1, 0.1, 400), rng.uniform(-0.01, 0.01, 400), rng.uniform(0, 0.02, 400)
    ]
    R = np.array([[math.cos(0.5), -math.sin(0.5), 0], [math.sin(0.5), math.cos(0.5), 0], [0, 0, 1]])
    yaw, aspect = object_axis(pts @ R.T)
    assert aspect > 5 and math.isclose(yaw, 0.5, abs_tol=0.02)
    assert object_axis(np.c_[rng.normal(size=(400, 2)), np.zeros(400)])[0] is None


def test_cell_numbers_sit_on_the_grids():
    assert (
        _num(0.1234, 0.005) == "0.125" and _num(-0.0001, 0.005) == "0" and _num(0.5, 0.05) == "0.5"
    )
    assert _vec((0.55, -0.1, -0.83)) == "(0.55, -0.1, -0.85)"
    assert _vec((0.3014, -0.2, 0.05), 0.005) == "(0.3, -0.2, 0.05)"


def _cell_functions(arm: str = "left", unaided: bool = True) -> dict:
    """Execute the first cell's composed functions (not the probe) with a stub robot."""
    from abc_rl.traj2code import demo2

    class _Iface:
        gripper_by = "eye" if unaided else "marker"

    d = demo2.GoalDemonstrator.__new__(demo2.GoalDemonstrator)
    d.arm, d.other, d.speed, d.interface = arm, "right", 0.08, _Iface()
    d.h = {k: v[0] for k, v in demo2._NAMES.items()}
    ns: dict = {"np": np, "math": math, "robot": None}
    exec("\n".join(d._functions()), ns)
    return ns


def test_v2_tool_orientation_matches_canon_and_sdk_frame():
    from abc_harness.geometry import quat_from_axes, quat_to_matrix
    from abc_rl.traj2code import demo2

    ns = _cell_functions()
    for tilt, az, roll in [(0, 0, 0), (30, 45, 330), (75, -60, 15), (90, 120, 270)]:
        q = ns["grip_pose"](tilt, az, roll)
        ap, cl = demo2._orient_np(tilt, az, roll)
        ref = quat_from_axes(approach=tuple(ap), closing=tuple(cl))
        assert np.allclose(
            np.asarray(quat_to_matrix(q)), np.asarray(quat_to_matrix(ref)), atol=1e-6
        )
        # canon recovers the angles a cell would be written with
        assert demo2.canon(ap, cl) == (tilt, az if tilt else 0, roll) or tilt == 0


def test_v2_atomic_check_flags_calls_outside_the_basis():
    from abc_rl.traj2code.checks import atomic_violations

    def ep(cell: str, profile: str = "minimal_v2_unaided") -> dict:
        return {"env_config": {"sdk_profile": profile}, "turns": [{"input_cell": cell}]}

    ok = "robot.move(left=(0.3, 0.1, 0.2))\nrobot.gripper(left=0.0)\nrobot.state()\nrobot.look('top')"
    assert atomic_violations(ep(ok)) == []
    assert atomic_violations(ep("robot.move_waypoints([])")) == ["robot.move_waypoints"]
    assert atomic_violations(ep("robot.move(left=(0, 0, 0.2), left_gripper=0.5)")) == [
        "gripper inside robot.move"
    ]
    assert atomic_violations(ep("m = marker_position(img, 'left')")) == [
        "marker_position (unaided)"
    ]
    assert atomic_violations(ep("m = marker_position(img, 'left')", "minimal_v2")) == []
