"""Scripted controllers: cell loading, feedback parsing, perception and planning without the simulator."""

from __future__ import annotations

import math
import types

import numpy as np
import pytest
from abc_harness import sdk
from abc_rl.policies.scripted.base import load_cell, parse_feedback
from abc_rl.runner import make_policy, registered_policies


def _cell_namespace(*names: str) -> dict:
    """Execute helper cells in a namespace with the SDK names they use."""
    ns: dict = {"np": np, "math": math, "annotate": lambda img, points=None, color=None: img}
    ns.update(
        {
            name: getattr(sdk, name)
            for name in ("Pose", "top_down", "quat_from_axes", "quat_multiply", "quat_to_matrix")
        }
    )
    for name in names:
        exec(compile(load_cell(name), f"<{name}>", "exec"), ns)
    return ns


def _top_frame(
    objects_m: list[tuple[float, float, float, float, float, float]],
) -> types.SimpleNamespace:
    """Synthetic top camera looking straight down from 1.2 m with box objects
    (cx, cy, length, width, height, yaw) on the table."""
    H, W, f = 240, 320, 300.0
    cam_z_m = 1.2
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    T[:3, 3] = [0.35, 0.0, cam_z_m]
    v, u = np.mgrid[0:H, 0:W]
    ray = (
        np.stack([(u - (W - 1) / 2) / f, (v - (H - 1) / 2) / f, np.ones((H, W))], -1) @ T[:3, :3].T
    )
    depth = np.full((H, W), cam_z_m)
    for cx, cy, length, width, height, yaw in objects_m:
        xy = T[:2, 3] + ray[..., :2] * (cam_z_m - height)
        d = xy - [cx, cy]
        s = d @ [math.cos(yaw), math.sin(yaw)]
        t = d @ [-math.sin(yaw), math.cos(yaw)]
        inside = (np.abs(s) < length / 2) & (np.abs(t) < width / 2)
        depth[inside] = np.minimum(depth[inside], cam_z_m - height)
    rgb = np.full((H, W, 3), 160, dtype=np.uint8)
    return types.SimpleNamespace(
        rgb=rgb,
        depth=depth.astype(np.float32),
        intrinsics=(f, f, (W - 1) / 2, (H - 1) / 2),
        cam_to_workspace=T,
    )


def test_load_cell_strips_lint_pragma() -> None:
    src = load_cell("perception")
    assert "# ruff:" not in src
    assert "def find_objects" in src


def test_load_cell_unknown_name_lists_valid_ones() -> None:
    with pytest.raises(ValueError, match="valid"):
        load_cell("nope")


def test_parse_feedback_reads_last_key_value() -> None:
    fb = "stdout:\npick arm=right gap_m=0.0398 holding=False\npick arm=right gap_m=0.04 holding=True\n"
    kv = parse_feedback(fb)
    assert kv["holding"] == "True"
    assert kv["gap_m"] == "0.04"


def test_scripted_policies_are_registered() -> None:
    names = registered_policies()
    for spec in ("scripted:handover", "scripted:handover_drop", "scripted:bottle_place"):
        assert spec in names
        policy = make_policy(spec)
        assert policy.env_overrides == {"enable_depth": True}


def test_find_objects_recovers_position_axis_and_height() -> None:
    ns = _cell_namespace("perception")
    frame = _top_frame([(0.30, -0.20, 0.22, 0.04, 0.04, 0.6)])
    objects, _ = ns["find_objects"](frame)
    assert len(objects) == 1
    o = objects[0]
    assert np.hypot(o["center"][0] - 0.30, o["center"][1] + 0.20) < 0.005
    assert abs(math.remainder(o["axis_yaw"] - 0.6, math.pi)) < math.radians(2)
    assert abs(o["height_m"] - 0.04) < 0.002
    assert abs(o["length_m"] - 0.22) < 0.01
    assert o["lying"]


def test_plan_handover_refuses_standing_objects() -> None:
    ns = _cell_namespace("perception", "motion", "handover")
    frame = _top_frame([(0.30, 0.20, 0.07, 0.07, 0.12, 0.0)])
    objects, _ = ns["find_objects"](frame)
    plan, reason = ns["plan_handover"](objects[0])
    assert plan is None
    assert "stands" in reason


def test_plan_handover_gives_from_the_object_side() -> None:
    ns = _cell_namespace("perception", "motion", "handover")
    frame = _top_frame([(0.30, -0.25, 0.24, 0.035, 0.035, 1.2)])
    objects, _ = ns["find_objects"](frame)
    plan, reason = ns["plan_handover"](objects[0])
    assert reason == "ok"
    assert plan["giver"] == "right" and plan["receiver"] == "left"
    for option in plan["options"]:
        assert 0.10 <= option["spacing_m"] <= 0.16
