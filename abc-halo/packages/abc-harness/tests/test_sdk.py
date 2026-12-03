"""Pose helpers and frame geometry agree with the contract conventions."""

from __future__ import annotations

import math

import numpy as np
import pytest
from abc_harness import FakeBackend
from abc_harness.sandbox.protocol import roundtrip
from abc_harness.sdk import (
    Frame,
    Pose,
    annotate,
    quat_from_axes,
    quat_from_matrix,
    quat_multiply,
    quat_to_matrix,
    rpy,
    top_down,
)


def _close(a, b, tol=1e-9):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol)


def test_top_down_approach_is_minus_z_and_closing_is_plus_y():
    R = quat_to_matrix(top_down())
    assert _close(R[:, 2], (0, 0, -1))
    assert _close(R[:, 1], (0, 1, 0))
    assert _close(R[:, 0], (-1, 0, 0))


def test_top_down_yaw_rotates_closing_axis_counter_clockwise():
    R = quat_to_matrix(top_down(math.pi / 2))
    assert _close(R[:, 2], (0, 0, -1))
    assert _close(R[:, 1], (-1, 0, 0))


@pytest.mark.parametrize("yaw", [0.0, 0.3, -1.2, math.pi])
def test_top_down_equals_rpy_and_backend_formula(yaw):
    q = top_down(yaw)
    assert _close(quat_to_matrix(q), quat_to_matrix(rpy(0.0, math.pi, yaw)))
    assert _close(q, (0.0, -math.sin(yaw / 2), math.cos(yaw / 2), 0.0))


def test_quat_from_axes_matches_requested_axes():
    q = quat_from_axes(approach=(1, 0, 0), closing=(0, 0, 1))
    R = quat_to_matrix(q)
    assert _close(R[:, 2], (1, 0, 0)) and _close(R[:, 1], (0, 0, 1))
    assert _close(np.linalg.det(R), 1.0)
    assert _close(quat_to_matrix(quat_from_axes((0, 0, -1))), quat_to_matrix(top_down()))


def test_quat_multiply_composes_rotations():
    a, b = rpy(0.1, 0.2, 0.3), rpy(-0.4, 0.5, 0.6)
    assert _close(quat_to_matrix(quat_multiply(a, b)), quat_to_matrix(a) @ quat_to_matrix(b))
    assert _close(quat_to_matrix(quat_from_matrix(quat_to_matrix(a))), quat_to_matrix(a))


def test_pose_normalises_and_offsets():
    p = Pose([0.1, 0.2, 0.3], (2.0, 0, 0, 0))
    assert p.quat == (1.0, 0.0, 0.0, 0.0)
    assert _close(p.offset(dz=0.1).position, (0.1, 0.2, 0.4))
    assert _close(Pose((0, 0, 0), top_down()).approach, (0, 0, -1))
    with pytest.raises(ValueError, match="position"):
        Pose((0.0, 1.0), top_down())


@pytest.mark.parametrize("camera", ["top", "left_wrist"])
def test_frame_project_and_pixel_to_world_round_trip(camera):
    fb = FakeBackend(image_size=(48, 64))
    f = Frame.from_camera_frame(roundtrip_frame(fb, camera))
    pts = np.array([[0.40, 0.10, 0.0], [0.30, -0.20, 0.0], [0.35, 0.25, 0.05]])
    uv = f.project(pts)
    back = f.pixel_to_world(uv[:, 0], uv[:, 1], z=pts[:, 2])
    assert _close(back, pts, 1e-9)
    u, v = f.project(pts[0])
    assert _close(f.pixel_to_world(u, v), pts[0], 1e-9)


def test_deproject_uses_depth():
    fb = FakeBackend(
        image_size=(48, 64), objects=[{"position_m": (0.4, 0.0, 0.02), "size_m": 0.06}]
    )
    f = Frame.from_camera_frame(fb.render("top", depth=True))
    u, v = f.project((0.4, 0.0, 0.05))
    xyz = f.deproject(u, v)
    assert abs(xyz[2] - 0.05) < 1e-6
    assert np.linalg.norm(xyz[:2] - (0.4, 0.0)) < 0.02
    with pytest.raises(ValueError, match="depth"):
        Frame.from_camera_frame(fb.render("top")).deproject(1, 1)


def test_top_camera_image_up_is_plus_x_and_right_is_minus_y():
    f = Frame.from_camera_frame(FakeBackend(image_size=(48, 64)).render("top"))
    u0, v0 = f.project((0.4, 0.0, 0.0))
    u1, v1 = f.project((0.5, 0.0, 0.0))
    u2, _ = f.project((0.4, -0.1, 0.0))
    assert v1 < v0 and u2 > u0


def test_annotate_draws_without_modifying_input():
    img = np.zeros((60, 80, 3), np.uint8)
    out = annotate(img, points=[(40, 30, "A")], grid=20)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert img.sum() == 0 and out.sum() > 0
    assert annotate(np.random.rand(10, 12)).shape == (10, 12, 3)


def roundtrip_frame(fb, camera):
    f = fb.render(camera)
    f.cam_to_workspace = roundtrip(f.cam_to_workspace)
    return f
