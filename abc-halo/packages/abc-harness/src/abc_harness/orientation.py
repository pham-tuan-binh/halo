"""Gripper orientation chosen for a position-only motion target.

Profiles with ``auto_orientation`` accept a target given only as a position: the
parent tries a fixed list of orientations, straight down first, then tilted forward
(toward +x), and keeps the first one the backend can plan. The arm's current
orientation is tried first when it is one of the list, so a sequence of small
moves does not flip the wrist.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .geometry import quat_from_axes, quat_to_matrix, top_down

#: A current orientation within this angle of a candidate counts as that candidate.
_SAME_ORIENTATION_RAD = math.radians(10.0)


def _tilted_forward(tilt_deg: float) -> tuple[float, float, float, float]:
    """Approach tilted ``tilt_deg`` from straight down toward +x, fingers closing along W y."""
    t = math.radians(tilt_deg)
    return quat_from_axes(approach=(math.sin(t), 0.0, -math.cos(t)), closing=(0.0, 1.0, 0.0))


#: (name, quat) in the order they are tried.
AUTO_ORIENTATIONS: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("down", top_down(0.0)),
    ("down_yaw180", top_down(math.pi)),
    ("down_yaw90", top_down(math.pi / 2)),
    ("down_yaw-90", top_down(-math.pi / 2)),
    ("tilt30", _tilted_forward(30.0)),
    ("tilt45", _tilted_forward(45.0)),
    ("tilt60", _tilted_forward(60.0)),
    ("forward", _tilted_forward(90.0)),
)


def _angle_rad(q0: Sequence[float], q1: Sequence[float]) -> float:
    r = quat_to_matrix(q0).T @ quat_to_matrix(q1)
    return float(math.acos(float(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))))


def auto_orientation_order(
    current_quat: Sequence[float] | None,
) -> list[tuple[str, tuple[float, float, float, float]]]:
    """``AUTO_ORIENTATIONS`` with the one matching ``current_quat`` (if any) moved first."""
    order = list(AUTO_ORIENTATIONS)
    if current_quat is None:
        return order
    for i, (_, q) in enumerate(order):
        if _angle_rad(q, current_quat) <= _SAME_ORIENTATION_RAD:
            return [order[i], *order[:i], *order[i + 1 :]]
    return order
