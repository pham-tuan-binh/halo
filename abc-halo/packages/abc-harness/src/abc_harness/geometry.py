"""Quaternion helpers and the validated tool Pose used by the SDK."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import contract as C

# Quaternions are (w, x, y, z) and rotate tool axes into the workspace frame W.


def _as_quat(q: Sequence[float]) -> np.ndarray:
    a = np.asarray(q, dtype=float).reshape(-1)
    if a.shape != (4,) or not np.all(np.isfinite(a)):
        raise ValueError(f"Expected quaternion as 4 finite numbers (w, x, y, z), got {q!r}")
    n = float(np.linalg.norm(a))
    if n < 1e-9:
        raise ValueError(f"Expected a non-zero quaternion, got {q!r}")
    return a / n


def quat_multiply(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float, float]:
    """Hamilton product `a * b` (apply `b` first, then `a`)."""
    w1, x1, y1, z1 = (float(v) for v in a)
    w2, x2, y2, z2 = (float(v) for v in b)
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def quat_conjugate(q: Sequence[float]) -> tuple[float, float, float, float]:
    w, x, y, z = (float(v) for v in q)
    return (w, -x, -y, -z)


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    """3x3 rotation matrix; its columns are the tool x, y, z axes in `W`."""
    w, x, y, z = _as_quat(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_from_matrix(R: Any) -> tuple[float, float, float, float]:
    """Unit quaternion (w, x, y, z) from a 3x3 rotation matrix (w >= 0)."""
    m = np.asarray(R, dtype=float).reshape(3, 3)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    a = _as_quat(q)
    if a[0] < 0:
        a = -a
    return tuple(float(v) for v in a)  # type: ignore[return-value]


def rotate(q: Sequence[float], v: Sequence[float]) -> np.ndarray:
    """Rotate vector(s) `v` (shape (3,) or (N, 3)) by quaternion `q`."""
    return np.asarray(v, dtype=float) @ quat_to_matrix(q).T


def rpy(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Quaternion for `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)` (radians).

    Starting from a tool frame aligned with `W` (approach pointing UP), roll
    about W x, then pitch about W y, then yaw about W z.  `top_down(yaw) ==
    rpy(0, math.pi, yaw)`.
    """
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    q = quat_multiply((cy, 0, 0, sy), quat_multiply((cp, 0, sp, 0), (cr, sr, 0, 0)))
    return tuple(float(v) for v in _as_quat(q))  # type: ignore[return-value]


def quat_from_axes(
    approach: Sequence[float], closing: Sequence[float] | None = None
) -> tuple[float, float, float, float]:
    """Orientation with tool +z along `approach` and tool +y as close as possible to `closing`.

    Both are W vectors and need not be unit or perpendicular. `closing` defaults
    to W +y, or W +x when approaching along y.
    """
    z = np.asarray(approach, dtype=float).reshape(3)
    if not np.all(np.isfinite(z)) or np.linalg.norm(z) < 1e-9:
        raise ValueError(f"Expected approach as a non-zero 3-vector, got {approach!r}")
    z = z / np.linalg.norm(z)
    if closing is None:
        closing = (0.0, 1.0, 0.0) if abs(z[1]) < 0.95 else (1.0, 0.0, 0.0)
    y = np.asarray(closing, dtype=float).reshape(3)
    y = y - z * float(y @ z)
    if np.linalg.norm(y) < 1e-6:
        raise ValueError(
            f"Expected closing axis not parallel to approach {approach!r}, got {closing!r}"
        )
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return quat_from_matrix(np.column_stack([x, y, z]))


def top_down(yaw: float = 0.0) -> tuple[float, float, float, float]:
    """Quaternion for a straight-down grasp.

    Tool approach (+z) = W -z.  `yaw=0`: fingers close along W y (left-right),
    tool +x = W -x.  Positive `yaw` rotates the gripper counter-clockwise seen
    from above, so `yaw=pi/2` closes the fingers along W x (forward-back).
    Equal to `(0, -sin(yaw/2), cos(yaw/2), 0)`.
    """
    return (0.0, -math.sin(yaw / 2), math.cos(yaw / 2), 0.0)


# Pose (contract.Pose with validation + helpers)
def _as_xyz(p: Any, what: str = "position") -> tuple[float, float, float]:
    a = np.asarray(p, dtype=float).reshape(-1)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"Expected {what} as 3 finite numbers (x, y, z) in metres, got {p!r}")
    return (float(a[0]), float(a[1]), float(a[2]))


@dataclasses.dataclass(frozen=True, repr=False)
class Pose(C.Pose):
    """Tool pose in the workspace frame: `Pose((x, y, z), quat=top_down())`.

    `position` in metres, `quat` = (w, x, y, z) rotating tool axes into W
    (normalised on construction).  Helpers: `.offset(dx, dy, dz)`,
    `.with_position(xyz)`, `.with_quat(q)`, `.matrix()`, `.approach`,
    `.closing_axis`.
    """

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _as_xyz(self.position))
        object.__setattr__(self, "quat", tuple(float(v) for v in _as_quat(self.quat)))

    def offset(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> Pose:
        """Same orientation, position shifted by (dx, dy, dz) in W."""
        x, y, z = self.position
        return Pose((x + dx, y + dy, z + dz), self.quat)

    def with_position(self, position: Sequence[float]) -> Pose:
        return Pose(tuple(position), self.quat)  # type: ignore[arg-type]

    def with_quat(self, quat: Sequence[float]) -> Pose:
        return Pose(self.position, tuple(quat))  # type: ignore[arg-type]

    def matrix(self) -> np.ndarray:
        """3x3 rotation: columns are tool x, y (closing), z (approach) in W."""
        return quat_to_matrix(self.quat)

    @property
    def approach(self) -> np.ndarray:
        """Tool +z (approach direction) in W."""
        return self.matrix()[:, 2]

    @property
    def closing_axis(self) -> np.ndarray:
        """Tool +y (finger closing axis) in W."""
        return self.matrix()[:, 1]

    def __repr__(self) -> str:
        p = ", ".join(f"{v:.3f}" for v in self.position)
        q = ", ".join(f"{v:.3f}" for v in self.quat)
        return f"Pose(position=({p}), quat=({q}))"
