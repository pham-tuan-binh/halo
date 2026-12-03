"""Kinematics-free robot backend for tests and adapter development."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import contract as C
from .geometry import quat_to_matrix, top_down
from .markers import FINGER_MARKER_RGBA

_PHYSICS_DT_S = 0.002
_CONTROL_DT_S = 0.034  # 0.002 * 17 ≈ 30 Hz, same as ABC-Sim
_REACH_M = 0.75
_GRIPPER_MAX_WIDTH_M = 0.095
_MAX_TOOL_SPEED_M_S = 0.5
_MAX_ROT_SPEED_RAD_S = 2.0
_GRIPPER_TIME_S = 0.5  # full open-to-close stroke
_GRASP_RADIUS_M = 0.03
_TOP_CAMERA_POS_M = (0.40, 0.0, 1.0)
_FOVY_RAD = math.radians(58.0)
_WRIST_CAMERA_BACK_M = 0.10
_TABLE_X_M = (0.05, 0.80)
_TABLE_Y_M = (-0.60, 0.60)
_FLOOR_Z_M = -0.75
_TOOL_MARKER_RADIUS_M = 0.025
# Tool markers in the finger-marker colours, so ``marker_position`` finds them in fake images.
_ARM_COLORS = {
    arm: tuple(int(round(255 * c)) for c in rgba[:3]) for arm, rgba in FINGER_MARKER_RGBA.items()
}


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


def _quat_angle_rad(q0: Sequence[float], q1: Sequence[float]) -> float:
    d = abs(float(np.dot(q0, q1)))
    return 2.0 * math.acos(min(1.0, d))


class FakeBackend:
    """Deterministic `RobotBackend`: tools move exactly to their targets.

    Each arm reaches a sphere of `_REACH_M` around its base at (0, ±0.3, 0.1) W,
    clipped to z >= 0 (table); anything else is `unreachable`. Closing a gripper
    within 3 cm of an object attaches it; opening drops it onto the table.
    Cameras render the table, objects (top faces) and tool markers by ray casting
    with the same intrinsics/extrinsics they report. `objects`, `physics_steps`,
    `evaluate()` and `finish()` are runner-side only.
    """

    def __init__(
        self,
        *,
        image_size: tuple[int, int] = (120, 160),
        physics_budget: int = 60_000,
        objects: Sequence[dict[str, Any]] | None = None,
        goal_region: dict[str, tuple[float, float]] | None = None,
        has_depth: bool = True,
        bases_m: dict[str, tuple[float, float, float]] | None = None,
    ):
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.physics_budget = int(physics_budget)
        self.physics_steps = 0
        self.time_s = 0.0
        self.has_depth = bool(has_depth)
        self.goal_region = goal_region
        self.bases_m = bases_m or {"left": (0.0, 0.3, 0.1), "right": (0.0, -0.3, 0.1)}
        self._home = {"left": (0.30, 0.25, 0.25), "right": (0.30, -0.25, 0.25)}
        self.poses = {arm: C.Pose(self._home[arm], top_down()) for arm in C.ARMS}
        self.grippers = {arm: 1.0 for arm in C.ARMS}
        self.objects: list[dict[str, Any]] = []
        for i, o in enumerate(objects or ()):
            size_m = float(o.get("size_m", 0.04))
            pos = o.get("position_m", (0.45, 0.0, size_m / 2))
            self.objects.append(
                {
                    "name": str(o.get("name", f"object_{i}")),
                    "position_m": tuple(float(v) for v in pos),
                    "size_m": size_m,
                    "color": tuple(int(c) for c in o.get("color", (220, 40, 40))),
                    "held_by": None,
                }
            )
        self._finished = False
        self.execute_calls = 0

    # -- runner-side helpers ------------------------------------------- #
    def finish(self) -> None:
        """Mark the episode over; later `execute` calls return `episode_over`."""
        self._finished = True

    @property
    def physics_steps_remaining(self) -> int:
        return max(0, self.physics_budget - self.physics_steps)

    def evaluate(self) -> dict[str, Any]:
        """Toy score: success when the first object rests inside `goal_region`."""
        if not self.objects or self.goal_region is None:
            return {"task_reward": 0.0, "task_success": False}
        x, y, _ = self.objects[0]["position_m"]
        (x0, x1), (y0, y1) = self.goal_region["x"], self.goal_region["y"]
        ok = bool(x0 <= x <= x1 and y0 <= y <= y1 and self.objects[0]["held_by"] is None)
        return {"task_reward": float(ok), "task_success": ok}

    # -- contract ------------------------------------------------------ #
    def info(self) -> C.BackendInfo:
        return C.BackendInfo(
            name="fake/kinematic",
            cameras=("top", "left_wrist", "right_wrist"),
            image_size=self.image_size,
            has_depth=self.has_depth,
            physics_dt_s=_PHYSICS_DT_S,
            control_dt_s=_CONTROL_DT_S,
            workspace_bounds={"x": (0.05, 0.75), "y": (-0.6, 0.6), "z": (0.0, 0.6)},
            max_tool_speed_m_s=_MAX_TOOL_SPEED_M_S,
            gripper_max_width_m=_GRIPPER_MAX_WIDTH_M,
            notes=(
                "Fake kinematic robot: arm bases at (0, +/-0.3, 0.1); reach 0.75 m; "
                "top camera 1 m above the table looking straight down (image up = +x)."
            ),
        )

    def _arm_state(self, arm: str) -> C.ArmState:
        p = self.poses[arm]
        joints = tuple(float(v) for v in (*p.position, *p.quat[1:]))
        return C.ArmState(p, self.grippers[arm], joints, self.grippers[arm] * _GRIPPER_MAX_WIDTH_M)

    def get_state(self) -> C.RobotState:
        return C.RobotState(
            self._arm_state("left"), self._arm_state("right"), self.time_s, self.physics_steps
        )

    def home_waypoint(self) -> C.Waypoint:
        return C.Waypoint(
            left=C.ArmTarget(C.Pose(self._home["left"], top_down()), 1.0),
            right=C.ArmTarget(C.Pose(self._home["right"], top_down()), 1.0),
        )

    def _residual_m(self, arm: str, position: Sequence[float]) -> float:
        p = np.asarray(position, dtype=float)
        if p[2] < 0.0:
            return float(-p[2])
        return max(0.0, float(np.linalg.norm(p - np.asarray(self.bases_m[arm]))) - _REACH_M)

    def _unreachable(self, waypoints: Sequence[C.Waypoint]) -> C.MotionResult | None:
        """The ``unreachable`` result for the first target outside reach, else None."""
        for i, wp in enumerate(waypoints):
            for arm in C.ARMS:
                t = getattr(wp, arm)
                if t is None or t.pose is None:
                    continue
                res = self._residual_m(arm, t.pose.position)
                if res > 1e-9:
                    pos = ", ".join(f"{v:.3f}" for v in t.pose.position)
                    msg = (
                        f"Waypoint {i}: {arm} arm target ({pos}) is unreachable "
                        f"(outside reach by {res:.3f} m)."
                    )
                    failure = {
                        "waypoint": i,
                        "arm": arm,
                        "residual_m": res,
                        "target_position_m": list(t.pose.position),
                    }
                    return self._result("unreachable", msg, 0, 0.0, 0, failure)
        return None

    def check(self, waypoints: Sequence[C.Waypoint]) -> C.MotionResult:
        """Validate ``waypoints`` as ``execute`` would, without moving."""
        return self._unreachable(waypoints) or self._result("ok", "Reachable.", 0, 0.0, 0)

    def execute(self, waypoints: Sequence[C.Waypoint]) -> C.MotionResult:
        self.execute_calls += 1
        if self._finished:
            return self._result("episode_over", "Episode is over; nothing was executed.", 0, 0.0, 0)
        if self.physics_steps >= self.physics_budget:
            return self._result(
                "budget_exhausted",
                "Physics budget already exhausted; nothing was executed.",
                0,
                0.0,
                0,
            )
        # All waypoints are validated before anything moves, as the contract requires.
        unreachable = self._unreachable(waypoints)
        if unreachable is not None:
            return unreachable
        total_steps = 0
        total_s = 0.0
        for i, wp in enumerate(waypoints):
            duration_s = self._min_duration_s(wp)
            if wp.duration_s is not None:
                duration_s = max(duration_s, float(wp.duration_s))
            steps = max(1, int(round(duration_s / _PHYSICS_DT_S)))
            remaining = self.physics_budget - self.physics_steps
            frac = 1.0 if steps <= remaining else remaining / steps
            steps = min(steps, remaining)
            self._apply(wp, frac)
            self.physics_steps += steps
            self.time_s += steps * _PHYSICS_DT_S
            total_steps += steps
            total_s += steps * _PHYSICS_DT_S
            if frac < 1.0:
                return self._result(
                    "budget_exhausted",
                    f"Physics budget exhausted during waypoint {i}; motion stopped.",
                    total_steps,
                    total_s,
                    i,
                )
        return self._result("ok", "", total_steps, total_s, len(waypoints))

    def _min_duration_s(self, wp: C.Waypoint) -> float:
        t = 0.05
        for arm in C.ARMS:
            tgt = getattr(wp, arm)
            if tgt is None:
                continue
            if tgt.pose is not None:
                cur = self.poses[arm]
                dist_m = float(np.linalg.norm(np.subtract(tgt.pose.position, cur.position)))
                ang_rad = _quat_angle_rad(tgt.pose.quat, cur.quat)
                t = max(t, dist_m / _MAX_TOOL_SPEED_M_S, ang_rad / _MAX_ROT_SPEED_RAD_S)
            if tgt.gripper is not None:
                t = max(t, abs(tgt.gripper - self.grippers[arm]) * _GRIPPER_TIME_S)
        return t

    def _apply(self, wp: C.Waypoint, frac: float) -> None:
        for arm in C.ARMS:
            tgt = getattr(wp, arm)
            if tgt is None:
                continue
            if tgt.pose is not None:
                cur = self.poses[arm]
                p = np.asarray(cur.position) + frac * (
                    np.asarray(tgt.pose.position) - np.asarray(cur.position)
                )
                q = _slerp(np.asarray(cur.quat, float), np.asarray(tgt.pose.quat, float), frac)
                self.poses[arm] = C.Pose(tuple(float(v) for v in p), tuple(float(v) for v in q))
            if tgt.gripper is not None:
                g = self.grippers[arm] + frac * (tgt.gripper - self.grippers[arm])
                self.grippers[arm] = float(g)
        self._update_objects()

    def _update_objects(self) -> None:
        for arm in C.ARMS:
            tool = np.asarray(self.poses[arm].position)
            closed = self.grippers[arm] < 0.5
            for o in self.objects:
                if o["held_by"] == arm and not closed:
                    # Released objects fall straight down and rest on the table.
                    x, y, _ = o["position_m"]
                    o["position_m"] = (x, y, o["size_m"] / 2)
                    o["held_by"] = None
                elif o["held_by"] is None and closed:
                    if np.linalg.norm(tool - np.asarray(o["position_m"])) <= _GRASP_RADIUS_M:
                        o["held_by"] = arm
                if o["held_by"] == arm:
                    o["position_m"] = tuple(float(v) for v in tool)

    def _result(
        self,
        status: str,
        message: str,
        steps: int,
        duration_s: float,
        completed: int,
        failure: dict[str, Any] | None = None,
    ) -> C.MotionResult:
        zero = {"pos_m": 0.0, "rot_rad": 0.0}
        return C.MotionResult(
            status=status,  # type: ignore[arg-type]
            message=message,
            physics_steps=int(steps),
            duration_s=float(duration_s),
            waypoints_completed=int(completed),
            state=self.get_state(),
            tracking_error={arm: dict(zero) for arm in C.ARMS},
            failure=failure,
        )

    # -- cameras ------------------------------------------------------- #
    def _intrinsics(self) -> tuple[float, float, float, float]:
        h_px, w_px = self.image_size
        f_px = (h_px / 2) / math.tan(_FOVY_RAD / 2)
        return (f_px, f_px, (w_px - 1) / 2, (h_px - 1) / 2)

    def camera_pose(self, camera: str) -> np.ndarray:
        """Return the 4x4 camera-to-workspace transform (OpenCV camera axes)."""
        T = np.eye(4)
        if camera == "top":
            # Image up = W +x and image right = W -y, as seen from behind the robot.
            T[:3, :3] = np.column_stack([(0, -1, 0), (-1, 0, 0), (0, 0, -1)])
            T[:3, 3] = _TOP_CAMERA_POS_M
            return T
        arm = {"left_wrist": "left", "right_wrist": "right"}.get(camera)
        if arm is None:
            raise ValueError(f"Expected camera in {self.info().cameras!r}, got {camera!r}")
        pose = self.poses[arm]
        R = quat_to_matrix(pose.quat)
        T[:3, :3] = R  # camera x, y, z = tool x, y, z: looks along the approach axis
        T[:3, 3] = np.asarray(pose.position) - _WRIST_CAMERA_BACK_M * R[:, 2]
        return T

    def render(self, camera: str, depth: bool = False) -> C.CameraFrame:
        T = self.camera_pose(camera)
        h_px, w_px = self.image_size
        fx, fy, cx, cy = self._intrinsics()
        v, u = np.mgrid[0:h_px, 0:w_px].astype(float)
        d = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1) @ T[:3, :3].T
        o = T[:3, 3]
        rgb = np.zeros((h_px, w_px, 3), np.uint8)
        rgb[:] = (35, 35, 40)
        zbuf = np.full((h_px, w_px), np.inf)

        def plane(z_m: float) -> tuple[np.ndarray, np.ndarray]:
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (z_m - o[2]) / d[..., 2]
            s = np.where(s > 0, s, np.inf)
            return s, o + d * np.where(np.isfinite(s), s, 0)[..., None]

        def paint(mask: np.ndarray, s: np.ndarray, color: tuple[int, int, int]) -> None:
            m = mask & (s < zbuf)
            rgb[m] = color
            zbuf[m] = s[m]

        s, p = plane(_FLOOR_Z_M)
        paint(np.isfinite(s), s, (35, 35, 40))
        s, p = plane(0.0)
        on_table = (p[..., 0] >= _TABLE_X_M[0]) & (p[..., 0] <= _TABLE_X_M[1])
        on_table &= (p[..., 1] >= _TABLE_Y_M[0]) & (p[..., 1] <= _TABLE_Y_M[1])
        paint(on_table & np.isfinite(s), s, (170, 160, 140))
        for o_ in self.objects:
            x, y, z = o_["position_m"]
            half_m = o_["size_m"] / 2
            s, p = plane(z + half_m)
            m = (np.abs(p[..., 0] - x) <= half_m) & (np.abs(p[..., 1] - y) <= half_m)
            paint(m & np.isfinite(s), s, o_["color"])
        own = {"left_wrist": "left", "right_wrist": "right"}.get(camera)
        for arm in C.ARMS:
            if arm == own:
                continue
            x, y, z = self.poses[arm].position
            s, p = plane(z)
            m = (p[..., 0] - x) ** 2 + (p[..., 1] - y) ** 2 <= _TOOL_MARKER_RADIUS_M**2
            paint(m & np.isfinite(s), s, _ARM_COLORS[arm])
        depth_img = None
        if depth and self.has_depth:
            depth_img = np.where(np.isfinite(zbuf), zbuf, 0.0).astype(np.float32)
        return C.CameraFrame(
            camera=camera,
            rgb=rgb,
            time_s=self.time_s,
            intrinsics=self._intrinsics(),
            cam_to_workspace=T,
            depth=depth_img,
        )
