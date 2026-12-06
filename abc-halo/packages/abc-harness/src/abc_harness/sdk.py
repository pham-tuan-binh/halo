"""Model-facing robot SDK available inside a cell."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from . import contract as C
from .description import SDK_DESCRIPTION, describe_sdk
from .drawing import _to_rgb_uint8, annotate
from .frame import CameraImage, DepthCameraImage, Frame
from .geometry import (
    Pose,
    _as_xyz,
    quat_conjugate,
    quat_from_axes,
    quat_from_matrix,
    quat_multiply,
    quat_to_matrix,
    rotate,
    rpy,
    top_down,
)
from .markers import marker_position
from .orientation import AUTO_ORIENTATIONS
from .profiles import PROFILES, get_profile

__all__ = [
    "SDKError",
    "UnreachableError",
    "BudgetExhausted",
    "EpisodeOver",
    "RemoteRefusal",
    "Pose",
    "Frame",
    "CameraImage",
    "DepthCameraImage",
    "Robot",
    "MinimalRobot",
    "DepthRobot",
    "MinimalRobotV2",
    "MinimalRobotV3",
    "IKSolution",
    "top_down",
    "rpy",
    "quat_from_axes",
    "quat_multiply",
    "quat_conjugate",
    "quat_to_matrix",
    "quat_from_matrix",
    "rotate",
    "annotate",
    "marker_position",
    "CellContext",
    "build_namespace",
    "SDK_DESCRIPTION",
    "describe_sdk",
    "SDK_NAMES",
]


class SDKError(Exception):
    """Base class of robot SDK errors raised inside a cell."""


class UnreachableError(SDKError):
    """A motion target had no IK solution or violated limits; nothing in that call moved.

    `.result` is the `MotionResult` and `.failure` its failure dict.
    """

    def __init__(self, result: C.MotionResult):
        self.result = result
        self.failure = result.failure
        msg = result.message or "target unreachable"
        if result.failure:
            details = ", ".join(f"{k}={_short(v)}" for k, v in result.failure.items())
            msg = f"{msg} [{details}]"
        super().__init__(msg + " Nothing in this motion call was executed.")


class BudgetExhausted(SDKError):
    """The episode's physics-step budget ran out.

    `.result` is the `MotionResult` of the call that hit it, or None when the
    budget was already exhausted and nothing was executed.
    """

    def __init__(self, message: str, result: C.MotionResult | None = None):
        self.result = result
        super().__init__(message)


class EpisodeOver(SDKError):
    """The episode is over (`done()` was called or the environment ended it); no motion is possible."""


class RemoteRefusal(Exception):
    """A refusal from the parent, converted by `Robot` into one of the exceptions above."""

    def __init__(self, kind: str, message: str):
        self.kind = kind
        self.message = message
        super().__init__(f"{kind}: {message}")


def _short(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)) and all(isinstance(x, (int, float)) for x in v):
        return "(" + ", ".join(f"{float(x):.3f}" for x in v) + ")"
    s = repr(v)
    return s if len(s) < 120 else s[:117] + "..."


def _pose_from_dict(d: dict) -> Pose:
    return Pose(tuple(d["position"]), tuple(d["quat"]))  # type: ignore[arg-type]


def _arm_from_dict(d: dict) -> C.ArmState:
    return C.ArmState(
        _pose_from_dict(d["pose"]),
        float(d["gripper"]),
        tuple(float(v) for v in d["joints"]),
        float(d.get("gripper_width_m", 0.0)),
    )


def _state_from_dict(d: dict) -> C.RobotState:
    return C.RobotState(
        _arm_from_dict(d["left"]),
        _arm_from_dict(d["right"]),
        float(d["time_s"]),
        int(d.get("physics_steps", 0)),
    )


def _motion_from_dict(d: dict) -> C.MotionResult:
    r = C.MotionResult.from_dict(d)
    r.state = _state_from_dict(d["state"])
    return r


class CellContext:
    """Per-interpreter state behind `show()`: the cell's images and its output writer."""

    def __init__(self, max_images: int, write: Callable[[str], Any]):
        self.max_images = int(max_images)
        self.write = write
        self.images: list[dict] = []
        self.dropped = 0

    def begin(self, write: Callable[[str], Any]) -> None:
        self.images = []
        self.dropped = 0
        self.write = write


_WAYPOINT_KEYS = ("left", "right", "left_gripper", "right_gripper", "duration", "duration_s")


class _RobotBase:
    """State and motion calls shared by every profile's `robot`."""

    __slots__ = ("_transport", "_info")

    def __init__(self, transport: Any):
        self._transport = transport
        self._info: dict | None = None

    # -- transport --------------------------------------------------------- #
    def _call(self, op: str, **args: Any) -> Any:
        try:
            return self._transport.call(op, args)
        except RemoteRefusal as r:
            if r.kind == "episode_over":
                raise EpisodeOver(r.message) from None
            if r.kind == "budget_exhausted":
                raise BudgetExhausted(r.message) from None
            if r.kind == "value_error":
                raise ValueError(r.message) from None
            raise RuntimeError(r.message) from None

    # -- sensing ----------------------------------------------------------- #
    def state(self) -> C.RobotState:
        """Measured `RobotState`: per arm `.pose`, `.gripper`, `.gripper_width_m`, `.joints`."""
        return _state_from_dict(self._call("state"))

    # -- motion ------------------------------------------------------------ #
    def _resolve_target(
        self, value: Any, arm: str, prev_quat: dict, state_cache: list
    ) -> dict | None:
        if value is None:
            return None
        if isinstance(value, C.Pose):
            pose = value if isinstance(value, Pose) else Pose(value.position, value.quat)
        elif isinstance(value, dict) and "position" in value:
            pose = Pose(
                tuple(value["position"]),
                tuple(value.get("quat") or self._current_quat(arm, prev_quat, state_cache)),
            )
        else:
            pose = Pose(
                _as_xyz(value, f"{arm} target"), self._current_quat(arm, prev_quat, state_cache)
            )
        prev_quat[arm] = pose.quat
        return pose.to_dict()

    def _current_quat(self, arm: str, prev_quat: dict, state_cache: list) -> tuple:
        if arm in prev_quat:
            return prev_quat[arm]
        if not state_cache:
            state_cache.append(self.state())
        return state_cache[0].arm(arm).pose.quat

    @staticmethod
    def _gripper(value: Any, arm: str) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError(
                f"Expected {arm}_gripper as a number in [0, 1] (0 closed, 1 open), got {value!r}"
            )
        g = float(value)
        if not (0.0 <= g <= 1.0) or not math.isfinite(g):
            raise ValueError(f"Expected {arm}_gripper in [0, 1] (0 closed, 1 open), got {value!r}")
        return g

    @staticmethod
    def _duration(value: Any) -> float | None:
        if value is None:
            return None
        d = float(value)
        if not math.isfinite(d) or d <= 0:
            raise ValueError(f"Expected duration as positive seconds or None, got {value!r}")
        return d

    def _build(self, waypoints: Sequence[Any]) -> list[dict]:
        prev_quat: dict = {}
        state_cache: list = []
        out = []
        for i, wp in enumerate(waypoints):
            if isinstance(wp, C.Waypoint):
                wp = {
                    "left": None if wp.left is None else wp.left.pose,
                    "left_gripper": None if wp.left is None else wp.left.gripper,
                    "right": None if wp.right is None else wp.right.pose,
                    "right_gripper": None if wp.right is None else wp.right.gripper,
                    "duration": wp.duration_s,
                }
            if not isinstance(wp, dict):
                raise TypeError(
                    f"Expected waypoint {i} as a dict with keys {list(_WAYPOINT_KEYS[:5])}, got {type(wp).__name__}"
                )
            bad = [k for k in wp if k not in _WAYPOINT_KEYS]
            if bad:
                raise ValueError(
                    f"Expected waypoint {i} keys in {list(_WAYPOINT_KEYS[:5])}, got unknown {bad}"
                )
            dur = wp.get("duration", wp.get("duration_s"))
            entry: dict = {"duration_s": self._duration(dur)}
            for arm in C.ARMS:
                pose = self._resolve_target(wp.get(arm), arm, prev_quat, state_cache)
                g = self._gripper(wp.get(f"{arm}_gripper"), arm)
                entry[arm] = None if pose is None and g is None else {"pose": pose, "gripper": g}
            out.append(entry)
        if not out:
            raise ValueError("Expected at least one waypoint, got an empty list")
        return out

    def _execute(self, op: str, **args: Any) -> C.MotionResult:
        r = _motion_from_dict(self._call(op, **args))
        if r.status == "unreachable":
            raise UnreachableError(r)
        if r.status == "budget_exhausted":
            raise BudgetExhausted(r.message or "physics budget exhausted", r)
        if r.status == "episode_over":
            raise EpisodeOver(r.message or "episode is over")
        return r

    def move_waypoints(self, waypoints: Sequence[Any]) -> C.MotionResult:
        """Execute timed bimanual waypoints (dicts keyed like `move`'s arguments) as one motion."""
        return self._execute("execute", waypoints=self._build(list(waypoints)))

    def move(
        self,
        left: Any = None,
        right: Any = None,
        left_gripper: float | None = None,
        right_gripper: float | None = None,
        duration: float | None = None,
    ) -> C.MotionResult:
        """Move one or both arms (and grippers) to targets, arriving together."""
        return self.move_waypoints(
            [
                {
                    "left": left,
                    "right": right,
                    "left_gripper": left_gripper,
                    "right_gripper": right_gripper,
                    "duration": duration,
                }
            ]
        )

    def gripper(
        self,
        left: float | None = None,
        right: float | None = None,
        duration: float | None = None,
    ) -> C.MotionResult:
        """Set gripper opening(s) without moving the arms (0 closed .. 1 open)."""
        if left is None and right is None:
            raise ValueError("Expected gripper(left=...) and/or gripper(right=...), got neither")
        return self.move(left_gripper=left, right_gripper=right, duration=duration)

    def wait(self, seconds: float) -> C.MotionResult:
        """Hold the current targets for `seconds` of simulated time."""
        return self.move_waypoints([{"duration": seconds}])

    def home(self) -> C.MotionResult:
        """Return both arms to the reset pose with grippers open."""
        return self._execute("home")


class Robot(_RobotBase):
    """`robot` inside a cell of the ``full`` profile; `SDK_DESCRIPTION` is its user guide."""

    __slots__ = ()

    def info(self) -> dict:
        """Static robot description: cameras, image size, workspace bounds, speeds."""
        if self._info is None:
            self._info = self._call("info")
        return dict(self._info)

    def look(self, camera: str = "top", depth: bool = False) -> Frame:
        """Capture a camera image (no physics time passes)."""
        d = self._call("look", camera=str(camera), depth=bool(depth))
        return Frame(
            d["camera"],
            d["rgb"],
            d["intrinsics"],
            d["cam_to_workspace"],
            d.get("depth"),
            d.get("time_s", 0.0),
        )

    def __repr__(self) -> str:
        return "<robot: state(), look(camera, depth), move(...), move_waypoints([...]), gripper(...), wait(s), home(), info()>"


class MinimalRobot(_RobotBase):
    """`robot` of the ``minimal`` profile: RGB images without calibration, no `info()`."""

    __slots__ = ()

    def look(self, camera: str = "top") -> CameraImage:
        """Capture an RGB image (no physics time passes)."""
        d = self._call("look", camera=str(camera), depth=False)
        return CameraImage(d["camera"], d["rgb"], d.get("time_s", 0.0))

    def __repr__(self) -> str:
        return "<robot: state(), look(camera), move(...), move_waypoints([...]), gripper(...), wait(s), home()>"


class DepthRobot(MinimalRobot):
    """`robot` of the ``minimal_depth`` profile: ``minimal`` plus an estimated depth map."""

    __slots__ = ()

    def look(self, camera: str = "top", depth: bool = False) -> DepthCameraImage:
        """Capture an RGB image and, with `depth=True`, its estimated depth (no physics time passes)."""
        d = self._call("look", camera=str(camera), depth=bool(depth))
        return DepthCameraImage(d["camera"], d["rgb"], d.get("depth"), d.get("time_s", 0.0))

    def __repr__(self) -> str:
        return "<robot: state(), look(camera, depth), move(...), move_waypoints([...]), gripper(...), wait(s), home()>"


class MinimalRobotV2(MinimalRobot):
    """`robot` of the ``minimal_v2`` profile: a position-only target lets the robot pick the
    orientation, and `reachable` plans without moving."""

    __slots__ = ()

    def _resolve_target(
        self, value: Any, arm: str, prev_quat: dict, state_cache: list
    ) -> dict | None:
        if value is None or isinstance(value, C.Pose):
            return super()._resolve_target(value, arm, prev_quat, state_cache)
        if isinstance(value, dict) and "position" in value:
            quat = value.get("quat")
            position = _as_xyz(value["position"], f"{arm} target")
        else:
            quat, position = None, _as_xyz(value, f"{arm} target")
        if quat is not None:
            return super()._resolve_target(value, arm, prev_quat, state_cache)
        # The parent picks the orientation; a later position-only waypoint picks its own.
        prev_quat.pop(arm, None)
        return {"position": list(position), "quat": None}

    def reachable(self, arm: str, position: Any, quat: Any = None) -> bool:
        """Whether `arm` can move to `position` (with `quat`, or any orientation it would
        choose itself); plans only, no time passes and nothing moves."""
        xyz = _as_xyz(position, f"{arm} position")
        q = None if quat is None else [float(v) for v in Pose(xyz, tuple(quat)).quat]
        out = self._call("check", arm=str(arm), position=list(xyz), quat=q)
        return bool(out["reachable"])

    def __repr__(self) -> str:
        return "<robot: state(), look(camera), move(...), move_waypoints([...]), gripper(...), wait(s), home(), reachable(arm, position)>"


#: Failure details an `IKSolution` reads as None when the planner did not report them.
_IK_DETAILS = frozenset(
    {"nearest_reachable_position", "joints_at_limit", "position_error_m", "orientation_error_deg"}
)


class IKSolution:
    """`robot.ik`'s answer. `.ok`; `.joints` (6 angles, rad) and `.quat` (the orientation used)
    when ok; `.reason` ("out_of_reach", "orientation_unreachable", "joint_limit", "below_table",
    "no_orientation") and `.message` when not, plus `.nearest_reachable_position` when known."""

    __slots__ = ("ok", "joints", "quat", "reason", "message", "details")

    def __init__(self, d: dict):
        self.ok = bool(d.get("ok"))
        self.joints = None if d.get("joints") is None else tuple(float(v) for v in d["joints"])
        self.quat = None if d.get("quat") is None else tuple(float(v) for v in d["quat"])
        self.reason = d.get("reason")
        self.message = str(d.get("message") or "")
        self.details = {
            k: v for k, v in d.items() if k not in ("ok", "joints", "quat", "reason", "message")
        }

    def __getattr__(self, name: str) -> Any:
        details = object.__getattribute__(self, "details")
        if name in details or name in _IK_DETAILS:
            return details.get(name)
        raise AttributeError(name)

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        if self.ok:
            return f"IKSolution(ok, joints={_short(list(self.joints))})"
        return f"IKSolution(not ok, reason={self.reason!r}: {self.message})"


class MinimalRobotV3(MinimalRobotV2):
    """`robot` of the ``minimal_v3_unaided`` profile: ``minimal_v2_unaided`` plus the robot's own
    kinematics (plan only) and joint-space moves."""

    __slots__ = ()

    def ik(self, arm: str, position: Any, quat: Any = None) -> IKSolution:
        """Joint angles that put `arm`'s grasp point at `position` (with `quat`, or the
        orientation the robot would choose itself); plans only, nothing moves."""
        xyz = _as_xyz(position, f"{arm} position")
        q = None if quat is None else [float(v) for v in Pose(xyz, tuple(quat)).quat]
        return IKSolution(self._call("ik", arm=str(arm), position=list(xyz), quat=q))

    def fk(self, arm: str, joints: Any) -> Pose:
        """The grasp-point Pose of `arm` at `joints` (6 angles, rad); nothing moves."""
        d = self._call("fk", arm=str(arm), joints=[float(v) for v in joints])
        return Pose(tuple(d["position"]), tuple(d["quat"]))

    def joint_limits(self, arm: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """(lower, upper) joint angles (rad) `arm` can be commanded to."""
        d = self._call("limits", arm=str(arm))
        return tuple(d["lower"]), tuple(d["upper"])

    def quality(self, arm: str, joints: Any = None) -> dict:
        """How well-conditioned `joints` (default: the current ones) are: "manipulability"
        (m^3, 0 at a singular pose), "min_singular_value" (m/rad), "limit_margin_rad" and
        "closest_limit_joint"."""
        q = self.state().arm(arm).joints if joints is None else joints
        return dict(self._call("quality", arm=str(arm), joints=[float(v) for v in q]))

    def orientations(self, arm: str, position: Any) -> list[str]:
        """Names of the orientations `move` can choose from ("down", "down_yaw180", "down_yaw90",
        "down_yaw-90", "tilt30", "tilt45", "tilt60", "forward") that reach `position`."""
        return [name for name, quat in AUTO_ORIENTATIONS if self.ik(arm, position, quat).ok]

    def move_joints(
        self, arm: str, joints: Any, gripper: float | None = None, duration: float | None = None
    ) -> C.MotionResult:
        """Move `arm` straight in joint space to `joints` (6 angles, rad); the other arm holds."""
        return self._execute(
            "move_joints",
            arm=str(arm),
            joints=[float(v) for v in joints],
            gripper=self._gripper(gripper, arm),
            duration=self._duration(duration),
        )

    def __repr__(self) -> str:
        return (
            "<robot: state(), look(camera), move(...), move_waypoints([...]), gripper(...), wait(s), "
            "home(), reachable(arm, position), ik(arm, position, quat=None), fk(arm, joints), "
            "joint_limits(arm), quality(arm, joints=None), orientations(arm, position), "
            "move_joints(arm, joints)>"
        )


# Namespace construction (one per interpreter)
#: Names placed in every cell namespace of the ``full`` profile.
SDK_NAMES = PROFILES["full"].names


def build_namespace(transport: Any, ctx: CellContext, profile: str = "full") -> dict:
    """Fresh globals for one interpreter, restricted to ``profile``'s names; `show` and
    `done` close over its own state."""
    spec = get_profile(profile)
    if spec.calibrated_cameras:
        robot: _RobotBase = Robot(transport)
    elif spec.depth == "provider":
        robot = DepthRobot(transport)
    elif spec.kinematics:
        robot = MinimalRobotV3(transport)
    elif spec.auto_orientation:
        robot = MinimalRobotV2(transport)
    else:
        robot = MinimalRobot(transport)

    def show(image: Any, label: str = "") -> None:
        """Attach an image (Frame, HxWx3 array or HxW array) to this cell's result."""
        if len(ctx.images) >= ctx.max_images:
            ctx.dropped += 1
            ctx.write(
                f"[show] limit of {ctx.max_images} images per cell reached; image {label!r} was dropped\n"
            )
            return None
        if isinstance(image, (Frame, CameraImage)):
            arr = image.rgb
            camera, time_s, meta = image.camera, image.time_s, image.meta()
        else:
            arr = image
            camera, time_s, meta = "image", 0.0, {}
        arr = _to_rgb_uint8(arr)
        if arr.shape[0] > 2048 or arr.shape[1] > 2048:
            raise ValueError(f"Expected an image of at most 2048x2048 px, got {arr.shape}")
        ctx.images.append(
            {
                "camera": camera,
                "label": str(label)[:200],
                "time_s": float(time_s),
                "array": np.ascontiguousarray(arr),
                "meta": meta,
            }
        )
        return None

    def done(message: str = "") -> None:
        """Declare the task finished; the episode ends after this cell."""
        transport.call("done", {"message": str(message)[:2000]})
        return None

    namespace = {
        "robot": robot,
        "show": show,
        "annotate": annotate,
        "done": done,
        "marker_position": marker_position,
        "Pose": Pose,
        "Frame": Frame,
        "top_down": top_down,
        "rpy": rpy,
        "quat_from_axes": quat_from_axes,
        "quat_multiply": quat_multiply,
        "quat_conjugate": quat_conjugate,
        "quat_to_matrix": quat_to_matrix,
        "quat_from_matrix": quat_from_matrix,
        "rotate": rotate,
        "UnreachableError": UnreachableError,
        "BudgetExhausted": BudgetExhausted,
        "EpisodeOver": EpisodeOver,
        "SDKError": SDKError,
        "np": np,
        "math": math,
    }
    return {name: namespace[name] for name in spec.names}


# Tracebacks shown to the model print bare class names for builtins-module classes.
for _cls in (SDKError, UnreachableError, BudgetExhausted, EpisodeOver):
    _cls.__module__ = "builtins"
