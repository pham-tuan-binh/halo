"""Backend contract and platform-neutral episode records.

This module is the single shared interface between

* ``abc_harness`` (model-facing SDK + per-episode interpreter runtime), and
* any backend / episode environment (``abc_rl`` for ABC-Sim, a fake backend in
  tests, a real robot or another simulator later).

Rules for this file
-------------------
* stdlib + numpy only.  No simulator, model-provider, or trainer imports.
* Every record has ``to_dict()`` producing JSON-serializable data (images are
  never inlined: they are referenced through :class:`ImageRef`).
* Changing a field here is an interface change: announce it in
  ``docs/COORDINATION.md`` first.

Conventions (the backend MUST implement and document exactly these)
------------------------------------------------------------------
Workspace frame ``W``
    Right-handed, metres.  ``+x`` points forward (away from the robot bases,
    across the table), ``+y`` points to the robot's left (the *left* arm sits at
    ``+y``), ``+z`` points up.  ``z = 0`` is the table surface.  ``x = 0`` is the
    line through the two arm bases, ``y = 0`` is midway between them.

Tool frame ``T`` (one per arm)
    Origin at the grasp point, centred between the finger pads.  ``+z`` is the approach
    direction (out of the palm, through the fingertips).  ``+y`` is the finger
    closing axis.  ``+x`` completes the right-handed frame.

Pose
    ``position`` = tool origin in ``W`` (metres).  ``quat`` = unit quaternion
    ``(w, x, y, z)`` rotating tool axes into ``W``.

Gripper
    Scalar in ``[0, 1]``: ``0.0`` fully closed, ``1.0`` fully open.

Time / budget
    Motion is accounted in *physics steps* of the backend.  ``BackendInfo``
    states ``physics_dt_s`` and ``control_dt_s``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

ARMS: tuple[str, str] = ("left", "right")
ArmName = Literal["left", "right"]

CONTRACT_VERSION = "0.1.0"


# --------------------------------------------------------------------------- #
# Geometry / robot state
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Pose:
    """Tool pose in the workspace frame.  See module docstring."""

    position: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # w, x, y, z

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": [float(v) for v in self.position],
            "quat": [float(v) for v in self.quat],
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Pose:
        return Pose(tuple(float(v) for v in d["position"]), tuple(float(v) for v in d["quat"]))  # type: ignore[arg-type]


@dataclass(frozen=True)
class ArmState:
    pose: Pose  # measured tool pose in W
    gripper: float  # measured opening, 0 closed .. 1 open
    joints: tuple[float, ...]  # 6 joint angles, rad
    gripper_width_m: float = 0.0  # measured gap between the finger pads, metres

    def to_dict(self) -> dict[str, Any]:
        return {
            "pose": self.pose.to_dict(),
            "gripper": float(self.gripper),
            "joints": [float(v) for v in self.joints],
            "gripper_width_m": float(self.gripper_width_m),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ArmState:
        return ArmState(
            Pose.from_dict(d["pose"]),
            float(d["gripper"]),
            tuple(d["joints"]),
            float(d.get("gripper_width_m", 0.0)),
        )


@dataclass(frozen=True)
class RobotState:
    left: ArmState
    right: ArmState
    time_s: float  # backend (simulated) time since reset
    physics_steps: int = 0  # physics steps consumed since reset

    def arm(self, name: str) -> ArmState:
        if name not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {name!r}")
        return getattr(self, name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            "time_s": float(self.time_s),
            "physics_steps": int(self.physics_steps),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> RobotState:
        return RobotState(
            ArmState.from_dict(d["left"]),
            ArmState.from_dict(d["right"]),
            float(d["time_s"]),
            int(d.get("physics_steps", 0)),
        )


# --------------------------------------------------------------------------- #
# Motion
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ArmTarget:
    """Target for one arm at the end of a waypoint.  ``None`` = hold current."""

    pose: Pose | None = None
    gripper: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"pose": None if self.pose is None else self.pose.to_dict(), "gripper": self.gripper}

    @staticmethod
    def from_dict(d: dict[str, Any] | None) -> ArmTarget | None:
        if d is None:
            return None
        pose = d.get("pose")
        return ArmTarget(None if pose is None else Pose.from_dict(pose), d.get("gripper"))


@dataclass(frozen=True)
class Waypoint:
    """One timed, synchronized bimanual waypoint.

    Both arms (and both grippers) reach their targets at the same instant,
    ``duration_s`` after the previous waypoint.  ``duration_s=None`` lets the
    backend choose the shortest duration that respects its speed limits.  A
    requested duration that is too short is stretched by the backend and the
    actual duration is reported in :class:`MotionResult`.
    """

    left: ArmTarget | None = None
    right: ArmTarget | None = None
    duration_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "left": None if self.left is None else self.left.to_dict(),
            "right": None if self.right is None else self.right.to_dict(),
            "duration_s": self.duration_s,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Waypoint:
        return Waypoint(
            ArmTarget.from_dict(d.get("left")),
            ArmTarget.from_dict(d.get("right")),
            d.get("duration_s"),
        )


#: ``ok``                motion fully executed.
#: ``unreachable``       at least one waypoint has no IK solution / violates
#:                       limits.  NOTHING in this call was executed.
#: ``budget_exhausted``  the episode physics budget ran out mid-motion.
#: ``episode_over``      the episode was already terminated/truncated.
MotionStatus = Literal["ok", "unreachable", "budget_exhausted", "episode_over"]


@dataclass
class MotionResult:
    status: MotionStatus
    message: str  # human/model readable, no privileged information
    physics_steps: int  # physics steps actually executed by this call
    duration_s: float  # simulated seconds actually executed
    waypoints_completed: int
    state: RobotState  # measured state after the call
    #: per arm: distance between commanded and measured tool pose at the end.
    #: Large values mean the arm was blocked (contact) or still moving.
    tracking_error: dict[str, dict[str, float]] = field(
        default_factory=dict
    )  # {arm: {"pos_m":, "rot_rad":}}
    #: for ``unreachable``: index of the offending waypoint, arm, and residual.
    failure: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "message": self.message,
            "physics_steps": int(self.physics_steps),
            "duration_s": float(self.duration_s),
            "waypoints_completed": int(self.waypoints_completed),
            "state": self.state.to_dict(),
            "tracking_error": self.tracking_error,
            "failure": self.failure,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> MotionResult:
        return MotionResult(
            status=d["status"],
            message=d["message"],
            physics_steps=int(d["physics_steps"]),
            duration_s=float(d["duration_s"]),
            waypoints_completed=int(d["waypoints_completed"]),
            state=RobotState.from_dict(d["state"]),
            tracking_error=d.get("tracking_error") or {},
            failure=d.get("failure"),
        )


# --------------------------------------------------------------------------- #
# Cameras
# --------------------------------------------------------------------------- #
@dataclass
class CameraFrame:
    """One camera capture with its calibration.

    ``rgb``   ``(H, W, 3)`` uint8.
    ``depth`` ``(H, W)`` float32 metres along the optical axis, or ``None`` when
              the backend/episode does not provide depth.
    ``intrinsics`` ``(fx, fy, cx, cy)`` in pixels; pixel ``(u, v)`` = (column,
              row), origin at the top-left corner.
    ``cam_to_workspace`` 4x4 homogeneous transform.  Camera frame is the OpenCV
              convention: ``+x`` right, ``+y`` down, ``+z`` forward (optical axis).
    """

    camera: str
    rgb: np.ndarray
    time_s: float
    intrinsics: tuple[float, float, float, float]
    cam_to_workspace: np.ndarray
    depth: np.ndarray | None = None

    def meta(self) -> dict[str, Any]:
        return {
            "camera": self.camera,
            "time_s": float(self.time_s),
            "height": int(self.rgb.shape[0]),
            "width": int(self.rgb.shape[1]),
            "intrinsics": [float(v) for v in self.intrinsics],
            "cam_to_workspace": np.asarray(self.cam_to_workspace, dtype=float).tolist(),
            "has_depth": self.depth is not None,
        }


@dataclass(frozen=True)
class BackendInfo:
    """Static, non-privileged description of the embodiment for one episode."""

    name: str  # e.g. "abc-sim/mujoco"
    cameras: tuple[str, ...]  # camera identifiers accepted by ``render``
    image_size: tuple[int, int]  # (height, width)
    has_depth: bool
    physics_dt_s: float
    control_dt_s: float
    #: axis-aligned box in W that is nominally reachable/safe, for the SDK doc.
    workspace_bounds: dict[str, tuple[float, float]]  # {"x": (lo, hi), "y": .., "z": ..}
    max_tool_speed_m_s: float
    gripper_max_width_m: float
    #: free-form, model-visible notes (camera placement, home pose, ...).
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cameras"] = list(self.cameras)
        d["image_size"] = list(self.image_size)
        d["workspace_bounds"] = {k: list(v) for k, v in self.workspace_bounds.items()}
        return d


@runtime_checkable
class RobotBackend(Protocol):
    """What the harness needs from an episode-bound robot.

    One backend instance is bound to exactly one episode.  It exposes only
    what a robot would physically provide (cameras, proprioception, motion).
    Scoring, object state, and simulator handles stay on the other side.
    Methods are called from the harness runtime thread only (never
    concurrently).
    """

    def info(self) -> BackendInfo: ...

    def get_state(self) -> RobotState: ...

    def render(self, camera: str, depth: bool = False) -> CameraFrame:
        """Capture ``camera``.  Unknown camera -> ``ValueError`` listing valid ids."""
        ...

    def execute(self, waypoints: Sequence[Waypoint]) -> MotionResult:
        """Execute timed waypoints.  Never raises for policy-caused failures:
        unreachable targets / exhausted budgets are reported via
        ``MotionResult.status``.  Raises only for infrastructure failures."""
        ...

    def home_waypoint(self) -> Waypoint:
        """Waypoint returning both arms to the reset pose with open grippers."""
        ...


@runtime_checkable
class PlanningBackend(RobotBackend, Protocol):
    """A backend that can plan without moving; profiles with ``auto_orientation`` need it."""

    def check(self, waypoints: Sequence[Waypoint]) -> MotionResult:
        """Plan ``waypoints`` from the commanded pose without moving or charging the budget:
        ``ok`` or the ``unreachable`` result ``execute`` would return; ``physics_steps`` 0."""
        ...


@runtime_checkable
class KinematicsBackend(PlanningBackend, Protocol):
    """A backend that answers kinematics queries about the robot itself (plan only: nothing
    moves, no time passes) and moves an arm in joint space; profiles with ``kinematics`` need it.
    Never scene data: no camera parameters, no object poses."""

    def solve_ik(self, arm: str, pose: Pose) -> dict[str, Any]:
        """``{"ok", "joints", "reason", "message", ...}`` for the grasp point at ``pose``."""
        ...

    def forward_kinematics(self, arm: str, joints: Sequence[float]) -> Pose: ...

    def joint_limits(self, arm: str) -> tuple[list[float], list[float]]: ...

    def kinematic_quality(self, arm: str, joints: Sequence[float]) -> dict[str, Any]: ...

    def execute_joints(
        self,
        arm: str,
        joints: Sequence[float],
        gripper: float | None = None,
        duration: float | None = None,
    ) -> MotionResult: ...


@runtime_checkable
class DepthProvider(Protocol):
    """The depth image a profile with ``depth="provider"`` returns from ``look``.

    ``needs_simulator_depth`` False means the provider works from the RGB image alone:
    the server then never asks the backend for a depth render, and ``depth`` gets
    ``sim_depth=None``. ``record`` names the source for the trace.
    """

    needs_simulator_depth: bool

    def depth(self, camera: str, rgb: np.ndarray, sim_depth: np.ndarray | None) -> np.ndarray:
        """(H, W) float32 metres for the frame whose RGB image is ``rgb``."""
        ...

    def record(self) -> dict[str, Any]: ...


# --------------------------------------------------------------------------- #
# Cell execution (harness runtime -> environment)
# --------------------------------------------------------------------------- #
#: ``ok``               cell ran to completion.
#: ``error``            invalid code: syntax error, exception, forbidden import,
#:                      or a crash of the interpreter caused by the cell (restarted).
#: ``unreachable``      a motion target was unreachable and the cell did not
#:                      handle the resulting ``UnreachableError``.
#: ``timeout``          cell exceeded its compute or wall-clock limit; interpreter was
#:                      restarted (helpers defined earlier are lost).
#: ``budget_exhausted`` the physics budget ran out during the cell.
#: ``rejected``         cell refused before execution (too long, empty).
CellStatus = Literal["ok", "error", "unreachable", "timeout", "budget_exhausted", "rejected"]


@dataclass
class ImageRef:
    """Reference to an image artifact.  ``array`` is transient (never serialized);
    the trace recorder fills ``path`` (relative to the episode directory)."""

    camera: str
    label: str = ""
    time_s: float = 0.0
    path: str | None = None
    array: np.ndarray | None = None  # (H, W, 3) uint8
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera": self.camera,
            "label": self.label,
            "time_s": float(self.time_s),
            "path": self.path,
            "meta": self.meta,
        }


@dataclass
class CellResult:
    status: CellStatus
    stdout: str  # captured print output, truncated to the session limit
    error: str | None  # trimmed traceback / reason, model-visible
    images: list[ImageRef]  # views the cell explicitly requested with show()
    motions: list[MotionResult]  # every backend.execute call, in order
    physics_steps: int  # sum over motions (actually executed)
    compute_time_s: float  # interpreter wall time excluding backend calls
    done_requested: bool = False  # cell called done()
    done_message: str = ""
    #: the cell line that issued each motion, parallel to ``motions`` (for viewers; never model-visible)
    motion_lines: list[int | None] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "stdout": self.stdout,
            "error": self.error,
            "images": [im.to_dict() for im in self.images],
            "motions": [m.to_dict() for m in self.motions],
            "physics_steps": int(self.physics_steps),
            "compute_time_s": float(self.compute_time_s),
            "done_requested": self.done_requested,
            "done_message": self.done_message,
            "motion_lines": list(self.motion_lines),
        }


@dataclass(frozen=True)
class SessionLimits:
    max_cell_chars: int = 12_000
    cell_compute_timeout_s: float = 20.0  # interpreter compute only; backend time excluded
    max_stdout_chars: int = 4_000
    max_images_per_cell: int = 4
    max_memory_mb: int = 2_048

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Episode records (environment -> consumers: scripted runner, VLM, trainer)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EpisodeLimits:
    max_turns: int = 12
    max_physics_steps: int = 60_000  # 120 simulated seconds at 2 ms
    session: SessionLimits = field(default_factory=SessionLimits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_turns": self.max_turns,
            "max_physics_steps": self.max_physics_steps,
            "session": self.session.to_dict(),
        }


#: Why an episode ended.  ``infrastructure_failure`` episodes are excluded from
#: policy-failure statistics.
TerminalReason = Literal[
    "success",  # native evaluator reported success (terminated)
    "agent_done",  # agent called done() without native success (terminated)
    "turn_budget",  # truncated
    "physics_budget",  # truncated
    "infrastructure_failure",  # simulator / sandbox / provider crash
]


@dataclass
class Observation:
    """Everything a policy may see.  Contains NO evaluator output."""

    instruction: str
    turn: int  # number of cells executed so far
    feedback: str  # model-visible text feedback of the last cell ("" at reset)
    images: list[ImageRef]
    robot_state: RobotState
    turns_remaining: int
    physics_steps_remaining: int
    sdk_description: str = ""  # filled at reset only
    cell_status: CellStatus | None = None  # None at reset

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "turn": self.turn,
            "feedback": self.feedback,
            "images": [im.to_dict() for im in self.images],
            "robot_state": self.robot_state.to_dict(),
            "turns_remaining": self.turns_remaining,
            "physics_steps_remaining": self.physics_steps_remaining,
            "sdk_description": self.sdk_description,
            "cell_status": self.cell_status,
        }


@runtime_checkable
class Policy(Protocol):
    """A consumer of the episode contract: scripted controller or VLM adapter.

    ``act`` receives the latest observation and returns one Python cell.
    Returning ``None`` ends the episode from the policy side.
    """

    name: str

    def reset(self, observation: Observation) -> None: ...

    def act(self, observation: Observation) -> str | None: ...
