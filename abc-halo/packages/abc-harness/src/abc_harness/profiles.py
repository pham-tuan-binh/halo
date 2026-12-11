"""SDK profiles: which names, robot operations and camera data a cell can reach."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

#: Where ``look(camera, depth=True)`` gets its depth: nowhere, the backend's depth
#: render, or the session's depth provider (an estimate, never calibrated).
DepthAccess = Literal["none", "backend", "provider"]


@dataclass(frozen=True)
class SdkProfile:
    """One SDK surface.

    ``names`` are the globals of a cell namespace; ``ops`` the robot operations the
    parent serves; ``calibrated_cameras`` whether ``look`` returns intrinsics and the
    camera pose; ``depth`` where a depth image comes from. The parent enforces
    ``ops`` and the camera payload, so a narrower profile hides the data, not only
    the names. ``auto_orientation``: a motion target given only as a position gets
    an orientation chosen by the parent (``abc_harness.orientation``).
    ``finger_markers``: the backend paints each gripper's fingers a distinct colour
    (a physical marker; it changes appearance only). ``motion_warnings``: cell feedback
    repeats a motion's warnings (arm blocked, object between the fingers) even when
    the motion succeeded. ``kinematics``: the robot answers IK / FK / joint-limit /
    conditioning queries about itself and moves an arm in joint space (``KinematicsBackend``).
    """

    name: str
    names: tuple[str, ...]
    ops: frozenset[str]
    calibrated_cameras: bool
    depth: DepthAccess
    auto_orientation: bool = False
    finger_markers: bool = False
    motion_warnings: bool = False
    kinematics: bool = False

    @property
    def aided(self) -> bool:
        """Whether the profile carries a training-only aid (finger markers, ``marker_position``);
        evaluation and held-out rows must not use one."""
        return self.finger_markers or "marker_position" in self.names


_POSE_HELPERS = (
    "Pose",
    "top_down",
    "rpy",
    "quat_from_axes",
    "quat_multiply",
    "quat_conjugate",
    "quat_to_matrix",
    "quat_from_matrix",
    "rotate",
)
_ERRORS = ("UnreachableError", "BudgetExhausted", "EpisodeOver", "SDKError")

PROFILES: dict[str, SdkProfile] = {
    "full": SdkProfile(
        name="full",
        names=(
            "robot",
            "show",
            "annotate",
            "done",
            "Frame",
            *_POSE_HELPERS,
            *_ERRORS,
            "np",
            "math",
        ),
        ops=frozenset({"info", "state", "look", "execute", "home", "done"}),
        calibrated_cameras=True,
        depth="backend",
    ),
    # Training surface for spatial reasoning without calibration: RGB images, tool
    # poses and motion only.
    "minimal": SdkProfile(
        name="minimal",
        names=("robot", "show", "done", *_POSE_HELPERS, *_ERRORS, "np", "math"),
        ops=frozenset({"state", "look", "execute", "home", "done"}),
        calibrated_cameras=False,
        depth="none",
    ),
    # ``minimal`` plus a depth image that stands for a model's estimate on a real
    # robot: from the session's depth provider (estimated, or simulator depth with or
    # without degradation), never with calibration.
    "minimal_depth": SdkProfile(
        name="minimal_depth",
        names=("robot", "show", "done", *_POSE_HELPERS, *_ERRORS, "np", "math"),
        ops=frozenset({"state", "look", "execute", "home", "done"}),
        calibrated_cameras=False,
        depth="provider",
    ),
    # ``minimal`` with the interface the base model can use (signal study,
    # learnings/harness-contract.md): position-only moves choose a feasible orientation,
    # ``robot.reachable`` plans without moving, the fingers carry colour markers, the
    # description states the robot's reach and the method, and motion warnings reach
    # the feedback. Cameras stay uncalibrated. Training only (aided); frozen by
    # ``packages/abc-rl/tests/golden/sdk_description_minimal_v2.txt``.
    "minimal_v2": SdkProfile(
        name="minimal_v2",
        names=(
            "robot",
            "show",
            "done",
            "marker_position",
            *_POSE_HELPERS,
            *_ERRORS,
            "np",
            "math",
        ),
        ops=frozenset({"state", "look", "execute", "check", "home", "done"}),
        calibrated_cameras=False,
        depth="none",
        auto_orientation=True,
        finger_markers=True,
        motion_warnings=True,
    ),
    # ``minimal_v2`` without the training aids (natural finger colour, no
    # ``marker_position``): the deployment and evaluation interface. Frozen by
    # ``packages/abc-rl/tests/golden/sdk_description_minimal_v2_unaided.txt``.
    "minimal_v2_unaided": SdkProfile(
        name="minimal_v2_unaided",
        names=("robot", "show", "done", *_POSE_HELPERS, *_ERRORS, "np", "math"),
        ops=frozenset({"state", "look", "execute", "check", "home", "done"}),
        calibrated_cameras=False,
        depth="none",
        auto_orientation=True,
        motion_warnings=True,
    ),
    # ``minimal_v2_unaided`` plus the robot's own kinematics: inverse and forward kinematics,
    # joint limits and conditioning (plan only), and joint-space moves. Nothing about the scene
    # or the cameras. Frozen by ``packages/abc-rl/tests/golden/sdk_description_minimal_v3_unaided.txt``.
    "minimal_v3_unaided": SdkProfile(
        name="minimal_v3_unaided",
        names=("robot", "show", "done", *_POSE_HELPERS, *_ERRORS, "np", "math"),
        ops=frozenset(
            {
                "state",
                "look",
                "execute",
                "check",
                "home",
                "done",
                "ik",
                "fk",
                "limits",
                "quality",
                "move_joints",
            }
        ),
        calibrated_cameras=False,
        depth="none",
        auto_orientation=True,
        motion_warnings=True,
        kinematics=True,
    ),
}


#: Profiles an evaluation or held-out row may use.
UNAIDED_PROFILES = tuple(name for name, p in PROFILES.items() if not p.aided)


def get_profile(name: str) -> SdkProfile:
    """Profile by name; an unknown name lists the valid ones."""
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"Expected sdk profile in {sorted(PROFILES)}, got {name!r}") from None
