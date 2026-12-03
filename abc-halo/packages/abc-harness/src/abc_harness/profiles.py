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
    the names.
    """

    name: str
    names: tuple[str, ...]
    ops: frozenset[str]
    calibrated_cameras: bool
    depth: DepthAccess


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
}


def get_profile(name: str) -> SdkProfile:
    """Profile by name; an unknown name lists the valid ones."""
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"Expected sdk profile in {sorted(PROFILES)}, got {name!r}") from None
