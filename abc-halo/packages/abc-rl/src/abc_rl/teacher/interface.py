"""The student interface the teacher writes for: SDK profile, image convention, move syntax.

One frozen ``Interface`` per profile version. A demonstration is regenerated for
a new interface by choosing another entry; nothing else in the teacher names a
profile. ``minimal`` is the current training surface (RGB top view, pixel
``(u, v)`` = (column, row) of the 640x480 frame, Pose targets). ``minimal_v2``
is the revision in progress (position-only moves, a labelled 0-1000 grid on
observation images), frozen with painted fingers and ``marker_position`` as a training
aid; ``minimal_v2_unaided`` is its deployment twin, where the gripper is read by eye.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Interface:
    """What a cell may call and how a reading is written."""

    name: str
    sdk_profile: str
    #: "pixel": (u, v) pixels of the observation image; "grid1000": 0-1000 on both axes.
    coords: str
    #: How a reading is named in the plan text.
    coords_phrase: str
    #: True: a target may be a plain (x, y, z) and the robot picks the orientation.
    position_only_moves: bool
    image_size: tuple[int, int] = (480, 640)  # (h, w)
    max_images_per_observation: int = 2
    #: show() images come before the automatic top view in an observation.
    shown_first: bool = True
    #: "eye": the student reads its gripper off the image like the target; "marker": the cell
    #: computes it with ``marker_position`` (painted fingers, a training-only aid).
    gripper_by: str = "eye"
    #: True: the profile has the arm's kinematics calls (``robot.ik`` ...) and cells plan with them.
    kinematics: bool = False

    def to_coords(self, uv_px: tuple[float, float]) -> tuple[int, int]:
        """A pixel reading in this interface's convention, rounded as a student writes it."""
        u, v = uv_px
        if self.coords == "pixel":
            return round(u), round(v)
        h, w = self.image_size
        return round(u * 1000.0 / w), round(v * 1000.0 / h)

    @property
    def one_cell_probe(self) -> bool:
        """Three images per observation fit the whole probe in one cell."""
        return self.max_images_per_observation >= 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


INTERFACES: dict[str, Interface] = {
    "minimal": Interface(
        name="minimal",
        sdk_profile="minimal",
        coords="pixel",
        coords_phrase="pixel (u, v) of the top view",
        position_only_moves=False,
    ),
    "minimal_v2": Interface(
        name="minimal_v2",
        sdk_profile="minimal_v2",
        coords="grid1000",
        coords_phrase="image coordinates (x, y), 0-1000",
        position_only_moves=True,
        max_images_per_observation=3,
        gripper_by="marker",
    ),
    # The deployment profile: minimal_v2 without painted fingers or marker_position (owner
    # decision: aids are curriculum only). Profile name as requested from signal on the Board.
    "minimal_v2_unaided": Interface(
        name="minimal_v2_unaided",
        sdk_profile="minimal_v2_unaided",
        coords="grid1000",
        coords_phrase="image coordinates (x, y), 0-1000",
        position_only_moves=True,
        max_images_per_observation=3,
        gripper_by="eye",
    ),
    # minimal_v2_unaided plus the arm's kinematics calls (robot.ik / fk / quality / move_joints).
    "minimal_v3_unaided": Interface(
        name="minimal_v3_unaided",
        sdk_profile="minimal_v3_unaided",
        coords="grid1000",
        coords_phrase="image coordinates (x, y), 0-1000",
        position_only_moves=True,
        max_images_per_observation=3,
        gripper_by="eye",
        kinematics=True,
    ),
}

#: The unaided twin of each interface (itself when it has no aid).
UNAIDED = {
    "minimal": "minimal",
    "minimal_v2": "minimal_v2_unaided",
    "minimal_v2_unaided": "minimal_v2_unaided",
    "minimal_v3_unaided": "minimal_v3_unaided",
}


def get_interface(name: str) -> Interface:
    try:
        return INTERFACES[name]
    except KeyError:
        raise ValueError(f"Expected interface in {sorted(INTERFACES)}, got {name!r}") from None
