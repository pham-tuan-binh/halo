"""What each core family's reset states are built around: its objects, goal and wording.

Read from the reset scene with privileged access (randomizer metadata, evaluator
configuration, body poses). ``targets`` are the objects a policy has to move;
``goal`` is a W point where releasing a target completes (its part of) the task,
with the height of the surface it lands on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from .scene import Scene, other

#: Catalogue tasks with reset generators. Spell is left out: its evaluator needs every
#: letter of a word in one row, so a single-object reset state is never near its goal.
FAMILY_OF_TASK = {
    "handover": "handover",
    "bottle_placement": "bottles",
    "bottle_throw": "bottles",
    "grab_from_clutter": "clutter",
    "put_relative": "relative",
}
#: Object centre at least this far past the centre line, as the handover evaluator asks.
_HANDOVER_SIDE_M = 0.10
#: Inner margin of a bin or box footprint: a centre this far inside the walls falls in.
_RIM_M = 0.02
#: put_relative accepts a mover within 8 cm of the axis, 6-30 cm along it; the metadata's
#: goal point sits inside that cone with at least this much room around it.
_RELATIVE_RADIUS_M = 0.04


@dataclass(frozen=True)
class Goal:
    """Release area of one target: W centre, how far from it a release still lands inside
    (``radius``), the height of the surface below, the arm that must hold the target there
    (``None``: either) and, where the area is a half-plane, the outward direction."""

    xy: tuple[float, float]
    radius: float
    surface_z: float
    arm: str | None = None
    outward: tuple[float, float] | None = None


def _metadata(backend: Any) -> dict[str, Any]:
    rnd = backend.scene_config().get("randomization") or {}
    return rnd.get("metadata") or {}


def _body_top_z(scene: Scene, body: str) -> float:
    m, d = scene.m, scene.d
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    if root < 0:
        raise ValueError(f"Body {body!r} not found in the model")
    top = -np.inf
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        while b > root:
            b = int(m.body_parentid[b])
        if b == root:
            top = max(top, float(d.geom_xpos[g][2] + m.geom_rbound[g]))
    return float(top - scene.b.w_origin_world[2])


def start_arm(backend: Any) -> str:
    """Handover: the arm on the object's starting side (the giver)."""
    sign = backend.sim._task_evaluator._start_sign
    if sign is None:
        raise ValueError("Expected a handover evaluator with a configured start side")
    return "left" if sign > 0 else "right"


def targets(family: str, scene: Scene, backend: Any) -> list[str]:
    """Objects the task moves, on the table and within the robot's reach."""
    if family == "handover":
        names = ["task_object_joint"]
    elif family == "clutter":
        names = [str(_metadata(backend)["target_joint"])]
    elif family == "relative":
        names = [f"{_metadata(backend)['mover_object']}_joint"]
    else:
        names = list(scene.names)
    out = []
    for n in names:
        c = scene.box(n).center
        if 0.08 <= c[0] <= 0.55 and abs(c[1]) <= 0.55 and -0.02 <= c[2] <= 0.25:
            out.append(n)
    return out


def noun(family: str, backend: Any) -> str:
    """How the instruction already names a target."""
    if family == "handover":
        return "the " + str(backend.scene_config().get("inhand_category", "object")).replace(
            "_", " "
        )
    if family == "clutter":
        return "the " + str(_metadata(backend)["target_label"])
    if family == "relative":
        return "the " + str(_metadata(backend)["mover_label"])
    return "a bottle"


def goal(family: str, scene: Scene, backend: Any, name: str) -> Goal:
    """Where releasing ``name`` completes its part of the task."""
    if family == "handover":
        giver = start_arm(backend)
        y_sign = 1.0 if other(giver) == "left" else -1.0
        x = float(np.clip(scene.box(name).center[0], 0.22, 0.40))
        # Inside means past the line by _HANDOVER_SIDE_M; outward points back to the giver.
        edge = (x, y_sign * _HANDOVER_SIDE_M)
        return Goal(edge, 0.0, 0.0, other(giver), (0.0, -y_sign))
    if family == "bottles":
        region = scene.reader.body_region("bin_container", _RIM_M)
        top = _body_top_z(scene, "bin_container")
        return Goal(region.center_xy, float(min(region.half_xy)), top)
    if family == "clutter":
        meta = _metadata(backend)
        region = scene.reader.body_region(meta["target_box_body"], _RIM_M)
        top = _body_top_z(scene, meta["target_box_body"])
        return Goal(region.center_xy, float(min(region.half_xy)), top)
    if family == "relative":
        meta = _metadata(backend)
        xy = backend.world_to_W(np.asarray(meta["goal_position"], dtype=float))[:2]
        return Goal((float(xy[0]), float(xy[1])), _RELATIVE_RADIUS_M, 0.0)
    raise ValueError(f"Expected a family in {sorted(set(FAMILY_OF_TASK.values()))}, got {family!r}")


def goal_text(family: str, backend: Any) -> str:
    """Where a camera would see the held object, in the instruction's words."""
    if family == "handover":
        return "just past the centre line on the receiving side"
    if family == "bottles":
        return "near the bin"
    if family == "clutter":
        return "near the box"
    meta = _metadata(backend)
    return f"near the {meta['reference_label']}"


def bin_inside(scene: Scene, backend: Any) -> list[str]:
    """Bottles the evaluator counts inside the bin now."""
    ev = backend.evaluate()
    mask = np.asarray(ev.get("bottle_in_bin_mask") or [], dtype=bool).reshape(-1)
    names = list(ev.get("bottle_names") or [])
    return [n for n, inside in zip(names, mask, strict=True) if inside]
