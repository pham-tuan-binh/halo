"""What an image really shows, read from the simulator: the labels of perception rows.

``image_truth`` is computed runner side at the moment a top image is rendered and
stored in the trace next to that image; nothing here reaches a cell. Every image
position is on the 0-1000 convention of the ``minimal_v2`` profiles (x from the
left edge, y from the top), rounded to an integer: the grasp point of each arm,
the target's top centre and that of every labelled object. The target's long axis
is given as an angle in the image, degrees from the image's horizontal,
counter-clockwise (y up), in [0, 180), when the object is clearly elongated.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..rung_scene import _corners_world, _labels, _on_table
from ..rungs import ARMS, holding_arms

#: Footprint aspect ratio above which an object has a long axis worth stating.
_ELONGATED = 1.5


def to_grid(uv_px: tuple[float, float], size_hw: tuple[int, int]) -> tuple[int, int]:
    """Pixel (u, v) to the 0-1000 image coordinates, rounded."""
    h, w = size_hw
    return round(uv_px[0] * 1000.0 / w), round(uv_px[1] * 1000.0 / h)


def long_axis(oracle: Any, name: str) -> tuple[float | None, float]:
    """(image angle in degrees or None, footprint aspect ratio) of an object's long axis."""
    reader = oracle.rung.reader
    corners = _corners_world(reader.model, reader.data, reader.geoms[name]) + reader.origin
    xy = corners[:, :2] - corners[:, :2].mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(xy.T))
    ratio = float(math.sqrt(max(vals[1], 1e-12) / max(vals[0], 1e-12)))
    if ratio < _ELONGATED:
        return None, ratio
    axis = vecs[:, 1]
    top = float(corners[:, 2].max())
    centre = np.r_[corners[:, :2].mean(axis=0), top]
    a = np.asarray(oracle.project(centre + 0.03 * np.r_[axis, 0.0]))
    b = np.asarray(oracle.project(centre - 0.03 * np.r_[axis, 0.0]))
    du, dv = a - b
    return round(math.degrees(math.atan2(-dv, du)) % 180.0, 1), ratio


def image_truth(oracle: Any, time_s: float) -> dict[str, Any]:
    """Everything a perception row may ask about the top image rendered now."""
    size = oracle.image_size()
    reader = oracle.rung.reader
    state = reader.read()
    tools = {a: to_grid(oracle.project(oracle.tool(a)), size) for a in ARMS}
    target = oracle.target()
    top = (target.center[0], target.center[1], target.top_z_m)
    angle, ratio = long_axis(oracle, target.name)
    names = [n for n, box in state.objects.items() if _on_table(box)]
    labels = _labels(oracle.rung.spec.base_task, oracle.backend, names) or {}
    objects = []
    for n in names:
        if n == target.name or not labels.get(n):
            continue
        box = state.objects[n]
        c = box.center
        objects.append(
            {
                "label": f"the {labels[n]}",
                "uv": to_grid(oracle.project((c[0], c[1], box.hi[2])), size),
            }
        )
    return {
        "time_s": float(time_s),
        "tools": tools,
        "target": {
            "designator": target.designator,
            "uv": to_grid(oracle.project(top), size),
            "half": "left" if target.center[1] > 0 else "right",
            "angle_deg": angle,
            "aspect": round(ratio, 2),
            "held_by": list(holding_arms(state, target.name)),
            # Horizontal distance from each grasp point (W, metres): under ~5 cm the gripper
            # hides the target from the top view, and a reading is kept from an earlier view.
            "tool_dist_m": {
                a: round(float(np.hypot(*(np.subtract(oracle.tool(a)[:2], target.center[:2])))), 3)
                for a in ARMS
            },
        },
        "objects": objects,
        "labels": sorted({o["label"] for o in objects} | {target.designator}),
    }


def scene_truth(env: Any, time_s: float) -> dict[str, Any]:
    """``image_truth`` for a scene without a rung (a restored reset state).

    The named object is the one a gripper holds, else a labelled object; scenes whose
    objects carry no unique label (bottles) name a held one "the bottle" and ask
    nothing about the others' positions.
    """
    from ..rung_scene import SceneReader  # noqa: PLC0415  (mujoco)

    backend = env.backend
    spec = env.task
    cams = backend.cameras
    cams.sync(backend.sim.model, backend.sim.data)
    (fx, fy, cx, cy), cam_to_w = cams.calibration(backend.sim.data, "top")
    inv = np.linalg.inv(cam_to_w)
    size = tuple(int(v) for v in env.config.image_size)

    def project(xyz: Any) -> tuple[float, float]:
        p = inv @ np.r_[np.asarray(xyz, float), 1.0]
        return float(fx * p[0] / p[2] + cx), float(fy * p[1] / p[2] + cy)

    reader = SceneReader(backend, spec.object_joint_pattern)
    state = reader.read()
    st = backend.get_state()
    tools = {a: to_grid(project(st.arm(a).pose.position), size) for a in ARMS}
    names = [n for n, box in state.objects.items() if _on_table(box) or holding_arms(state, n)]
    labels = _labels(spec.name, backend, names) or {}
    noun = "bottle" if "bottle" in spec.name else "object"
    objects, named = [], None
    for n in names:
        box = state.objects[n]
        c = box.center
        uv = to_grid(project((c[0], c[1], box.hi[2])), size)
        held = list(holding_arms(state, n))
        # An unlabelled object (several bottles) is named by the gripper that holds it.
        label = (
            f"the {labels[n]}"
            if labels.get(n)
            else (f"the {noun} in the {held[0]} gripper" if held else None)
        )
        if label is None:
            continue
        entry = {
            "label": label,
            "uv": uv,
            "held_by": held,
            "half": "left" if c[1] > 0 else "right",
            "by_hold": not labels.get(n),
        }
        if held and named is None:
            named = entry
        objects.append(entry)
    if named is None and objects:
        named = objects[0]
    target = None
    if named is not None:
        target = {
            "designator": named["label"],
            "uv": named["uv"],
            "half": named["half"],
            "angle_deg": None,
            "aspect": None,
            "held_by": named["held_by"],
            "named_by_hold": named["by_hold"],
        }
    return {
        "time_s": float(time_s),
        "tools": tools,
        "target": target,
        "objects": [{"label": o["label"], "uv": o["uv"]} for o in objects if o is not named],
        "labels": sorted({o["label"] for o in objects}),
    }
