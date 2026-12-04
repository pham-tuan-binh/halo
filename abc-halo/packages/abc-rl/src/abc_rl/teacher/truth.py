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
        },
        "objects": objects,
        "labels": sorted({o["label"] for o in objects} | {target.designator}),
    }
