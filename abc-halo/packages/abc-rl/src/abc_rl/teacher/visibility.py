"""What a camera really shows of one object (runner side, never model-facing): segmentation renders.

``top_view`` says how much of the object the top camera sees against how much it would see without
the arms; ``wrist_view`` how much of it a wrist camera sees and how much lies between that
gripper's fingers. Used to check what a reading of an image could be derived from.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from ..rung_scene import _subtree_geoms

ARMS = ("left", "right")


def _body(model: Any, name: str) -> int:
    """A body id from a body or joint name (rung targets are named by their free joint)."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid >= 0:
        return bid
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f"Expected a body or joint named {name!r}")
    return int(model.jnt_bodyid[jid])


def geoms_of(model: Any, name: str) -> set[int]:
    """Every geom of the body (or free joint's body) ``name`` and its subtree."""
    return {int(g) for g in _subtree_geoms(model, _body(model, name))}


def segment(backend: Any, camera: str, hide: set[int] = frozenset()) -> np.ndarray:
    """Model geom id per pixel of ``camera`` (-1: background or a non-geom), ``hide`` geoms removed."""
    cams, data = backend.cameras, backend._env.data
    cams.sync(cams.model, data)
    canvas = cams._canvas_for(cams.image_size)
    canvas.update_scene(data, cams._fixed_camera(cams._cam_ids[camera]))
    scene = canvas.scene
    for i in range(scene.ngeom):
        g = scene.geoms[i]
        if g.objtype == int(mujoco.mjtObj.mjOBJ_GEOM) and g.objid in hide:
            g.pos[2] -= 100.0  # far below the table: out of every view
    flags = scene.flags.copy()
    scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
    scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True
    try:
        rgb = canvas.render_rgb(cams.image_size).astype(np.int64)
    finally:
        np.copyto(scene.flags, flags)
    # mujoco.Renderer's convention: the colour encodes the scene geom index + 1, 0 for none.
    ids = rgb[..., 0] + rgb[..., 1] * 256 + rgb[..., 2] * 65536 - 1
    out = np.full(ids.shape, -1, dtype=np.int64)
    for sid in np.unique(ids):
        if sid < 0 or sid >= scene.ngeom:
            continue
        g = scene.geoms[int(sid)]
        if g.objtype == int(mujoco.mjtObj.mjOBJ_GEOM):
            out[ids == sid] = int(g.objid)
    return out


def top_view(backend: Any, target: str) -> dict[str, Any]:
    """Target pixels in the top image, and the share of what the arms leave visible."""
    model = backend.cameras.model
    tg = geoms_of(model, target)
    arms = set().union(*(geoms_of(model, f"{a}_arm") for a in ARMS))
    seen = int(np.isin(segment(backend, "top"), list(tg)).sum())
    bare = int(np.isin(segment(backend, "top", arms), list(tg)).sum())
    return {"px": seen, "px_without_arms": bare, "visible": round(seen / bare, 3) if bare else 0.0}


def wrist_view(backend: Any, target: str, arm: str) -> dict[str, Any]:
    """Target pixels in ``arm``'s wrist image, and how many lie between its two fingers.

    "Between" is measured in the image: on the segment joining the two fingers' pixel centroids
    (0 < t < 1 along it) and within half the finger spacing of that segment."""
    model = backend.cameras.model
    seg = segment(backend, f"{arm}_wrist")
    tg = np.argwhere(np.isin(seg, list(geoms_of(model, target))))
    fingers, tips = [], []
    for side in ("left", "right"):
        px = np.argwhere(np.isin(seg, list(geoms_of(model, f"{arm}_link_{side}_finger"))))
        fingers.append(px.mean(axis=0) if len(px) else None)
        # The fingertip: the finger's pixels nearest the top of the frame (they point up into it).
        tips.append(px[px[:, 0] <= np.quantile(px[:, 0], 0.02)].mean(axis=0) if len(px) else None)
    out = {
        "px": len(tg),
        "between_px": 0,
        "fingers_seen": all(f is not None for f in fingers),
        # (column, row) pixels: the target's visible centroid, and the point midway between the
        # two fingertips (where an object the open fingers will grasp appears).
        "target_px": [round(float(tg[:, 1].mean()), 1), round(float(tg[:, 0].mean()), 1)]
        if len(tg)
        else None,
        "mid_px": None,
    }
    if out["fingers_seen"]:
        m = (tips[0] + tips[1]) / 2  # midway between the fingertips: where a grasped object sits
        # Both fingertips, left one in the image first.
        out["tips_px"] = sorted([[round(float(t[1]), 1), round(float(t[0]), 1)] for t in tips])
        out["mid_px"] = [round(float(m[1]), 1), round(float(m[0]), 1)]
        if out["target_px"] is not None:
            out["centre_off_px"] = round(
                float(np.hypot(*np.subtract(out["target_px"], out["mid_px"]))), 1
            )
            # How far the point between the fingertips is from the object's nearest visible pixel
            # (0: it lies on the object, as on a large object the fingers straddle).
            out["mid_to_object_px"] = round(
                float(np.hypot(tg[:, 1] - m[1], tg[:, 0] - m[0]).min()), 1
            )
    if len(tg) and out["fingers_seen"]:
        a, b = fingers
        axis = b - a
        span = float(np.linalg.norm(axis))
        if span > 1.0:
            t = (tg - a) @ axis / span**2
            off = np.abs((tg - a) @ np.array([-axis[1], axis[0]]) / span)
            out["between_px"] = int(((t > 0) & (t < 1) & (off < span / 2)).sum())
    return out
