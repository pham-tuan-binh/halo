"""Off-path starts and their pseudo-expert labels (after SimScale's perturb-and-recover).

SimScale (arXiv 2511.23369) synthesises states the logs never visited by
perturbing the ego trajectory and labels them with a pseudo-expert that returns
to the logged behaviour, then keeps what survives a filter. Here, from a
verified recording:

``nudge``      the object starts 2-6 cm away and turned up to 25 degrees; the whole
               logged script moves rigidly with it (grasp, carry, hand-over, release
               points that are not tied to a fixed goal), so the pseudo-expert's
               targets are the log's, re-anchored on the object;
``displaced``  the grasping arm starts away from home, 8-20 cm from the object and
               22-30 cm up; the probe and the corrections bring it back onto the log;
``misread``    the first reading of the grasp spot is off by four to six times its
               usual error; the check turn re-reads it and corrects;
plus the top-camera/lighting/physics presets ``mild``/``strong`` of
``abc_rl.perturb`` at the scene rebuild, so the image-to-workspace map differs
per episode. Every label is verified by running it like any demonstration.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import mujoco
import numpy as np

from ..resets.scene import Scene, orientations, tilted
from ..tasks import get_task
from .chunk import KeyPose
from .script import Script

KINDS = ("nudge", "displaced", "misread")


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _quat_mul(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


@dataclasses.dataclass(frozen=True)
class Nudge:
    """A rigid planar move: rotate by ``yaw`` about ``centre`` (W), then shift by ``shift``."""

    centre: tuple[float, float, float]
    shift: tuple[float, float, float]
    yaw: float

    def point(self, p: Any) -> tuple[float, float, float]:
        c = np.asarray(self.centre)
        q = _rot_z(self.yaw) @ (np.asarray(p, dtype=float) - c) + c + np.asarray(self.shift)
        return tuple(float(v) for v in q)

    def vector(self, v: Any) -> tuple[float, float, float]:
        return tuple(float(x) for x in _rot_z(self.yaw) @ np.asarray(v, dtype=float))

    def quat(self, q: tuple[float, ...]) -> tuple[float, float, float, float]:
        rz = (math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2))
        return _quat_mul(rz, q)

    def key(self, k: KeyPose) -> KeyPose:
        return KeyPose(k.t, self.point(k.pos), self.quat(k.quat), k.grip)


def retarget(sc: Script, n: Nudge) -> Script:
    """The script moved rigidly with its object; releases relative to a fixed goal stay."""
    keys = lambda wps: [{a: n.key(k) for a, k in wp.items()} for wp in wps]  # noqa: E731
    out = dataclasses.replace(
        sc,
        grasp=n.key(sc.grasp),
        approach=n.vector(sc.approach),
        closing=n.vector(sc.closing),
        axis_yaw=None if sc.axis_yaw is None else _wrap(sc.axis_yaw + n.yaw),
        held=keys(sc.held),
        between=keys(sc.between),
        second=keys(sc.second),
        meet=None if sc.meet is None else n.key(sc.meet),
        meet_giver=None if sc.meet_giver is None else n.point(sc.meet_giver),
    )
    if sc.goal is None and sc.release is not None:
        out = dataclasses.replace(
            out, release=n.key(sc.release), retreat=[n.key(k) for k in sc.retreat]
        )
    return out


def _wrap(a: float) -> float:
    while a <= -math.pi / 2:
        a += math.pi
    while a > math.pi / 2:
        a -= math.pi
    return a


def draw_nudge(sc: Script, rng: np.random.Generator) -> Nudge:
    r = rng.uniform(0.02, 0.06)
    th = rng.uniform(-math.pi, math.pi)
    return Nudge(
        centre=tuple(float(v) for v in sc.grasp.pos),
        shift=(r * math.cos(th), r * math.sin(th), 0.0),
        yaw=float(rng.uniform(-math.radians(25), math.radians(25))),
    )


def nudge_edit(task: str, obj: str, n: Nudge):
    """``starts.build_start`` edit: move ``obj`` by the nudge (about the grasp point)."""

    def edit(backend: Any) -> dict[str, Any]:
        scene = Scene(backend, get_task(task).object_joint_pattern)
        o = scene.object_origin_W(obj)
        adr = scene.object_qadr(obj)
        q = tuple(float(v) for v in backend.sim.data.qpos[adr + 3 : adr + 7])
        scene.move_object(obj, n.point(o), n.quat(q))
        return {"kind": "nudge", "shift": list(n.shift), "yaw_deg": round(math.degrees(n.yaw), 1)}

    return edit


def displaced_edit(task: str, sc: Script, rng: np.random.Generator):
    """``starts.build_start`` edit: the grasping arm hovers 8-20 cm (horizontally) from the
    grasp point, 22-30 cm above the table."""

    def edit(backend: Any) -> dict[str, Any]:
        scene = Scene(backend, get_task(task).object_joint_pattern)
        g = np.asarray(sc.grasp.pos)
        for _ in range(20):
            r, th = rng.uniform(0.08, 0.20), rng.uniform(-math.pi, math.pi)
            # High enough above any probe height that the probe still sees two heights.
            p = (g[0] + r * math.cos(th), g[1] + r * math.sin(th), rng.uniform(0.22, 0.30))
            if not 0.12 < p[0] < 0.55:
                continue
            yaw = float(rng.uniform(-math.pi / 2, math.pi / 2))
            for q in [*orientations(yaw), tilted(60, yaw)]:
                if scene.place_arm(sc.arm, p, q, 1.0) and not scene.arm_contacts(sc.arm):
                    return {"kind": "displaced", "arm": sc.arm, "tool": [round(v, 4) for v in p]}
        raise ValueError("no displaced pose without contact")

    return edit


def object_centre(backend: Any, obj: str) -> np.ndarray:
    m = backend.sim.model
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, obj)
    a = int(m.jnt_qposadr[j])
    return backend.world_to_W(backend.sim.data.qpos[a : a + 3])
