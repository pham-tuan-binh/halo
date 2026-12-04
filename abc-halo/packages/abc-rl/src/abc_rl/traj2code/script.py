"""What one demonstration must reproduce, read off the expert (privileged, runner side).

A ``Script`` covers one object: the arm that picks it, its grasp (point, approach
and closing directions, how far back the descent starts, finger pre-shaping),
the object's long axis (the visible reason for the grasp's yaw), the motion while
it is held (lift, carry, and for a handover the receiver's meeting move), and
the release (where, how: place, handoff or throw, and the goal it is relative
to). Episodes whose gripper events do not follow the family's canonical pattern
(a regrasp, two arms on one bottle) give no script; ``build_scripts`` says why.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import mujoco
import numpy as np
from abc_harness.geometry import quat_to_matrix

from .chunk import KeyPose, Segment, phases, segments
from .expert import ExpertTrack, pose_frame

_LONG_ASPECT = 1.4  # horizontal extent ratio above which an object has a visible long axis
#: Canonical event sequences after a close: (event, by the same arm, kind it must not be).
_PATTERNS = (
    (("exchange", False, None), ("release", True, None), ("release", False, "handoff")),
    # The receiver's command often reaches "closed" just after the giver opens.
    (("release", True, None), ("exchange", False, None), ("release", False, "handoff")),
    (("release", True, "handoff"),),
)
_STILL_M_S = 0.03  # every object slower than this over +-_QUIET_HALF frames: a start frame
_QUIET_HALF = 10
_PRE_MIN_M, _PRE_MAX_M = 0.04, 0.12
_RESTING_M = 0.03  # a grasped object higher than this above where it lay is not picked from rest


@dataclass
class Goal:
    """The visible thing a release is relative to: a bin, a box or a reference object."""

    kind: str
    body: str
    top_z_m: float
    #: Where the expert let go, projected onto the goal's top (W).
    spot: tuple[float, float, float]
    #: Centre of the goal's top (W).
    centre: tuple[float, float, float]


@dataclass
class Script:
    family: str
    arm: str
    obj: str
    noun: str
    grasp: KeyPose
    approach: tuple[float, float, float]
    closing: tuple[float, float, float]
    pre_dist_m: float
    preshape: float
    #: True yaw of the object's long horizontal axis (W, rad), None for a round object.
    axis_yaw: float | None
    #: Top of the object (W z) at the start, for the height judgement.
    top_z_m: float
    #: Waypoints of both arms from the grasp to the next gripper event (lift, carry, meet).
    held: list[dict[str, KeyPose]] = field(default_factory=list)
    receiver: str | None = None
    #: The receiver's grasp pose at the exchange, the object pose (W centre, quat) and the
    #: giver's tool position there (handover only).
    meet: KeyPose | None = None
    meet_obj: tuple[tuple[float, float, float], tuple[float, float, float, float]] | None = None
    meet_giver: tuple[float, float, float] | None = None
    #: Both hands on the object: from the receiver's close to the giver's release.
    between: list[dict[str, KeyPose]] = field(default_factory=list)
    #: From the giver's release to the receiver's release (handover only).
    second: list[dict[str, KeyPose]] = field(default_factory=list)
    release_arm: str = ""
    release_kind: str = "place"
    release: KeyPose | None = None
    goal: Goal | None = None
    retreat: list[KeyPose] = field(default_factory=list)
    frames: tuple[int, int] = (0, 0)
    #: A frame before the approach with both hands open: the sub-episode's start state.
    start_frame: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _axes(q: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    R = np.asarray(quat_to_matrix(q))
    return R[:, 2], R[:, 1]


def _subtree(m: Any, root: int) -> set[int]:
    out = set()
    for b in range(m.nbody):
        p = b
        while p > 0 and p != root:
            p = int(m.body_parentid[p])
        if p == root:
            out.add(b)
    return out


def body_points(backend: Any, body: int) -> np.ndarray:
    """Points on the collision geometry of a body's subtree at the current pose (world)."""
    m, d = backend.sim.model, backend.sim.data
    bodies = _subtree(m, body)
    pts = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in bodies or (
            m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
        ):
            continue
        R, c = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g])
            a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            pts.append(c + m.mesh_vert[a : a + n] @ R.T)
        else:
            ac, ah = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
            pts.append(c + (signs * ah + ac) @ R.T)
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def object_axis(points_w: np.ndarray) -> tuple[float | None, float]:
    """Yaw (rad, in (-pi/2, pi/2]) of the long horizontal axis of a point set and its extent
    ratio; yaw is None when the ratio is below ``_LONG_ASPECT``."""
    if len(points_w) < 3:
        return None, 1.0
    xy = points_w[:, :2] - points_w[:, :2].mean(0)
    w, v = np.linalg.eigh(np.cov(xy.T))
    aspect = math.sqrt(max(w[1], 1e-12) / max(w[0], 1e-12))
    yaw = math.atan2(v[1, 1], v[0, 1])
    if yaw <= -math.pi / 2:
        yaw += math.pi
    elif yaw > math.pi / 2:
        yaw -= math.pi
    return (yaw if aspect >= _LONG_ASPECT else None), aspect


def _noun(family: str, meta: dict[str, Any]) -> str:
    if family == "handover":
        return str(meta.get("category", "object")).replace("_", " ")
    if family == "clutter":
        return str(meta.get("target_label") or "object")
    if family == "relative":
        return str(meta.get("mover_label") or "object")
    return "bottle"


def _goal_body(family: str, backend: Any, meta: dict[str, Any]) -> tuple[str, int] | None:
    m = backend.sim.model
    if family == "bottles":
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
        cands = [
            (n, b)
            for b, n in enumerate(names)
            if n.endswith("bin") or n == "bin" or n.startswith("bin")
        ]
        return ("bin", cands[0][1]) if cands else None
    if family == "clutter":
        name, kind = str(meta.get("target_box_body") or ""), "box"
    elif family == "relative":
        name, kind = str(meta.get("reference_object") or ""), "reference"
    else:
        return None
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) if name else -1
    return (kind, b) if b >= 0 else None


def _goal(family: str, backend: Any, meta: dict[str, Any], release: KeyPose) -> Goal | None:
    found = _goal_body(family, backend, meta)
    if found is None:
        return None
    kind, b = found
    pts = body_points(backend, b) - backend.w_origin_world
    top = float(pts[:, 2].max()) if len(pts) else 0.0
    name = mujoco.mj_id2name(backend.sim.model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
    c = pts[:, :2].mean(0) if len(pts) else np.zeros(2)
    return Goal(
        kind, name, top, (release.pos[0], release.pos[1], top), (float(c[0]), float(c[1]), top)
    )


def _quiet(tr: ExpertTrack) -> np.ndarray:
    """Frames where both grippers are open and every object moves slower than ``_STILL_M_S``."""
    ok = ~tr.closed("left") & ~tr.closed("right")
    w = 2 * _QUIET_HALF + 1
    for xyz in tr.objects.values():
        v = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1) * 30.0]
        ok &= np.convolve(v < _STILL_M_S, np.ones(w), mode="same") >= w
    ok[0] = True  # the recording's first frame: its start state is settled and checked
    return ok


def _only(segs: list[Segment], arms: set[str]) -> list[dict[str, KeyPose]]:
    """Waypoints of these segments restricted to ``arms`` (another object's arm is dropped)."""
    out = []
    for s in segs:
        for wp in s.waypoints:
            kept = {a: k for a, k in wp.items() if a in arms}
            if kept:
                out.append(kept)
    return out


def _arm_keys(wps: list[dict[str, KeyPose]], arm: str) -> list[KeyPose]:
    return [wp[arm] for wp in wps if arm in wp]


def build_scripts(
    tr: ExpertTrack,
    family: str,
    backend: Any,
    scene_qpos: np.ndarray,
    randomization: dict[str, Any],
    *,
    tol_m: float = 0.015,
) -> tuple[list[Script], list[str]]:
    """Scripts for every object handled the canonical way, and the reasons for the rest.

    Poses ``backend`` at the frames it reads geometry from (grasp and release frames).
    """
    segs: list[Segment] = segments(tr, phases(tr, tol_m=tol_m))
    meta = randomization.get("metadata") or {}
    events = [(k, e) for k, s in enumerate(segs) for e in s.events]
    out, why = [], []
    i = 0
    while i < len(events):
        k, e = events[i]
        if e.name != "close":
            i += 1
            continue
        if e.obj is None:
            why.append(f"{e.arm} grip at frame {e.t1} moved no object")
            i += 1
            continue
        arm = e.arm
        got = None
        same = [(kk, g) for kk, g in events[i + 1 :] if g.obj == e.obj]
        for want in _PATTERNS:
            cand = same[: len(want)]
            if len(cand) == len(want) and all(
                g.name == w[0]
                and g.obj == e.obj
                and (g.arm == arm) == w[1]
                and (w[2] is None or g.extra.get("kind") != w[2])
                for (_, g), w in zip(cand, want, strict=True)
            ):
                got = cand
                break
        if got is None or (family == "handover" and len(got) == 1):
            why.append(f"{arm} grip at frame {e.t1}: the events after it are not a canonical pick")
            i += 1
            continue
        # A start where both hands are open and nothing moves: the last such frame before
        # this approach.
        t_open = np.flatnonzero(_quiet(tr)[: segs[k].t0 + 1])
        if not len(t_open):
            why.append(f"{arm} grip at frame {e.t1}: no quiet frame with both hands open before it")
            i += 1
            continue
        lifted = float(tr.objects[e.obj][e.t1][2] - tr.objects[e.obj][t_open[-1]][2])
        if lifted > _RESTING_M:
            why.append(
                f"{arm} grip at frame {e.t1}: the object is {lifted * 100:.0f} cm above where it lay"
            )
            i += 1
            continue
        involved = {arm} | {g.arm for _, g in got}
        approach = _arm_keys(segs[k].waypoints, arm)
        if not approach:
            why.append(f"{arm} grip at frame {e.t1}: no approach keys")
            i += 1
            continue
        grasp = approach[-1]
        A, C = _axes(grasp.quat)
        far = [
            kp
            for kp in approach[:-1]
            if np.linalg.norm(np.subtract(kp.pos, grasp.pos)) >= _PRE_MIN_M
        ]
        pre_dist = (
            float(
                np.clip(np.linalg.norm(np.subtract(far[-1].pos, grasp.pos)), _PRE_MIN_M, _PRE_MAX_M)
            )
            if far
            else _PRE_MIN_M
        )
        pose_frame(backend, scene_qpos[e.t1])
        adr = mujoco.mj_name2id(backend.sim.model, mujoco.mjtObj.mjOBJ_JOINT, e.obj)
        obj_body = int(backend.sim.model.jnt_bodyid[adr])
        pts = body_points(backend, obj_body) - backend.w_origin_world
        yaw, _ = object_axis(pts)
        sc = Script(
            family=family,
            arm=arm,
            obj=e.obj,
            noun=_noun(family, meta),
            grasp=grasp,
            approach=tuple(float(v) for v in A),
            closing=tuple(float(v) for v in C),
            pre_dist_m=pre_dist,
            # The opening before the fingers start closing on the object.
            preshape=float(np.clip(round((far[-1] if far else approach[0]).grip, 1), 0.3, 1.0)),
            axis_yaw=yaw,
            top_z_m=float(pts[:, 2].max()) if len(pts) else grasp.pos[2],
        )
        k_first = got[0][0]
        sc.held = _only(segs[k + 1 : k_first + 1], involved)
        _, last = got[-1]
        k_last = got[-1][0]
        if len(got) == 3:
            k_ex, ex = next((kk, g) for kk, g in got if g.name == "exchange")
            k_rg = next(kk for kk, g in got if g.name == "release" and g.arm == arm)
            sc.receiver = ex.arm
            meet = _arm_keys(segs[k_ex].waypoints, ex.arm)
            if meet:
                sc.meet = meet[-1]
                sc.meet_obj = (
                    tuple(float(v) for v in tr.objects[e.obj][ex.t1]),
                    tuple(float(v) for v in tr.object_quats[e.obj][ex.t1]),
                )
                sc.meet_giver = tuple(float(v) for v in tr.pos[arm][ex.t1])
            sc.between = _only(segs[k_ex + 1 : k_rg + 1], involved) if k_rg > k_ex else []
            sc.second = _only(segs[max(k_rg, k_ex) + 1 : k_last + 1], involved)
        sc.release_arm, sc.release_kind = last.arm, str(last.extra.get("kind", "place"))
        rel = _arm_keys(segs[k_last].waypoints, last.arm)
        sc.release = rel[-1] if rel else None
        after = segs[k_last + 1].waypoints if k_last + 1 < len(segs) else []
        sc.retreat = _arm_keys(after, last.arm)[:3]
        if sc.release is not None:
            pose_frame(backend, scene_qpos[last.t1])
            sc.goal = _goal(family, backend, meta, sc.release)
        sc.frames = (segs[k].t0, last.t1)
        sc.start_frame = int(t_open[-1])
        out.append(sc)
        i += 1
    return out, why
