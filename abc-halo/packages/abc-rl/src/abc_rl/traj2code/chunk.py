"""Cut an expert track into named phases of timed key poses, and the phases into cells.

Events come from the commanded gripper channel (the teleoperator's trigger
pre-shapes the fingers, so "closed" means a command near 0): each closed run of
an arm is one grip of the object that moves with that tool while it lasts.
Around every grip the arm's motion is named by what it achieves:

    approach -> descend -> close -> lift -> carry -> (hold) -> release(place|handoff|throw) -> retreat

A grip whose object another gripper already holds is an ``exchange`` (the
receiver's approach and descent are then ``reach``/``meet``); the giver keeps
the object (``hold``) until it opens. Key poses inside a phase are the points a
Ramer-Douglas-Peucker fit keeps on position plus weighted rotation, so the
straight-line segments between them stay within ``tol_m`` of the expert path.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .expert import ARMS, ExpertTrack

_MIN_RUN = 3  # frames: shorter closed runs are trigger noise
_MERGE_GAP = 6  # frames: re-closing within this is one grip
_PLATEAU = 0.02  # the measured opening falls less than this over _STALL frames: fingers stopped
_STALL = 3
_MOVE_M = 0.03  # an object moved at least this much during a grip is the held one
_NEAR_M = 0.12  # and was this close to the tool when the grip started
_DESCEND_M = 0.06  # the last stretch of an approach before a close
_LIFT_M = 0.04  # rise that ends a lift
_THROW_SPEED_M_S = 0.35  # tool speed at the opening frame above which a release is a throw
_RETREAT_M = 0.10  # path kept after a release (the rest returns the arm to rest)


@dataclass
class Grip:
    """One closed run of one arm: frames ``[start, end)`` and the object it moved."""

    arm: str
    start: int
    end: int
    obj: str | None
    #: The other arm already held ``obj`` when this grip started (a receiver's grip).
    receives: bool = False
    #: The other arm took ``obj`` over during this grip (a giver's grip).
    gives: bool = False


@dataclass
class KeyPose:
    t: int
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    #: The expert's commanded finger opening at this frame (pre-shaping while open).
    grip: float = 1.0


@dataclass
class Phase:
    """A named stretch of one arm's motion ending in a pose (and a gripper change)."""

    name: str
    arm: str
    t0: int
    t1: int
    keys: list[KeyPose]
    #: Gripper command at the end of the phase; None leaves it as it is.
    grip: float | None = None
    obj: str | None = None
    #: What the phase's last pose is defined by: "free" (a chosen point), "object" (a spot
    #: on an object seen in the image), "goal" (a spot on the goal: bin, box, table side,
    #: next to a reference object) or "other_arm" (relative to the other gripper).
    anchor: str = "free"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    runs = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] < _MERGE_GAP:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= _MIN_RUN]


def grips(tr: ExpertTrack, *, start: str = "stall") -> list[Grip]:
    """Every grip of both arms in start order, with the object each one moved.

    ``start``: "command" starts a grip where the command reaches "closed"; "stall" where
    the measured opening then stops falling (the fingers met the object)."""
    out = []
    for arm in ARMS:
        for a, b in _runs(tr.closed(arm)):
            # The fingers keep closing (and the expert keeps descending) after the command
            # reaches "closed": the grip starts where the measured opening stops falling.
            state = tr.grip_state[arm][a:b]
            stalled = np.flatnonzero(state[:-_STALL] - state[_STALL:] < _PLATEAU)
            if start == "stall" and len(stalled):
                a += int(stalled[0])
            best, best_move = None, _MOVE_M
            for name, xyz in tr.objects.items():
                near = float(np.linalg.norm(xyz[a] - tr.pos[arm][a]))
                move = float(np.linalg.norm(xyz[min(b, len(tr) - 1)] - xyz[a]))
                move = max(move, float(np.max(np.linalg.norm(xyz[a:b] - xyz[a], axis=1))))
                if near < _NEAR_M and move > best_move:
                    best, best_move = name, move
            out.append(Grip(arm, a, b, best))
    out.sort(key=lambda g: g.start)
    for g in out:
        for h in out:
            if h is g or h.arm == g.arm or g.obj is None or h.obj != g.obj:
                continue
            # The receiver's command often reaches "closed" just as the giver opens.
            if h.start < g.start <= h.end + _MERGE_GAP:
                g.receives, h.gives = True, True
    return out


def _rotation_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    d = abs(float(np.dot(q1, q2)))
    return 2.0 * math.acos(min(1.0, d))


def _slerp(q1: np.ndarray, q2: np.ndarray, s: float) -> np.ndarray:
    d = float(np.dot(q1, q2))
    if d < 0:
        q2, d = -q2, -d
    if d > 0.9995:
        q = q1 + s * (q2 - q1)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - s) * th) * q1 + math.sin(s * th) * q2) / math.sin(th)


def fit_keys(
    pos: np.ndarray, quat: np.ndarray, t0: int, t1: int, *, tol_m: float, rot_w_m: float
) -> list[int]:
    """Frames in ``[t0, t1]`` kept by RDP: deviation = position error + ``rot_w_m`` x rotation
    error (rad) of the frame from linear/slerp interpolation between kept neighbours."""
    keep = {t0, t1}
    stack = [(t0, t1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        ts = np.arange(i + 1, j)
        s = (ts - i) / (j - i)
        lin = pos[i] + s[:, None] * (pos[j] - pos[i])
        dev = np.linalg.norm(pos[ts] - lin, axis=1)
        dev += rot_w_m * np.array(
            [
                _rotation_angle(quat[t], _slerp(quat[i], quat[j], float(sk)))
                for t, sk in zip(ts, s, strict=True)
            ]
        )
        k = int(np.argmax(dev))
        if dev[k] > tol_m:
            m = int(ts[k])
            keep.add(m)
            stack += [(i, m), (m, j)]
    return sorted(keep)


def _keys(
    tr: ExpertTrack, arm: str, t0: int, t1: int, tol_m: float, rot_w_m: float
) -> list[KeyPose]:
    idx = fit_keys(tr.pos[arm], tr.quat[arm], t0, t1, tol_m=tol_m, rot_w_m=rot_w_m)
    return [
        KeyPose(
            t,
            tuple(float(v) for v in tr.pos[arm][t]),
            tuple(float(v) for v in tr.quat[arm][t]),
            float(tr.grip_cmd[arm][t]),
        )
        for t in idx[1:]
    ]


def _speed(tr: ExpertTrack, arm: str, t: int) -> float:
    a, b = max(0, t - 2), min(len(tr) - 1, t + 2)
    return float(np.linalg.norm(tr.pos[arm][b] - tr.pos[arm][a]) / max(1, b - a) * 30.0)


def _moving_start(tr: ExpertTrack, arm: str, t0: int, t1: int) -> int:
    """First frame in ``[t0, t1)`` from which the tool has moved 1 cm (skips idle frames)."""
    d = np.linalg.norm(tr.pos[arm][t0:t1] - tr.pos[arm][t0], axis=1)
    moved = np.flatnonzero(d > 0.01)
    return t0 + max(0, int(moved[0]) - 1) if len(moved) else t1


def phases(
    tr: ExpertTrack, *, tol_m: float = 0.015, rot_w_m: float = 0.05, grip_start: str = "stall"
) -> list[Phase]:
    """Named phases of both arms, ordered by the frame at which each one ends."""
    gs = grips(tr, start=grip_start)
    out: list[Phase] = []
    T = len(tr)
    for arm in ARMS:
        mine = [g for g in gs if g.arm == arm]
        free_from = 0
        for g in mine:
            s, e = g.start, min(g.end, T - 1)
            a0 = _moving_start(tr, arm, free_from, s)
            if a0 < s:
                d = np.linalg.norm(tr.pos[arm][a0:s] - tr.pos[arm][s], axis=1)
                far = np.flatnonzero(d >= _DESCEND_M)
                td = a0 + int(far[-1]) if len(far) else a0
                first, last = ("reach", "meet") if g.receives else ("approach", "descend")
                if td > a0:
                    out.append(
                        Phase(
                            first, arm, a0, td, _keys(tr, arm, a0, td, tol_m, rot_w_m), 1.0, g.obj
                        )
                    )
                anchor = "other_arm" if g.receives else "object"
                out.append(
                    Phase(
                        last, arm, td, s, _keys(tr, arm, td, s, tol_m, rot_w_m), 1.0, g.obj, anchor
                    )
                )
            out.append(
                Phase(
                    "exchange" if g.receives else "close",
                    arm,
                    s,
                    s,
                    [],
                    0.0,
                    g.obj,
                    "other_arm" if g.receives else "object",
                )
            )
            # Held: lift, then carry to where the object is handed over or let go.
            handoff = next(
                (
                    h.start
                    for h in gs
                    if h.arm != arm
                    and h.obj == g.obj
                    and h.receives
                    and s < h.start <= e + _MERGE_GAP
                ),
                None,
            )
            if handoff is not None:
                handoff = min(handoff, e)
            carry_end = handoff if handoff is not None else e
            rise = np.flatnonzero(tr.pos[arm][s:carry_end, 2] - tr.pos[arm][s, 2] >= _LIFT_M)
            tl = s + int(rise[0]) if len(rise) and not g.receives else s
            if tl > s:
                out.append(
                    Phase("lift", arm, s, tl, _keys(tr, arm, s, tl, tol_m, rot_w_m), None, g.obj)
                )
            if carry_end > tl:
                anchor = "free" if handoff is not None else "goal"
                out.append(
                    Phase(
                        "carry",
                        arm,
                        tl,
                        carry_end,
                        _keys(tr, arm, tl, carry_end, tol_m, rot_w_m),
                        None,
                        g.obj,
                        anchor,
                    )
                )
            if handoff is not None and e > handoff:
                out.append(Phase("hold", arm, handoff, e, [], None, g.obj))
            kind = (
                "handoff"
                if g.gives
                else ("throw" if _speed(tr, arm, e) > _THROW_SPEED_M_S else "place")
            )
            out.append(Phase("release", arm, e, e, [], 1.0, g.obj, extra={"kind": kind}))
            # Retreat: the first stretch after opening, up to _RETREAT_M of path.
            nxt = next((h.start for h in mine if h.start > g.start), T - 1)
            path = np.r_[
                0.0, np.cumsum(np.linalg.norm(np.diff(tr.pos[arm][e : nxt + 1], axis=0), axis=1))
            ]
            over = np.flatnonzero(path >= _RETREAT_M)
            tr_end = e + int(over[0]) if len(over) else nxt
            if tr_end > e:
                out.append(
                    Phase(
                        "retreat",
                        arm,
                        e,
                        tr_end,
                        _keys(tr, arm, e, tr_end, tol_m, rot_w_m),
                        None,
                        g.obj,
                    )
                )
            free_from = tr_end
    # At an equal end frame a motion comes before the gripper event it leads to, and a
    # receiver closes before the giver opens.
    order = {"exchange": 0, "close": 0, "release": 1}
    out.sort(key=lambda p: (p.t1, p.t0 == p.t1, order.get(p.name, 0), p.t0))
    return out


def cells(ph: list[Phase]) -> list[list[Phase]]:
    """Group phases into cells: a cell ends after each gripper change (close, exchange,
    release), the way the task would be written one checked step at a time."""
    out: list[list[Phase]] = []
    cur: list[Phase] = []
    for p in ph:
        if p.name == "hold":
            continue
        cur.append(p)
        if p.name in ("close", "exchange", "release"):
            out.append(cur)
            cur = []
    if cur:
        if out:
            out[-1] += cur
        else:
            out.append(cur)
    return out


def summary(tr: ExpertTrack, ph: list[Phase]) -> dict[str, Any]:
    """Counts for the chunk record: grips, phases by name, keys, release kinds."""
    names: dict[str, int] = {}
    for p in ph:
        names[p.name] = names.get(p.name, 0) + 1
    return {
        "frames": len(tr),
        "phases": names,
        "keys": sum(len(p.keys) for p in ph),
        "release_kinds": [p.extra.get("kind") for p in ph if p.name == "release"],
        "objects": sorted({p.obj for p in ph if p.obj}),
    }


@dataclass
class Segment:
    """Both arms' motion between two gripper events, as one timed waypoint list.

    ``waypoints[i]`` maps each moving arm to its key pose at frame ``frames[i]``; an arm
    with no phase over a frame holds. ``events`` are the gripper changes at ``t1``
    (close, exchange, release), ``phases`` every phase that overlaps the segment.
    """

    t0: int
    t1: int
    frames: list[int]
    waypoints: list[dict[str, KeyPose]]
    events: list[Phase]
    phases: list[Phase]

    @property
    def names(self) -> list[str]:
        return [f"{p.arm} {p.name}" for p in self.phases]


_MOTION = ("approach", "descend", "reach", "meet", "lift", "carry", "retreat")


def segments(tr: ExpertTrack, ph: list[Phase]) -> list[Segment]:
    """Cut both arms' phases at every gripper event into synchronous segments."""
    events = sorted({p.t1 for p in ph if p.name in ("close", "exchange", "release")})
    bounds = [0, *events]
    out = []
    for t0, t1 in zip(bounds[:-1], bounds[1:], strict=True):
        moving = [p for p in ph if p.name in _MOTION and p.t0 < t1 and p.t1 > t0]
        frames = sorted(
            {k.t for p in moving for k in p.keys if t0 < k.t <= t1} | ({t1} if moving else set())
        )
        wps = []
        for t in frames:
            wp = {}
            for p in moving:
                if p.t0 < t <= p.t1:
                    wp[p.arm] = KeyPose(
                        t,
                        tuple(float(v) for v in tr.pos[p.arm][t]),
                        tuple(float(v) for v in tr.quat[p.arm][t]),
                        float(tr.grip_cmd[p.arm][t]),
                    )
            if wp:
                wps.append(wp)
        frames = [next(iter(w.values())).t for w in wps]
        evs = [p for p in ph if p.name in ("close", "exchange", "release") and p.t1 == t1]
        out.append(Segment(t0, t1, frames, wps, evs, moving + evs))
    # Motion after the last event (retreats) joins the last segment.
    tail = [p for p in ph if p.name in _MOTION and p.t1 > bounds[-1]]
    if tail:
        t0, t1 = bounds[-1], max(p.t1 for p in tail)
        frames = sorted({k.t for p in tail for k in p.keys if k.t > t0})
        wps = [
            {
                p.arm: KeyPose(
                    t,
                    tuple(float(v) for v in tr.pos[p.arm][t]),
                    tuple(float(v) for v in tr.quat[p.arm][t]),
                    1.0,
                )
                for p in tail
                if p.t0 < t <= p.t1
            }
            for t in frames
        ]
        out.append(Segment(t0, t1, frames, [w for w in wps if w], [], tail))
    return out
