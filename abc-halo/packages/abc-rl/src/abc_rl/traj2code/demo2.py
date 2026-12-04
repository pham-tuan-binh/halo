"""Demonstrator for ``traj-v2``: a recording becomes a short program on five SDK calls.

Cells act only through ``robot.look`` (+ ``show``), ``robot.state()``, a one-arm
``robot.move`` (position, or a ``Pose`` where the orientation matters; a duration
for a slow carry), ``robot.gripper`` and ``done`` (``ATOMIC``). Everything else is
plain Python the demonstration writes: arithmetic on its readings, an image map,
branches, and a few small functions composed from those calls, named differently
per episode. Nothing in a cell encodes where the expert's hand was: from the
recording only discrete and scalar choices are taken (``decide``), quantised and
stated in task terms. Readings, checks and records are ``demo.TrajDemonstrator``'s.
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from ..rung_scene import _corners_world, _subtree_geoms
from ..teacher.cells import CLOSE_MARK, CORRECT_MARK, Reading, Readings
from .demo import _EMPTY_GAP_M, _PLACE_OFFSET_MAX_PX, TrajDemonstrator, _axes, _grid, _Sighting
from .script import Script

#: The only robot-facing calls a ``traj-v2`` cell makes.
ATOMIC = ("robot.look", "show", "robot.state", "robot.move", "robot.gripper", "done")
#: Per-episode names of the functions a demonstration composes (one drawn from each).
_NAMES: dict[str, tuple[str, ...]] = {
    "where": ("where", "tool_at", "pos_of"),
    "gap": ("gap", "finger_gap", "opening"),
    "snap": ("snap", "look_log", "sight"),
    "fit": ("fit_map", "calibrate", "image_map"),
    "to_ws": ("to_ws", "to_table", "image_to_xy"),
    "off_ws": ("offset_ws", "rel_to_xy", "step_from"),
    "app": ("approach_dir", "app_vec", "approach_of"),
    "pose": ("grip_pose", "tool_q", "orient"),
    "fq": ("frame_q", "quat_of", "axes_q"),
    "rot": ("rot", "rot_of", "R_of"),
    "go": ("go", "move_to", "goto", "reach"),
    "log": ("log", "seen", "track"),
    "pix": ("pix", "img_pts", "uv"),
    "target": ("TARGET", "SPOT", "OBJ"),
}
_HOLD_SPEED = (0.06, 0.08, 0.1)  # m/s while holding
_ELONGATED = 1.5  # footprint aspect ratio above which a long axis is stated (teacher.truth)
_PROBE_RISE_M = 0.08


def _q15(deg: float) -> int:
    return int(round(deg / 15.0) * 15)


def _orient_np(tilt: float, az: float, roll: float) -> tuple[np.ndarray, np.ndarray]:
    """Approach and closing vectors of the cell function ``tool_pose`` (same arithmetic)."""
    t, a, r = (math.radians(v) for v in (tilt, az, roll))
    ap = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)])
    c0 = np.array([-math.sin(a), math.cos(a), 0.0])
    return ap, math.cos(r) * c0 + math.sin(r) * np.cross(ap, c0)


def canon(A: Any, C: Any, ref_deg: float = 0.0) -> tuple[int, int, int]:
    """(tilt from vertical, azimuth relative to ``ref_deg``, finger roll) of a tool orientation
    on a 15-degree grid (45-degree steps lost two thirds of the noise-free hand-overs)."""
    A = np.asarray(A, float) / np.linalg.norm(A)
    C = np.asarray(C, float)
    tilt = int(min(90, round(math.degrees(math.acos(float(np.clip(-A[2], -1, 1)))) / 15.0) * 15))
    if tilt == 0:
        az = math.degrees(math.atan2(-C[0], C[1]))
    else:
        az = math.degrees(math.atan2(A[1], A[0]))
    az_rel = _q15(az - ref_deg)
    ap, c0 = _orient_np(tilt, ref_deg + az_rel, 0.0)
    r = math.degrees(math.atan2(float(np.cross(ap, c0) @ C), float(c0 @ C)))
    return tilt, az_rel, _q15(r) % 360  # a half turn of the fingers is not the same grasp


def _rot(q: Any) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rz(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _snap(v: float, step: float) -> float:
    return round(round(float(v) / step) * step, 2)


def decide(sc: Script, geo: dict[str, Any] | None = None) -> dict[str, Any]:
    """The plan's discrete and scalar choices, quantised, from one per-object script; with
    ``geo`` (``scene_geometry`` of the start) the grasp is relative to the object's footprint
    axis and top centre and the release to the goal's top centre, as the cells read them."""
    if geo is None:
        ref = math.degrees(sc.axis_yaw) if sc.axis_yaw is not None else 0.0
    else:
        ref = geo["yaw"] if geo["yaw"] is not None else 0.0
    held = [wp[sc.arm] for wp in sc.held if sc.arm in wp]
    top = max(held, key=lambda k: k.pos[2]) if held else None
    out: dict[str, Any] = {
        "arm": sc.arm,
        "grasp": canon(sc.approach, sc.closing, ref),
        "relative_to_axis": (sc.axis_yaw if geo is None else geo["yaw"]) is not None,
        "lift": float(
            np.clip(_snap((top.pos[2] if top else 0.2) - sc.grasp.pos[2], 0.05), 0.1, 0.25)
        ),
    }
    if sc.receiver and sc.meet is not None and held:
        g = held[-1]
        # The held object's frame at the exchange: the giver's rotation since it closed,
        # applied to the axis frame read at the grasp (origin at the giver's tool).
        Rf = _rot(g.quat) @ _rot(sc.grasp.quat).T @ _rz(ref)
        a = Rf.T @ _axes(sc.meet.quat)[0]
        rel = Rf.T @ (np.asarray(sc.meet.pos) - np.asarray(g.pos))
        out.update(
            meet=[_snap(v, 0.05) for v in g.pos],
            give=canon(*_axes(g.quat)),
            take="below" if a[2] > 0.7 else "above" if a[2] < -0.7 else "side",
            s=_snap(rel[0], 0.02),
            depth=_snap(rel[2], 0.01),
            slant=_q15(math.degrees(math.asin(float(np.clip(a[0], -1, 1))))),
            dip=_q15(math.degrees(math.asin(float(np.clip(-_axes(sc.meet.quat)[0][2], -1, 1))))),
        )
    elif top is not None:
        out["carry_pose"] = canon(*_axes(top.quat))
        out["carry_z"] = _snap(top.pos[2], 0.05)
    if sc.release is not None:
        if sc.goal is None:
            p = sc.release.pos
            out["far"] = [_snap(p[0], 0.05), _snap(p[1], 0.05), max(0.02, _snap(p[2], 0.01))]
        else:
            out["drop"] = sc.release_kind == "throw"
            out["release_dz"] = (
                0.1 if out["drop"] else _snap(sc.release.pos[2] - sc.goal.top_z_m, 0.01)
            )
            out["release_pose"] = canon(*_axes(sc.release.quat))
    if geo is not None:
        v = _rz(-ref) @ np.r_[np.asarray(sc.grasp.pos[:2]) - geo["centre"], 0.0]
        out["grasp_ofs"] = [_snap(v[0], 0.01), _snap(v[1], 0.01)]  # along, across the axis
        out["below"] = round(round((geo["top"] - sc.grasp.pos[2]) * 200) / 200, 3)
        if sc.goal is not None and geo.get("goal_centre") is not None and not out.get("drop"):
            d = np.asarray(sc.goal.spot[:2]) - geo["goal_centre"]
            out["release_ofs"] = [_snap(d[0], 0.01), _snap(d[1], 0.01)]
            out["release_dz"] = _snap(sc.release.pos[2] - geo["goal_top"], 0.01)
    return out


def body_box(backend: Any, body: int) -> tuple[np.ndarray, np.ndarray]:
    """Workspace corners of a body's subtree geoms (8 per geom) and the frame origin offset."""
    m, d = backend.sim.model, backend.sim.data
    origin = np.asarray(backend.world_to_W(np.zeros(3)), float)
    return _corners_world(m, d, _subtree_geoms(m, body)) + origin, origin


def scene_geometry(backend: Any, sc: Script, project: Any) -> dict[str, Any]:
    """What the cells read, in ``teacher.truth``'s convention: the object's box top centre and
    top height, its footprint long axis (yaw in [-90, 90) and image angle, degrees
    counter-clockwise from the image horizontal with y up, in [0, 180)), and the goal's box
    top centre and top height."""
    m = backend.sim.model
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, sc.obj)
    c, _ = body_box(backend, int(m.jnt_bodyid[jid]))
    lo, hi = c.min(0), c.max(0)
    centre, top = (lo[:2] + hi[:2]) / 2.0, float(hi[2])
    xy = c[:, :2] - c[:, :2].mean(0)
    vals, vecs = np.linalg.eigh(np.cov(xy.T))
    ratio = float(math.sqrt(max(vals[1], 1e-12) / max(vals[0], 1e-12)))
    yaw = angle = None
    if ratio >= _ELONGATED:
        ax = vecs[:, 1]
        yaw = (math.degrees(math.atan2(ax[1], ax[0])) + 90.0) % 180.0 - 90.0
        p0 = np.r_[c[:, :2].mean(0), top]
        a = np.asarray(project(p0 + 0.03 * np.r_[ax, 0.0]))
        b = np.asarray(project(p0 - 0.03 * np.r_[ax, 0.0]))
        angle = math.degrees(math.atan2(-(a - b)[1], (a - b)[0])) % 180.0
    out = {"centre": centre, "top": top, "yaw": yaw, "angle": angle, "ratio": ratio}
    if sc.goal is not None:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, sc.goal.body)
        if bid >= 0:
            g, _ = body_box(backend, bid)
            out["goal_centre"] = (g.min(0)[:2] + g.max(0)[:2]) / 2.0
            out["goal_top"] = float(g.max(0)[2])
    return out


def _words(tilt: int, az: int, roll: int, ref: str) -> str:
    head = (
        "straight down"
        if tilt == 0
        else f"tilted {tilt} degrees from vertical toward {az} degrees from {ref}"
    )
    fingers = "fingers across" if roll == 0 else f"fingers turned {roll} degrees"
    return f"{head}, {fingers}"


class GoalDemonstrator(TrajDemonstrator):
    """``TrajDemonstrator`` whose cells use only ``ATOMIC`` calls (see the module docstring)."""

    name = "traj2code-v2"

    def reset(self, observation: Any) -> None:
        super().reset(observation)
        rng = self.rng
        self.h = {k: str(rng.choice(v)) for k, v in _NAMES.items()}
        self.speed = float(rng.choice(_HOLD_SPEED))
        self.kw = bool(rng.random() < 0.5)  # keyword or positional arguments
        plan = {k: v for k, v in self.config.plan.items() if k != "goal_spot_offset"}
        self.geo = scene_geometry(self.backend, self.sc, self._project)
        self.metadata["episode"]["decisions"] = self.decisions = {
            **decide(self.sc, self.geo),
            **plan,
        }
        self.metadata["episode"]["geometry"] = {
            k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in self.geo.items()
        }
        self.metadata["episode"]["style"].update(names=dict(self.h), hold_speed=self.speed)
        self.other = "right" if self.arm == "left" else "left"

    # ------------------------------------------------------------------ composed functions
    def _functions(self) -> list[str]:
        h = self.h
        w, snap, go, log, pix = h["where"], h["snap"], h["go"], h["log"], h["pix"]
        L = [
            f"ARM, OTHER = {self.arm!r}, {self.other!r}",
            f"HOLD = {self.speed:g}  # m/s while holding something",
            f"{log}, {pix} = [], {{}}  # tool position at each look; the gripper's pixel in it",
            f"def {w}(arm=ARM):",
            "    return np.array(getattr(robot.state(), arm).pose.position, float)",
            f"def {h['gap']}(arm=ARM):  # metres between the fingers",
            "    return getattr(robot.state(), arm).gripper_width_m",
            f"def {snap}(label=None):",
            f"    {log}.append(tuple({w}()))",
        ]
        if self.interface.gripper_by != "eye":
            L += [
                "    img = robot.look('top')",
                "    m = marker_position(img, ARM)",
                "    if m is not None:",
                f"        {pix}[len({log}) - 1] = m",
                "    if label:",
                "        show(img, label)",
            ]
        else:
            L += ["    if label:", "        show(robot.look('top'), label)"]
        L += [
            f"def {h['fit']}(n):",
            f"    k = sorted(i for i in {pix} if i < n)",
            f"    X, U = np.array([{log}[i] for i in k], float), np.array([{pix}[i] for i in k], float)",
            "    return np.linalg.lstsq(X[:-1] - X[-1], U[:-1] - U[-1], rcond=None)[0].T",
            f"def {h['to_ws']}(p, z, i):  # image point p at height z, against look i",
            f"    d = np.asarray(p, float) - np.asarray({pix}[i], float) - J[:, 2] * (z - {log}[i][2])",
            f"    return np.asarray({log}[i][:2], float) + np.linalg.solve(J[:, :2], d)",
            f"def {h['off_ws']}(rel, z, at):  # image offset from the gripper (at `at`) -> table xy",
            "    return np.linalg.solve(J[:, :2], np.asarray(rel, float) - J[:, 2] * (z - at[2]))",
            f"def {h['app']}(tilt, az):",
            "    t, a = math.radians(tilt), math.radians(az)",
            "    return np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)])",
            f"def {h['rot']}(q):",
            "    w, x, y, z = q",
            "    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])",
            f"def {h['fq']}(ap, cl):  # quaternion of the gripper frame: approach along z, fingers close along y",
            "    R = np.column_stack([np.cross(cl, ap), cl, ap])",
            "    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2",
            "    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])",
            "    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])",
            "    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])",
            "    return (w, x, y, z)",
            f"def {h['pose']}(tilt, az, roll=0):  # tilted toward azimuth az, fingers turned by roll",
            f"    ap, a, r = {h['app']}(tilt, az), math.radians(az), math.radians(roll)",
            "    c = np.array([-math.sin(a), math.cos(a), 0.0])",
            f"    return {h['fq']}(ap, math.cos(r) * c + math.sin(r) * np.cross(ap, c))",
            f"def {go}(p, arm=ARM, q=None, speed=None):  # one arm to one target; the orientation goes if out of reach",
            f"    kw = {{'duration': max(0.5, float(np.linalg.norm(np.asarray(p) - {w}(arm))) / speed)}} if speed else {{}}",
            "    try:",
            "        return robot.move(**{arm: tuple(map(float, p)) if q is None else Pose(tuple(map(float, p)), tuple(q))}, **kw)",
            "    except UnreachableError:",
            "        return robot.move(**{arm: tuple(map(float, p))}, **kw)",
        ]
        return L

    def _q_now(self, arm_expr: str) -> str:
        return f"getattr(robot.state(), {arm_expr}).pose.quat"

    # ------------------------------------------------------------------ readings (teacher.truth)
    def _obj_xyz(self) -> tuple[float, float, float]:
        c = self.geo["centre"]
        return float(c[0]), float(c[1]), self.geo["top"]

    def _goal_xyz(self) -> tuple[float, float, float]:
        c = self.geo["goal_centre"]
        return float(c[0]), float(c[1]), self.geo["goal_top"]

    def _read_offset_to(self, idx: int, xyz: Any) -> Reading | None:
        """Target minus gripper in look ``idx``, both on the 0-1000 grid (integers)."""
        s = self.sightings[idx]
        t = np.asarray(self._project(xyz))
        if np.hypot(*(t - np.asarray(s.truth_uv))) > self.config.noise.offset_max_px:
            return None
        noisy = np.asarray(s.truth_uv) + self.noise.read_offset(tuple(t - np.asarray(s.truth_uv)))
        g = self.interface.to_coords(tuple(s.truth_uv))
        tv, nv = self.interface.to_coords(tuple(t)), self.interface.to_coords(tuple(noisy))
        return Reading(
            f"offset_{idx}", "offset", (nv[0] - g[0], nv[1] - g[1]), (tv[0] - g[0], tv[1] - g[1])
        )

    def _read_angle(self) -> Reading:
        truth = self.geo["angle"]
        v = round(truth + float(self.rng.normal(0.0, self.config.axis_sigma_deg))) % 180
        return Reading("axis_deg", "height", (float(v),), (truth,))

    # ------------------------------------------------------------------ turns
    def _turn_probe(self, obs: Any, r: Readings) -> tuple[str, str]:
        h = self.h
        top = self._read_height("top_z", self.geo["top"])
        self.top_read = top.value[0]
        wh = _grid(max(float(self.rng.uniform(0.10, 0.14)), self.top_read + 0.06))
        self.params["work_h_m"] = wh
        self.derived.append(wh)
        off, steps = self._probe_steps(wh)
        # Look B is taken higher up, so the map also learns how height moves the image.
        start = np.asarray(self._tool(self.arm)) + [off[0], off[1], 0.0]
        start[2] = wh
        for rise in (_PROBE_RISE_M, 0.05, 0.0):
            b = start + [steps[0][0], steps[0][1], rise]
            if rise == 0.0 or self._reachable(
                [tuple(start), tuple(b), tuple(b + [steps[1][0], steps[1][1], -rise])]
            ):
                break
        self.rise = rise
        steps = [(steps[0][0], steps[0][1], rise), (steps[1][0], steps[1][1], -rise)]
        scale = float(self.config.inject.get("first_misread", 1.0))
        t = self._read_point("target", self._obj_xyz(), "object:target", scale)
        home = self._read_gripper(0) if self.interface.gripper_by == "eye" else None
        lines = [
            "# Functions for the rest of the task, then a probe of the camera with known moves."
        ]
        lines += self._functions()
        lines.append(f"{h['target']} = {r.slot(t)}  # the {self.sc.noun}'s top centre, first image")
        lines.append(f"{h['snap']}()")
        if home is not None:
            lines.append(f"{h['pix']}[0] = {r.slot(home)}  # gripper in the first image")
        lines += [
            "robot.gripper(**{ARM: 1.0})",
            f"{h['go']}(({h['log']}[0][0] + {off[0]:g}, {h['log']}[0][1] + {off[1]:g}, {wh:g}))",
            f"{h['snap']}('A')",
            f"{h['go']}({h['where']}() + {list(steps[0])})",
            f"{h['snap']}('B')",
            f"{h['go']}({h['where']}() + {list(steps[1])})",
            f"{h['snap']}()",
            f"print('{h['log']}:', np.round({h['log']}, 3).tolist())",
        ]
        side = "left" if self.geo["centre"][1] > 0 else "right"
        see = f"The {self.sc.noun} is at {self._coords(t.value)} in the top view, on the {side} side: the {self.arm} arm picks it."
        if home is not None:
            see += f" The {self.arm} gripper is at {self._coords(home.value)}."
        plan = " ".join(
            [
                see,
                self.say.pick(
                    [
                        "This cell writes a few functions from look, state, move and gripper (positions, the image map, gripper orientations, a guarded one-arm move), then probes the camera with known moves.",
                        "First some small functions on top of the robot calls, then a probe: known moves, one image each.",
                    ]
                ),
                f"Its top is {self.top_read * 100:.1f} cm up, so the probe runs at {wh * 100:.0f} cm"
                + (
                    f" (look B {rise * 100:.0f} cm higher, to see what height does to the image)"
                    if rise
                    else ""
                )
                + " and ends just short of it.",
            ]
        )
        self.phase = "approach"
        return plan, r.fill("\n".join(lines)) + "\n"

    def _turn_approach(self, obs: Any, r: Readings) -> tuple[str, str]:
        h, d = self.h, self.decisions
        if len(self.sightings) < 4:
            return self._honest_stop("The probe did not finish, so I have no image map.")
        unaided = self.interface.gripper_by == "eye"
        grips = {i: self._read_gripper(i) for i in range(1, 4)} if unaided else {}
        topr = self._read_height("top_z", self.geo["top"])
        axis = self._read_angle() if self.geo["yaw"] is not None else None
        rel = (
            self._read_offset_to(3, self._obj_xyz())
            if self.config.offset_readings and not self.config.inject.get("stale")
            else None
        )
        tilt, az, roll = d["grasp"]
        along, across = d["grasp_ofs"]
        hh, ww = self.interface.image_size
        lines = [f"{h['pix']}[{i}] = {r.slot(g)}" for i, g in sorted(grips.items())]
        lines += [f"TOP = {r.slot(topr)}  # its top, judged", f"J = {h['fit']}(4)"]
        ref = f"{h['log']}[3]"
        if rel is not None:
            lines += [
                f"rel = {r.slot(rel)}  # its top centre minus the gripper, latest view",
                f"c = 0.75 * (np.asarray({ref}[:2]) + {h['off_ws']}(rel, TOP, {ref})) + 0.25 * {h['to_ws']}({h['target']}, TOP, 3)",
            ]
        else:
            lines.append(f"c = {h['to_ws']}({h['target']}, TOP, 3)")
        if axis is not None:
            lines += [
                f"AXIS = {r.slot(axis)}  # its long axis in the image, degrees counter-clockwise from horizontal",
                f"d = np.linalg.solve(J[:, :2], [math.cos(math.radians(AXIS)) * 1000 / {ww}, -math.sin(math.radians(AXIS)) * 1000 / {hh}])",
                "axis = (math.degrees(math.atan2(d[1], d[0])) + 90) % 180 - 90  # on the table",
            ]
            how = f"grasped {_words(tilt, az, roll, 'its long axis')}"
            where = f"{abs(along) * 100:.0f} cm {'along' if along >= 0 else 'back along'} its axis and {abs(across) * 100:.0f} cm across it from the centre"
        else:
            lines.append("axis = 0  # no long axis: the grasp yaw is a free choice")
            how = f"not elongated, so I grasp it {_words(tilt, az, roll, 'the +x axis')}"
            where = f"{along * 100:.0f} cm in x and {across * 100:.0f} cm in y from the centre"
        pre = _grid(self.sc.pre_dist_m)
        go = (
            f"{h['go']}(G - {pre:g} * A, q=Q)" if self.kw else f"{h['go']}(G - {pre:g} * A, ARM, Q)"
        )
        lines += [
            "a = math.radians(axis)",
            f"GOFS = np.array([{along:g} * math.cos(a) - {across:g} * math.sin(a), {along:g} * math.sin(a) + {across:g} * math.cos(a)])  # where on it to grasp",
            f"GZ = TOP - {d['below']:g}  # grasp height",
            f"Q, A = {h['pose']}({tilt}, axis + {az}, {roll}), {h['app']}({tilt}, axis + {az})",
            "G = np.array([*(c + GOFS), GZ])",
            f"robot.gripper(**{{ARM: {self.sc.preshape:.1f}}})",
            go + "  # stop short, back along the approach",
            f"{h['snap']}()",
            "print('grasp', np.round(G, 3).tolist())",
        ]
        self.pre = pre
        seen = (
            f"The gripper reads {', '.join(self._coords(g.value) for _, g in sorted(grips.items()))} in A, B and the latest view. "
            if unaided
            else "marker_position logged the gripper in each image. "
        )
        if rel is not None:
            seen += f"Its top centre is ({rel.value[0]}, {rel.value[1]}) from the gripper tip, which I trust more than the absolute readings. "
        ax = f"Its long axis runs at {axis.value[0]:.0f} degrees in the image; " if axis else ""
        plan = (
            seen
            + f"Its top is {topr.value[0] * 100:.1f} cm up. "
            + ax
            + f"it is {how}, {where}, {d['below'] * 100:.1f} cm below the top. Fit the map, compute the grasp point, pre-open the fingers and stop {pre * 100:.0f} cm before it."
        )
        self.phase = "check"
        return plan, r.fill("\n".join(lines)) + "\n"

    def _turn_check(self, obs: Any, r: Readings) -> tuple[str, str]:
        h = self.h
        idx = len(self.sightings) - 1
        rel = self._read_offset_to(idx, self._obj_xyz()) if self.config.offset_readings else None
        tol = self.params["tol_m"]
        depth = self.params["depth_m"] + self.gz_extra
        ref = f"{h['log']}[{idx}]"
        target = None
        if (
            self.config.inject.get("first_misread", 1.0) != 1.0
            and "misread_fixed" not in self.events
        ):
            target = self._read_point("target", self._obj_xyz(), "object:target_fresh")
            self.events.append("misread_fixed")
        lines = []
        if rel is not None:
            lines.append(f"rel = {r.slot(rel)}  # its top centre minus the gripper tip")
            lines.append(f"err = {h['off_ws']}(rel, TOP, {ref}) + GOFS - {self.pre:g} * A[:2]")
            seen = f"Its top centre is ({rel.value[0]}, {rel.value[1]}) from the gripper tip."
        else:
            g = self._read_gripper(idx) if self.interface.gripper_by == "eye" else None
            if g is not None:
                lines.append(f"{h['pix']}[{idx}] = {r.slot(g)}")
            if target is not None:
                lines.append(f"{h['target']} = {r.slot(target)}  # read again")
            lines.append(
                f"err = {h['to_ws']}({h['target']}, TOP, {idx}) + GOFS - np.asarray({ref}[:2]) - {self.pre:g} * A[:2]"
            )
            seen = (
                f"The gripper reads {self._coords(g.value)}."
                if g
                else "marker_position gives the gripper."
            )
            if target is not None:
                seen += (
                    f" Its top centre is at {self._coords(target.value)}; my first reading was off."
                )
        lines += [
            "print(f'error {np.hypot(*err) * 100:.1f} cm')",
            f"if np.hypot(*err) < {tol:g}:",
            f"    print({CLOSE_MARK!r})",
            f"    G = np.array([{ref}[0] + err[0], {ref}[1] + err[1], 0]) + {self.pre:g} * A",
            f"    G[2] = max(0.005, GZ - {depth:g})  # a little below the planned height",
            f"    {h['go']}(G, q=Q)",
            "    robot.gripper(**{ARM: 0.0})",
            f"    print('finger gap (mm):', round({h['gap']}() * 1000, 1))",
            f"    GRASP_Q = {self._q_now('ARM')}  # the held object turns with this",
            "else:",
            f"    print({CORRECT_MARK!r})",
            f"    {h['go']}(np.asarray({ref}) + [err[0], err[1], 0], q=Q)",
            f"{h['snap']}()",
        ]
        plan = (
            seen
            + " "
            + self.say.pick(
                [
                    f"Under {tol * 100:.1f} cm of error I go in along the approach and close; otherwise one correction and another look.",
                    f"If the remaining error is below {tol * 100:.1f} cm: move in, close, read the finger gap. Else correct.",
                ]
            )
        )
        self.pending = "carry"
        return plan, r.fill("\n".join(lines)) + "\n"

    def _goal_target(self, r: Readings) -> tuple[list[str], str]:
        h, goal, d = self.h, self.sc.goal, self.decisions
        t = self._read_point("goal", self._goal_xyz(), "object:goal")
        gzr = self._read_height("goal_z", self.geo["goal_top"])
        ro = d.get("release_ofs", [0.0, 0.0])
        lines = [
            f"GOAL, GOAL_Z = {r.slot(t)}, {r.slot(gzr)}  # the {goal.kind}'s top centre in the latest image, its top judged",
            f"ROFS = np.array({list(ro)})  # where to let go, from that centre",
            f"R = np.array([*({h['to_ws']}(GOAL, GOAL_Z, 3) + ROFS), GOAL_Z + {d['release_dz']:g}])  # release point",
        ]
        what = {
            "bin": "the bin",
            "box": "the box",
            "reference": "the reference object",
        }.get(goal.kind, goal.kind)
        dz = d["release_dz"]
        words = (
            f"I read {what}'s top centre at {self._coords(t.value)}, its top {gzr.value[0] * 100:.1f} cm up; "
            f"I let go {ro[0] * 100:+.0f} cm in x and {ro[1] * 100:+.0f} cm in y from that centre, "
            f"{abs(dz) * 100:.0f} cm {'above' if dz >= 0 else 'below'} its top."
        )
        return lines, words

    def _take_lines(self) -> list[str]:
        """The receiver's grasp, computed from the giver's live pose, then the exchange."""
        h, d, o = self.h, self.decisions, self.other
        w, go, rot = h["where"], h["go"], h["rot"]
        side = 0.1 if self.arm == "left" else -0.1
        if d["take"] == "side":
            dirn = [
                f"h = (p - {w}(OTHER)) * [1, 1, 0]  # level, from the {o} gripper toward that point",
                f"d = h - [0, 0, np.linalg.norm(h) * math.tan(math.radians({d['dip']}))]  # dipping {d['dip']} degrees",
            ]
        else:
            up = 1.0 if d["take"] == "below" else -1.0
            dirn = [f"d = np.array([0, 0, {up:g}])  # from {d['take']}"]
        return [
            "a = math.radians(axis)",
            f"F = {rot}({self._q_now('ARM')}) @ {rot}(GRASP_Q).T @ {rot}((math.cos(a / 2), 0, 0, math.sin(a / 2)))  # the held object's axes now",
            f"x, p = F[:, 0], {w}() + F @ [{d['s']:g}, 0, {d['depth']:g}]  # where the {o} fingers close",
            *dirn,
            "d = d - (d @ x) * x",
            f"ap = math.cos(math.radians({d['slant']})) * d / np.linalg.norm(d) + math.sin(math.radians({d['slant']})) * x",
            "cl = np.cross(x, ap)",
            f"cl = cl / np.linalg.norm(cl) * np.sign(cl @ {rot}({self._q_now('OTHER')})[:, 1] + 1e-9)  # the nearer finger direction",
            f"QR = {h['fq']}(ap, cl)",
            "robot.gripper(**{OTHER: 0.8})",
            f"{go}(p - 0.05 * ap, OTHER, QR)",
            f"{go}(p, OTHER, QR, speed=HOLD)",
            "robot.gripper(**{OTHER: 0.0})",
            f"if {h['gap']}(OTHER) > 0.005:  # the {o} fingers stopped on it",
            "    robot.gripper(**{ARM: 1.0})",
            f"    {go}({w}() + [0, {side:g}, 0.05])",
            f"    print('the {o} gripper holds it')",
            "else:",
            f"    print('the {o} gripper missed; the {self.arm} one still holds it')",
        ]

    def _turn_carry(self, obs: Any, r: Readings) -> tuple[str, str]:
        gap = float(getattr(obs.robot_state, self.arm).gripper_width_m)
        if gap <= _EMPTY_GAP_M:
            return self._regrasp2(gap)
        h, d = self.h, self.decisions
        w, go = h["where"], h["go"]
        held = f"The fingers stopped {gap * 1000:.1f} mm apart: it is held."
        if "take" in d:
            give = d["give"]
            lines = [
                f"{go}({w}() + [0, 0, {d['lift']:g}], q={self._q_now('ARM')}, speed=HOLD)  # straight up",
                f"{go}({tuple(d['meet'])}, q={h['pose']}{tuple(give)}, speed=HOLD)  # the meeting point",
                *self._take_lines(),
            ]
            along = "further along" if d["s"] >= 0 else "back along"
            kind = {
                "side": f"from its own side across the axis, dipping {d['dip']} degrees",
                "below": "from below",
                "above": "from above",
            }[d["take"]]
            plan = " ".join(
                [
                    held,
                    f"Lift {d['lift'] * 100:.0f} cm and bring it to {tuple(d['meet'])}, {_words(*give, 'the +x axis')}.",
                    f"The {self.other} gripper takes it {kind}, {abs(d['s']) * 100:.0f} cm {along} the axis from the {self.arm} fingers"
                    + (f", slanted {d['slant']} degrees along it" if d["slant"] else "")
                    + f"; its grasp is computed from where the {self.arm} gripper holds it now. The {self.arm} gripper opens only if the {self.other} finger gap shows a hold.",
                ]
            )
            self.phase = "second"
        else:
            g_lines, words = self._goal_target(r)
            ct, ca, cr = d.get("carry_pose", (0, 0, 0))
            cz = d.get("carry_z", 0.3)
            rim = self.sc.goal.kind in ("bin", "box")
            # Only a rim to clear calls for turning the held object; elsewhere it keeps its grasp.
            q = f"{h['pose']}({ct}, {ca}, {cr})" if rim else "q0"
            lines = [
                f"q0 = {self._q_now('ARM')}",
                f"{go}({w}() + [0, 0, {min(d['lift'], 0.1):g}], q=q0, speed=HOLD)  # straight up",
                *g_lines,
                f"CARRY_Z = max({cz:g}, R[2] + 0.06)  # high enough to clear the {self.sc.goal.kind}",
                f"{go}((R[0], R[1], CARRY_Z), q={q}, speed=HOLD)",
                f"{h['snap']}()",
            ]
            how = _words(ct, ca, cr, "the +x axis") if rim else "as it was grasped"
            plan = " ".join(
                [
                    held,
                    f"Lift it a little, then carry it across at {cz * 100:.0f} cm, {how}, so it clears the {self.sc.goal.kind};",
                    "from there I check the spot before letting go.",
                    words,
                ]
            )
            self.place = {"arm": self.arm}
            self.phase = "place"
        return plan, r.fill("\n".join(lines)) + "\n"

    def _turn_second(self, obs: Any, r: Readings) -> tuple[str, str]:
        recv, d, h = self.sc.receiver, self.decisions, self.h
        w, go = h["where"], h["go"]
        gap = float(getattr(obs.robot_state, recv).gripper_width_m)
        if gap <= _EMPTY_GAP_M:
            return self._honest_stop(f"The {recv} gripper closed on nothing at the hand-over.")
        if "far" in d:
            far = d["far"]
            lines = [
                f"FAR = {tuple(far)}  # a free spot past the centre line",
                f"QO = {self._q_now('OTHER')}",
                f"{go}((FAR[0], FAR[1], FAR[2] + 0.08), OTHER, QO, speed=HOLD)",
                f"{go}(FAR, OTHER, QO, speed=HOLD / 2)",
                "robot.gripper(**{OTHER: 1.0})",
                f"{go}({w}(OTHER) + [0, 0, 0.08], OTHER)",
            ]
            plan = (
                f"The {recv} fingers hold it ({gap * 1000:.1f} mm). It goes to a free spot "
                f"{abs(far[1]) * 100:.0f} cm past the centre line, {far[0] * 100:.0f} cm out: over it, down to {far[2] * 100:.0f} cm, open, back up."
            )
            self.phase = "after"
        else:
            g_lines, words = self._goal_target(r)
            lines = g_lines + [
                f"CARRY_Z = max(R[2] + 0.12, {w}(OTHER)[2])",
                f"{go}((R[0], R[1], CARRY_Z), OTHER, {self._q_now('OTHER')}, speed=HOLD)",
                f"{h['snap']}()",
            ]
            plan = (
                f"The {recv} fingers hold it ({gap * 1000:.1f} mm). Carry it over the goal. {words}"
            )
            self.place = {"arm": recv}
            self.phase = "place"
        return plan, r.fill("\n".join(lines)) + "\n"

    def _turn_place(self, obs: Any, r: Readings) -> tuple[str, str]:
        arm, goal, d, h = self.place["arm"], self.sc.goal, self.decisions, self.h
        w, go = h["where"], h["go"]
        if float(getattr(obs.robot_state, arm).gripper_width_m) <= _EMPTY_GAP_M:
            return self._honest_stop(f"The {self.sc.noun} is no longer in the {arm} gripper.")
        tip = np.asarray(self.last_uv[arm])
        t = np.asarray(self._project(self._goal_xyz()))
        if np.hypot(*(t - tip)) > _PLACE_OFFSET_MAX_PX:
            return self._honest_stop(
                f"The {goal.kind} is too far from the gripper in the image to correct reliably."
            )
        noisy = tip + self.noise.read_offset(tuple(t - tip))
        g, tv, nv = (self.interface.to_coords(tuple(x)) for x in (tip, t, noisy))
        rel = Reading(
            "place_offset", "offset", (nv[0] - g[0], nv[1] - g[1]), (tv[0] - g[0], tv[1] - g[1])
        )
        a = "ARM" if arm == self.arm else "OTHER"
        high = goal.kind in ("bin", "box") and obs.turns_remaining >= 3
        if high and not self.place.get("aligned"):
            # First correction at the carry height, then a second look: the image map is
            # least accurate this high above the table, so one step leaves several cm.
            self.place["aligned"] = True
            lines = [
                f"rel = {r.slot(rel)}  # its top centre minus the gripper tip",
                f"p = {w}({a})",
                f"xy = p[:2] + {h['off_ws']}(rel, GOAL_Z, p) + ROFS",
                f"{go}((xy[0], xy[1], p[2]), {a}, {self._q_now(a)}, speed=HOLD)",
                f"{h['snap']}()",
            ]
            plan = (
                f"Over the {goal.kind}: its top centre is ({rel.value[0]}, {rel.value[1]}) from the gripper tip, and I let go at the planned offset from it. "
                "Move by that at this height and look again before going down."
            )
            return plan, r.fill("\n".join(lines)) + "\n"
        rt, ra, rr = d["release_pose"]
        rim = goal.kind in ("bin", "box")
        down = f"{h['pose']}({rt}, {ra}, {rr})" if rim else "q1"
        lines = [
            f"rel = {r.slot(rel)}  # its top centre minus the gripper tip",
            f"p, q1 = {w}({a}), {self._q_now(a)}",
            f"xy = p[:2] + {h['off_ws']}(rel, GOAL_Z, p) + ROFS",
            f"{go}((xy[0], xy[1], p[2]), {a}, q1, speed=HOLD)  # over the spot, as held",
            f"{go}((xy[0], xy[1], R[2]), {a}, {down}, speed=HOLD / 2)  # straight down",
            f"robot.gripper(**{{{a}: 1.0}})",
            f"{go}({w}({a}) + [0, 0, max(0.03, p[2] - R[2])], {a})",
            f"{h['snap']}()",
        ]
        plan = (
            f"Over the {goal.kind}: its top centre is ({rel.value[0]}, {rel.value[1]}) from the gripper tip, and I let go at the planned offset from it. "
            "Correct by that, go straight down"
            + (f" turning {_words(rt, ra, rr, 'the +x axis')}" if rim else "")
            + ", open and back up."
        )
        self.phase = "after"
        return plan, r.fill("\n".join(lines)) + "\n"

    def _regrasp2(self, gap_m: float) -> tuple[str, str]:
        self.counts["grasps"] += 1
        if self.counts["grasps"] >= 2:
            return self._honest_stop("Two grasps closed on nothing.")
        self.events.append("regrasp")
        self.gz_extra += 0.01
        h = self.h
        lines = [
            f"robot.gripper(**{{ARM: {self.sc.preshape:.1f}}})",
            "GZ -= 0.01  # it sits lower than I judged",
            f"{h['go']}({h['where']}() - {self.pre:g} * A, q=Q)",
            f"{h['snap']}()",
        ]
        plan = f"The fingers closed to {gap_m * 1000:.1f} mm: nothing between them. Open, back off along the approach, look again and go 1 cm deeper."
        self.phase = "check"
        return plan, "\n".join(lines) + "\n"


__all__ = ["ATOMIC", "GoalDemonstrator", "_Sighting", "canon", "decide"]
