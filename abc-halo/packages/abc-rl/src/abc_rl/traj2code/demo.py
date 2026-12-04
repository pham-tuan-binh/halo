"""The demonstrator: an expert ``Script`` written as turns a student could have written.

Privileged knowledge (the script, the true camera, object geometry) decides what
to do; every number a cell uses is either a reading of the observation image
(true projection plus the teacher's measured reading noise), a logged robot
pose, a constant the demonstrator chose (5 mm grid; directions rounded to
0.05), or arithmetic on those inside the cell. Per object:

1. probe: log the gripper at four poses (two heights) with an image each, read
   the grasp spot, the object's long axis and (unaided) the gripper by eye;
2. approach: fit the 2x3 image map, turn the spot reading plus a height
   judgement into a grasp point, the axis angle into the grasp yaw (the grasp
   direction is chosen relative to the object), go to a pre-grasp backed off
   along the approach;
3. check: read the spot against the gripper, correct, or descend along the
   approach and close; a miss (finger gap) re-opens and retries 1 cm deeper;
4. carry: lift, carry, and either hand over (the receiver meets the giver at a
   chosen offset, closes, the giver opens) or release at the goal read off
   the image (bin, box, a spot next to the reference object);
5. a handover's receiver then carries the object to the far side and sets it down.

Each turn's record (``last_metadata["teacher"]``) has the teacher's layout, so
its leak scan, causal replay, diversity and row builder apply unchanged.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from abc_harness.contract import ArmTarget, Pose, Waypoint
from abc_harness.geometry import quat_to_matrix, top_down

from ..teacher.cells import CLOSE_MARK, CORRECT_MARK, CellWriter, Reading, Readings, Style, fmt
from ..teacher.interface import Interface, get_interface
from ..teacher.mapping import fit_affine, fit_jacobian
from ..teacher.noise import NoiseConfig, ReadingNoise
from ..teacher.plans import Phrases
from .chunk import KeyPose
from .script import Script

_EMPTY_GAP_M = 0.005  # fingers closer than this hold nothing (a 5 mm grid value in cells)
_MAX_CORRECTIONS = 3
_MAX_GRASPS = 2
_NEAR_M = 0.06  # held keys within this path length of the grasp are written relative to it
_GOAL_NEAR_M = 0.10  # release-side keys within this of the release are relative to the goal
UNSEEN_MARK = "marker not seen"
#: Held motion runs at this fraction of the expert's pace (a slower carry keeps the grip).
HELD_PACE = 0.5


@dataclass(frozen=True)
class DemoConfig:
    """Demonstrator settings; ``to_dict`` goes into every episode record."""

    interface: str = "minimal_v2_unaided"
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    #: By-eye reading of an object's long axis in the image, degrees (assumed, not measured).
    axis_sigma_deg: float = 8.0
    offset_readings: bool = True
    #: Recovery injections (``perturb.py``): "first_misread" scales the first target
    #: reading's error, "stale" reuses the first image's target reading after the probe.
    inject: dict[str, float] = field(default_factory=dict)
    #: The episode continues with other objects: end after the release without done().
    subepisode: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "noise": self.noise.to_dict()}


@dataclass
class _Sighting:
    position: tuple[float, float, float]
    truth_uv: tuple[float, float]
    reading: tuple[int, int] | None = None


def _num(v: float, step: float) -> str:
    s = f"{round(float(v) / step) * step:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _vec(v: Any, step: float = 0.05) -> str:
    """A direction (``step`` 0.05) or a position (``step`` 0.005) as a student types it."""
    return "(" + ", ".join(_num(x, step) for x in v) + ")"


def _rz(v: np.ndarray, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def _axes(q: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    R = np.asarray(quat_to_matrix(q))
    return R[:, 2], R[:, 1]


class DemoCellWriter(CellWriter):
    """The teacher's cell pieces with a ``go`` that keeps a chosen gripper orientation ``Q``."""

    def _go_def(self) -> list[str]:
        go = self.n["go"]
        return [
            "Q = None  # orientation for the next moves; None lets the robot choose",
            f"def {go}(p, grip=None, q=None, arm=None):",
            "    arm = arm or ARM",
            "    q = Q if q is None else q",
            "    extra = {} if grip is None else {arm + '_gripper': grip}",
            "    target = tuple(float(v) for v in p) if q is None else Pose(tuple(float(v) for v in p), q)",
            "    return robot.move(**{arm: target}, **extra)",
        ]


class TrajDemonstrator:
    """``reset``/``act`` policy over a live ``AbcCodeEnv`` that demonstrates one ``Script``."""

    name = "traj2code"

    def __init__(
        self, env: Any, script: Script, *, seed: int, config: DemoConfig | None = None
    ) -> None:
        self.env = env
        self.sc = script
        self.seed = int(seed)
        self.config = config or DemoConfig()
        self.interface: Interface = get_interface(self.config.interface)
        self.metadata: dict[str, Any] = {
            "traj2code": self.config.to_dict(),
            "script": script.to_dict(),
        }
        self.last_metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------ lifecycle
    def reset(self, observation: Any) -> None:
        self.backend = self.env.backend
        self.rng = np.random.default_rng([self.seed, 104729])
        self.noise = ReadingNoise(self.rng, self.config.noise)
        self.say = Phrases(self.rng)
        self.style = Style.sample(self.rng)
        self.arm = self.sc.arm
        self.w = DemoCellWriter(self.style, self.interface, self.arm)
        self.n = self.w.n
        self.renders: list[dict[str, Any]] = []
        self._hook_renders()
        home = self._tool(self.arm)
        self.sightings = [_Sighting(home, self._project(home))]
        self.phase = "probe"
        self.pending: str | None = None
        self.events: list[str] = []
        self.derived: list[float] = []
        self.counts = {"corrections": 0, "grasps": 0}
        rng = self.rng
        self.params = {
            "work_h_m": _grid(rng.uniform(0.10, 0.14)),
            "tol_m": float(rng.choice([0.015, 0.02, 0.02, 0.025])),
            "gain": float(rng.choice([1.0, 0.9, 0.8])),
            "depth_m": float(rng.choice([0.015, 0.02, 0.02, 0.025])),
            "axes": [str(a) for a in rng.permutation(["x", "y"])],
        }
        A, C = np.asarray(self.sc.approach), np.asarray(self.sc.closing)
        if self.sc.axis_yaw is not None:
            # The grasp direction relative to the object's long axis: a choice that the
            # axis reading turns into world directions inside the cell.
            self.A_obj, self.C_obj = _rz(A, -self.sc.axis_yaw), _rz(C, -self.sc.axis_yaw)
        else:
            self.A_obj, self.C_obj = A, C
        self.gz_extra = 0.0  # a retry grasps deeper
        self.metadata["episode"] = {
            "arm": self.arm,
            "style": self.style.to_dict(),
            "params": dict(self.params),
            "noise_scale": self.config.noise.scale,
            "privileged": self._privileged(),
        }

    def act(self, observation: Any) -> str | None:
        self._absorb_images(observation)
        self.obs = observation
        readings = Readings()
        self._read_branch(observation.feedback or "")
        phase = self.phase
        if phase == "end" or (phase == "after" and self.config.subepisode):
            self.phase = "end"
            return None
        if observation.turns_remaining <= 1 and phase not in ("probe", "stop"):
            plan, cell = self._honest_stop(
                "This is the last turn and the object is not where it belongs."
            )
        else:
            plan, cell = getattr(self, f"_turn_{phase}")(observation, readings)
        reply = f"{plan}\n\n```python\n{cell.rstrip()}\n```"
        self.last_metadata = {
            "raw_text": reply,
            "teacher": {
                "phase": phase,
                "readings": [asdict(r) for r in readings.items],
                "events": list(self.events),
                "derived": list(self.derived),
            },
        }
        if phase == "probe":
            self.last_metadata["teacher"]["episode"] = self.metadata["episode"]
        return cell

    # ------------------------------------------------------------------ privileged plumbing
    def _privileged(self) -> dict[str, float]:
        """Values that must never appear in a cell: grasp, objects, goal, release, camera."""
        import mujoco  # noqa: PLC0415

        out: dict[str, float] = {}

        def put(prefix: str, xyz: Any) -> None:
            for axis, v in zip("xyz", xyz, strict=True):
                out[f"{prefix}_{axis}_m"] = float(v)

        put("grasp", self.sc.grasp.pos)
        if self.sc.release is not None:
            put("release", self.sc.release.pos)
        if self.sc.goal is not None:
            put("goal_spot", self.sc.goal.spot)
            put("goal_centre", self.sc.goal.centre)
        m, d = self.backend.sim.model, self.backend.sim.data
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                a = int(m.jnt_qposadr[j])
                put(
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"free{j}",
                    self.backend.world_to_W(d.qpos[a : a + 3]),
                )
        cams = self.backend.cameras
        cams.sync(m, d)
        (fx, _, cx, cy), cam_to_w = cams.calibration(d, "top")
        out.update({"cam_f_px": float(fx), "cam_cx_px": float(cx), "cam_cy_px": float(cy)})
        put("cam_pos", cam_to_w[:3, 3])
        return out

    def _tool(self, arm: str) -> tuple[float, float, float]:
        return tuple(float(v) for v in getattr(self.backend.get_state(), arm).pose.position)

    def _project(self, xyz: Any) -> tuple[float, float]:
        cams = self.backend.cameras
        cams.sync(self.backend.sim.model, self.backend.sim.data)
        (fx, fy, cx, cy), cam_to_w = cams.calibration(self.backend.sim.data, "top")
        p = np.linalg.inv(cam_to_w) @ np.r_[np.asarray(xyz, dtype=float), 1.0]  # camera-to-W
        return float(fx * p[0] / p[2] + cx), float(fy * p[1] / p[2] + cy)

    def _hook_renders(self) -> None:
        original = self.backend.render

        def render(camera: str, depth: bool = False):
            frame = original(camera, depth)
            if camera == "top":
                tools = {a: self._tool(a) for a in ("left", "right")}
                self.renders.append(
                    {
                        "time_s": float(frame.time_s),
                        "tool": tools[self.arm],
                        "uv": self._project(tools[self.arm]),
                        "uv_by_arm": {a: self._project(t) for a, t in tools.items()},
                    }
                )
            return frame

        self.backend.render = render

    def _absorb_images(self, observation: Any) -> None:
        if observation.turn == 0:
            return
        for image in observation.images:
            if image.camera != "top":
                continue
            match = [r for r in self.renders if abs(r["time_s"] - float(image.time_s)) < 1e-9]
            if not match:
                raise RuntimeError(f"No top render at t={image.time_s} for image {image.label!r}")
            self.sightings.append(_Sighting(match[-1]["tool"], match[-1]["uv"]))
            self.last_uv = match[-1]["uv_by_arm"]

    def _reachable(self, points: list[tuple[float, float, float]]) -> bool:
        wps = [
            Waypoint(**{self.arm: ArmTarget(Pose(tuple(p), top_down(0.0)), 1.0)}) for p in points
        ]
        return self.backend.check(wps).status == "ok"

    # ------------------------------------------------------------------ readings
    def _coords(self, uv: tuple[int, int]) -> str:
        return self.say.pick(
            [
                f"({uv[0]}, {uv[1]})",
                f"x={uv[0]}, y={uv[1]}",
                f"image coordinates ({uv[0]}, {uv[1]})",
            ]
        )

    def _read_point(self, name: str, xyz: Any, key: str, scale: float = 1.0) -> Reading:
        truth = self._project(xyz)
        uv = self.noise.read(key, "object", truth)
        if scale != 1.0:
            uv = (truth[0] + scale * (uv[0] - truth[0]), truth[1] + scale * (uv[1] - truth[1]))
        return Reading(
            name, "object", self.interface.to_coords(uv), self.interface.to_coords(truth)
        )

    def _read_gripper(self, idx: int) -> Reading:
        s = self.sightings[idx]
        look = ",".join(
            f"{abs(v):.1f}" for v in getattr(self.backend.get_state(), self.arm).pose.quat
        )
        uv = self.noise.read(f"gripper:{look}", "gripper", s.truth_uv)
        s.reading = self.interface.to_coords(uv)
        return Reading(f"gripper_{idx}", "gripper", s.reading, self.interface.to_coords(s.truth_uv))

    def _read_height(self, name: str, true_m: float) -> Reading:
        v = self.noise.height(true_m)
        return Reading(name, "height", (v,), (true_m,))

    def _axis_truth_deg(self) -> float:
        """Image angle (degrees, 0-1000 grid frame) of the object's long axis at the grasp spot."""
        g = np.asarray(self.sc.grasp.pos)
        d = np.array([math.cos(self.sc.axis_yaw), math.sin(self.sc.axis_yaw), 0.0]) * 0.03
        a, b = self._project(g - d), self._project(g + d)
        h, w = self.interface.image_size
        return math.degrees(math.atan2((b[1] - a[1]) * 1000.0 / h, (b[0] - a[0]) * 1000.0 / w))

    def _read_axis(self) -> Reading:
        truth = self._axis_truth_deg()
        v = round(truth + float(self.rng.normal(0.0, self.config.axis_sigma_deg)))
        return Reading("axis_deg", "height", (float(v),), (truth,))

    # ------------------------------------------------------------------ turns
    def _probe_steps(
        self, h: float
    ) -> tuple[tuple[float, float, float], list[tuple[float, float, float]]]:
        """Offset from home to the first probe pose and two steps that end 4-6 cm short of the
        grasp spot at height ``h``, so the last image shows gripper and spot side by side."""
        start = np.asarray(self._tool(self.arm))
        g = np.asarray(self.sc.grasp.pos)
        rng = self.rng
        best = None
        for shrink in (1.0, 0.8, 0.6, 0.45):
            back = start[:2] - g[:2]
            back = back / max(1e-6, np.linalg.norm(back))
            th = rng.uniform(-0.6, 0.6)
            u = np.array(
                [
                    math.cos(th) * back[0] - math.sin(th) * back[1],
                    math.sin(th) * back[0] + math.cos(th) * back[1],
                ]
            )
            F = g[:2] + rng.uniform(0.04, 0.06) * u
            steps = []
            for axis in self.params["axes"]:
                size = _grid(rng.uniform(0.10, 0.15) * shrink)
                sign = (
                    1.0
                    if (F[0] if axis == "x" else F[1]) > (start[0] if axis == "x" else start[1])
                    else -1.0
                )
                steps.append((sign * size, 0.0, 0.0) if axis == "x" else (0.0, sign * size, 0.0))
            A = np.array([F[0] - sum(st[0] for st in steps), F[1] - sum(st[1] for st in steps), h])
            off = (_grid(A[0] - start[0]), _grid(A[1] - start[1]), h)
            p = np.array([start[0] + off[0], start[1] + off[1], h])
            pts = [tuple(p)]
            for st in steps:
                p = p + np.asarray(st)
                pts.append(tuple(p))
            best = (off, steps)
            if self._reachable(pts):
                return best
        return best

    def _turn_probe(self, obs: Any, r: Readings) -> tuple[str, str]:
        top = self._read_height("top_z", self.sc.top_z_m)
        self.top_read = top.value[0]
        h = _grid(max(float(self.rng.uniform(0.10, 0.14)), self.top_read + 0.06))
        self.params["work_h_m"] = h
        off, steps = self._probe_steps(h)
        scale = float(self.config.inject.get("first_misread", 1.0))
        t = self._read_point("target", self.sc.grasp.pos, "object:target", scale)
        self.target_reading = t.value
        home = self._read_gripper(0) if self.interface.gripper_by == "eye" else None
        side = "left" if self.sc.grasp.pos[1] > 0 else "right"
        noun = self.sc.noun
        see = self.say.pick(
            [
                f"The {noun} lies at about {self._coords(t.value)} in the top view; I will take it there.",
                f"I want to pick up the {noun}: the spot to grasp is at about {self._coords(t.value)} in the first image.",
                f"The part of the {noun} to grasp is at about {self._coords(t.value)} in the top image.",
            ]
        )
        if home is not None:
            see += f" The {self.arm} gripper is at {self._coords(home.value)}."
        arm_s = f"It is on the robot's {side}, so the {self.arm} arm picks it."
        method = self.say.pick(
            [
                "The camera is uncalibrated, so this cell measures the image-to-workspace map: known moves, one image each.",
                "First a probe: I log the gripper's pose at every image to fit the image map next turn.",
            ]
        )
        words = [
            self.say.step_words(a, sum(st))
            for a, st in zip(self.params["axes"], steps, strict=True)
        ]
        cell_s = (
            f"It stands about {self.top_read * 100:.0f} cm tall, so I probe at {h * 100:.0f} cm: down toward it (image A), "
            f"{words[0]} (image B), then {words[1]}, ending a few centimetres short of it; with the start pose "
            "that is four sightings at two heights."
        )
        plan = " ".join([see, arm_s, method, cell_s])
        cell = self.w.probe_fast(r, t, home, off, steps)
        # The height judgement only sets the probe height; it is not a cell literal.
        self.derived.append(h)
        self.phase = "approach"
        return plan, cell

    def _jacobian(self, upto: int) -> np.ndarray:
        idx = [i for i, s in enumerate(self.sightings) if s.reading is not None and i < upto]
        xs = [self.sightings[i].position for i in idx]
        us = [self.sightings[i].reading for i in idx]
        return fit_jacobian(xs, us) if self.style.estimator == "diff" else fit_affine(xs, us)[:, :3]

    def _turn_approach(self, obs: Any, r: Readings) -> tuple[str, str]:
        n = self.n
        unaided = self.interface.gripper_by == "eye"
        grips = {i: self._read_gripper(i) for i in range(1, 4)} if unaided else {}
        if not unaided:
            for i in range(1, 4):
                self.sightings[i].reading = self.interface.to_coords(self.sightings[i].truth_uv)
        gz = self._read_height("grasp_z", self.sc.grasp.pos[2])
        axis = self._read_axis() if self.sc.axis_yaw is not None else None
        stale = bool(self.config.inject.get("stale"))
        reread = None
        if not stale and self.rng.random() < 0.4:
            reread = self._read_point("target_2", self.sc.grasp.pos, "object:target")
        pre = _grid(self.sc.pre_dist_m)
        shape = self.sc.preshape
        lines = []
        if self.style.comments:
            lines.append(
                "# Fit the image map, turn the readings into a grasp, go to the pre-grasp."
            )
        lines += [f"{n['pix']}[{i}] = {r.slot(g)}" for i, g in sorted(grips.items())]
        if reread is not None:
            lines.append(
                f"{n['target']} = tuple((np.asarray({n['target']}, float) + {r.slot(reread)}) / 2)  # two looks"
            )
        lines.append(f"GZ = {r.slot(gz)}  # grasp height judged from the image")
        lines += self.w._fit_lines(upto="4")
        lines += self.w._under_def()
        rel = self._read_offset(3) if self.config.offset_readings and not stale else None
        if rel is not None:
            # Spot and gripper side by side in one image: their offset carries no gripper bias.
            lines += [
                f"rel = {r.slot(rel)}  # grasp spot minus gripper tip in the latest view",
                f"dd = np.asarray(rel, float) - {n['jac']}[:, 2] * (GZ - {n['log']}[3][2])",
                f"g_rel = np.asarray({n['log']}[3][:2]) + np.linalg.solve({n['jac']}[:, :2], dd)",
                f"g_abs = {n['under']}({n['target']}, GZ, {n['log']}[3], {n['pix']}[3])",
                "gx, gy = 0.75 * g_rel + 0.25 * np.asarray(g_abs)  # the side-by-side offset is the better reading",
            ]
        else:
            lines.append(f"gx, gy = {n['under']}({n['target']}, GZ, {n['log']}[3], {n['pix']}[3])")
        lines.append(f"A_OBJ, C_OBJ = np.array({_vec(self.A_obj)}), np.array({_vec(self.C_obj)})")
        if axis is not None:
            lines += [
                f"AXIS = {r.slot(axis)}  # long axis of the object in the image, degrees",
                f"d = np.linalg.solve({n['jac']}[:, :2], [math.cos(math.radians(AXIS)), math.sin(math.radians(AXIS))])",
                "yaw = math.atan2(d[1], d[0])",
                "rz = lambda v, a: np.array([math.cos(a) * v[0] - math.sin(a) * v[1], "
                "math.sin(a) * v[0] + math.cos(a) * v[1], v[2]])",
                "A, C = rz(A_OBJ, yaw), rz(C_OBJ, yaw)",
            ]
        else:
            lines.append("A, C = A_OBJ, C_OBJ  # round object: any yaw works")
        lines += [
            "A = A / np.linalg.norm(A)",
            "Q = quat_from_axes(approach=tuple(A), closing=tuple(C))",
            f"PRE = {fmt(pre)}  # start the descent this far back along the approach",
            "G = np.array([gx, gy, GZ])",
            "P = G - PRE * A",
            "print('grasp point', np.round(G, 3).tolist(), 'pre-grasp', np.round(P, 3).tolist())",
        ]
        lines += self.w._guarded(self.w.move("P", grip=f"{shape:.1f}"))
        lines += self.w._log_view(None)
        lines.append(self.w._print_log())
        cell = r.fill("\n".join(lines)) + "\n"
        seen = ", ".join(self._coords(g.value) for _, g in sorted(grips.items()))
        read = (
            f"The gripper reads {seen} in images A, B and the latest view. "
            if unaided
            else ("marker_position measured the gripper in each logged image. ")
        )
        if rel is not None:
            read += (
                f"In the latest view the grasp spot is ({rel.value[0]}, {rel.value[1]}) from the gripper tip; "
                "I weight that side-by-side offset three times as much as the absolute readings. "
            )
        ax = (
            f"The {self.sc.noun} runs at about {axis.value[0]:.0f} degrees in the image (from the image x axis), "
            "and I grasp it across that axis. "
            if axis is not None
            else f"The {self.sc.noun} looks round from above, so the grasp yaw is free. "
        )
        plan = (
            read
            + self.say.pick(
                [
                    f"The part I grasp looks about {gz.value[0] * 100:.1f} cm above the table. ",
                    f"I judge the grasp height at {gz.value[0] * 100:.1f} cm. ",
                ]
            )
            + ax
            + f"The cell fits the map, converts my reading at that height into a workspace point, and goes to a pre-grasp {pre * 100:.1f} cm back along the approach direction with the fingers {shape * 100:.0f} % open."
        )
        self.gz = gz.value[0]
        self.phase = "check"
        return plan, cell

    def _read_offset(self, idx: int) -> Reading | None:
        g = np.asarray(self.sc.grasp.pos)
        t = np.asarray(self._project(g))
        truth = t - np.asarray(self.sightings[idx].truth_uv)
        if np.hypot(*truth) > self.config.noise.offset_max_px:
            return None
        noisy = self.noise.read_offset(tuple(truth))
        h, w = self.interface.image_size
        k = (1000.0 / w, 1000.0 / h)
        value = (round(noisy[0] * k[0]), round(noisy[1] * k[1]))
        return Reading(
            f"offset_{idx}", "offset", value, (round(truth[0] * k[0]), round(truth[1] * k[1]))
        )

    def _turn_check(self, obs: Any, r: Readings) -> tuple[str, str]:
        n = self.n
        idx = len(self.sightings) - 1
        unaided = self.interface.gripper_by == "eye"
        # Spot and gripper side by side are read as an offset in both profiles (by eye).
        rel = self._read_offset(idx) if self.config.offset_readings else None
        g = self._read_gripper(idx) if (unaided and rel is None) else None
        target = None
        if (
            self.config.inject.get("first_misread", 1.0) != 1.0
            and "misread_fixed" not in self.events
        ):
            target = self._read_point("target", self.sc.grasp.pos, "object:target_fresh")
            self.events.append("misread_fixed")
        tol, gain = self.params["tol_m"], self.params["gain"]
        depth = self.params["depth_m"] + self.gz_extra
        lines = []
        if self.style.comments:
            lines.append("# Where is the grasp spot relative to the gripper now?")
        body = []
        if rel is not None:
            body += [
                f"rel = {r.slot(rel)}  # grasp spot minus gripper tip, latest view",
                f"dd = np.asarray(rel, float) - {n['jac']}[:, 2] * (GZ - {n['log']}[{idx}][2])",
                f"e = np.linalg.solve({n['jac']}[:, :2], dd)",
            ]
        else:
            if g is not None:
                body.append(f"{n['pix']}[{idx}] = {r.slot(g)}")
            if target is not None:
                body.append(f"{n['target']} = {r.slot(target)}  # fresh reading of the grasp spot")
            body += [
                f"gx, gy = {n['under']}({n['target']}, GZ, {n['log']}[{idx}], {n['pix']}[{idx}])",
                f"e = np.array([gx, gy]) - np.asarray({n['log']}[{idx}][:2])",
            ]
        body += [
            "err = e - PRE * A[:2]  # the pre-grasp sits back along the approach",
            "print(f'error {np.hypot(*err) * 100:.1f} cm', np.round(err, 3).tolist())",
            f"if np.hypot(*err) < {fmt(tol)}:",
            f"    print({CLOSE_MARK!r})",
            f"    p = {n['log']}[{idx}]",
            f"    G = np.array([p[0] + err[0] + PRE * A[0], p[1] + err[1] + PRE * A[1], max(0.005, GZ - {fmt(depth)})])",
        ]
        body += ["    " + s for s in self.w._guarded(self.w.move("G"))]
        body += [
            "    robot.gripper(**{ARM: 0.0})",
            "    print('finger gap (mm):', round(getattr(robot.state(), ARM).gripper_width_m * 1000, 1))",
        ]
        body += ["    " + s for s in self.w._log_view(None)]
        body += ["else:", f"    print({CORRECT_MARK!r})", f"    p = {n['log']}[{idx}]"]
        step = self.w.move(f"(p[0] + {fmt(gain)} * err[0], p[1] + {fmt(gain)} * err[1], p[2])")
        body += ["    " + s for s in self.w._guarded(step)]
        body += ["    " + s for s in self.w._log_view(None)]
        if not unaided and rel is None:
            lines += [f"if {idx} not in {n['pix']}:", f"    print({UNSEEN_MARK!r})"]
            up = self.w.move(
                f"({n['log']}[{idx}][0], {n['log']}[{idx}][1], {n['log']}[{idx}][2] + 0.03)"
            )
            lines += ["    " + s for s in self.w._guarded(up)]
            lines += ["    " + s for s in self.w._log_view(None)]
            lines.append("else:")
            lines += ["    " + s for s in body]
        else:
            lines += body
        lines.append(self.w._print_log())
        cell = r.fill("\n".join(lines)) + "\n"
        if rel is not None:
            seen = f"In the latest view the grasp spot is ({rel.value[0]}, {rel.value[1]}) from the gripper tip."
        elif g is not None:
            seen = f"The gripper now reads {self._coords(g.value)}."
        else:
            seen = "marker_position gives the gripper in the latest view."
        if target is not None:
            seen += f" Looking again, the grasp spot is at {self._coords(target.value)}; my first reading was off."
        plan = (
            seen
            + " "
            + self.say.pick(
                [
                    f"If the error to the pre-grasp is under {tol * 100:.1f} cm I move in along the approach and close; otherwise I correct and look again.",
                    f"Under {tol * 100:.1f} cm of error I descend along the approach to the grasp point and close the fingers; else one more correction.",
                ]
            )
        )
        self.pending = "carry"
        return plan, cell

    def _read_branch(self, feedback: str) -> None:
        nxt, self.pending = self.pending, None
        if nxt is None:
            return
        if UNSEEN_MARK in feedback:
            return
        if CLOSE_MARK in feedback:
            self.phase = nxt
        elif CORRECT_MARK in feedback:
            self.counts["corrections"] += 1
            if self.counts["corrections"] > _MAX_CORRECTIONS:
                self.phase = "stop"

    # ------------------------------------------------------------------ held motion
    def _held_lines(
        self,
        wps: list[dict[str, KeyPose]],
        label: str,
        *,
        open_arms: tuple[str, ...],
        t_prev: int,
        p0: bool = True,
    ) -> list[str]:
        """Waypoints while holding: the holding gripper's moves relative to where it closed
        (``p0``), the other arm's as chosen points; both arms in one ``move_waypoints`` at a
        careful pace. Arms in ``open_arms`` get their finger pre-shaping."""
        lines = [f"p0 = np.asarray({self.w._where()})  # where it closed"] if p0 else []
        entries = []
        for wp in wps:
            t = next(iter(wp.values())).t
            parts = []
            for arm, k in wp.items():
                pos = np.asarray(k.pos)
                A, C = _axes(k.quat)
                q = f"quat_from_axes(approach={_vec(A)}, closing={_vec(C)})"
                if arm == self.arm:
                    # Moving the gripper by the planned displacements moves the object along
                    # the planned path, wherever on it the fingers closed.
                    d = pos - np.asarray(self.sc.grasp.pos)
                    p = f"tuple(p0 + np.array({_vec(d, 0.005)}))"
                else:
                    p = _vec(pos, 0.005)
                parts.append(f"'{arm}': Pose({p}, {q})")
                if arm in open_arms:
                    parts.append(f"'{arm}_gripper': {max(0.3, round(k.grip, 1)):.1f}")
            parts.append(f"'duration': {_pace(t - t_prev)}")
            t_prev = t
            entries.append("{" + ", ".join(parts) + "}")
        lines.append(f"r = robot.move_waypoints([  # {label}")
        lines += [f"    {e}," for e in entries]
        lines.append("])")
        lines.append("print(r.status, r.message[:200])")
        return lines

    def _goal_lines(self, r: Readings) -> tuple[list[str], str]:
        """Read the goal and compute the release point (bins, boxes, next to a reference)."""
        goal = self.sc.goal
        n = self.n
        if goal is None:
            return [], ""
        if self.sc.release_kind == "throw":
            spot = np.asarray(goal.centre)
            rel = np.zeros(3)  # dropped straight over the goal's centre
        else:
            spot = np.asarray(goal.spot)
            rel = np.asarray(self.sc.release.pos) - spot
        t = self._read_point("goal", spot, "object:goal")
        h = self._read_height("goal_z", goal.top_z_m)
        lines = [
            f"GOAL = {r.slot(t)}  # {goal.kind}: where it should go, latest image",
            f"GOAL_Z = {r.slot(h)}  # its top, judged",
            f"bx, by = {n['under']}(GOAL, GOAL_Z, {n['log']}[3], {n['pix']}[3])",
            f"R = np.array([bx, by, GOAL_Z]) + np.array({_vec(rel, 0.005)})  # release point",
            "print('release at', np.round(R, 3).tolist())",
        ]
        what = {
            "bin": "the bin",
            "box": "the box",
            "reference": "the spot next to the reference object",
        }[goal.kind]
        words = (
            f"I read {what} at {self._coords(t.value)} with its top about {h.value[0] * 100:.1f} cm up; "
            f"the map turns that into the release point."
        )
        return lines, words

    def _turn_carry(self, obs: Any, r: Readings) -> tuple[str, str]:
        gap = float(getattr(obs.robot_state, self.arm).gripper_width_m)
        if gap <= _EMPTY_GAP_M:
            return self._regrasp(gap)
        lines = []
        if self.style.comments:
            lines.append("# Holding it: the fingers stopped apart.")
        lines.append(
            "print('finger gap (mm):', round(getattr(robot.state(), ARM).gripper_width_m * 1000, 1))"
        )
        if self.sc.receiver:
            recv = self.sc.receiver
            lines += self._held_lines(
                self.sc.held,
                "lift, carry, and the other gripper meets it",
                open_arms=(recv,),
                t_prev=self.sc.grasp.t,
            )
            last_r = next((wp[recv] for wp in reversed(self.sc.held) if recv in wp), None)
            lines += [
                f"robot.gripper({recv}=0.0)",
                f"wr = robot.state().{recv}.gripper_width_m",
                f"print('{recv} finger gap (mm):', round(wr * 1000, 1))",
            ]
            if last_r is not None:
                A_r, _ = _axes(last_r.quat)
                lines += [
                    f"if wr <= {_EMPTY_GAP_M}:  # missed: open, 1.5 cm further in along the approach, close again",
                    f"    robot.gripper({recv}={max(0.3, round(last_r.grip, 1)):.1f})",
                    f"    pr = robot.state().{recv}.pose",
                    f"    a = np.array({_vec(A_r)})",
                ]
                lines += [
                    "    " + x
                    for x in self.w._guarded(
                        f"robot.move({recv}=Pose(tuple(np.asarray(pr.position) + 0.015 * a / np.linalg.norm(a)), pr.quat))"
                    )
                ]
                lines += [
                    f"    robot.gripper({recv}=0.0)",
                    f"    wr = robot.state().{recv}.gripper_width_m",
                    f"    print('{recv} finger gap after the retry (mm):', round(wr * 1000, 1))",
                ]
            lines += [f"if wr > {_EMPTY_GAP_M}:"]
            if self.sc.between:
                t0 = next(iter(self.sc.held[-1].values())).t if self.sc.held else self.sc.grasp.t
                lines += [
                    "    " + x
                    for x in self._held_lines(
                        self.sc.between,
                        "both hold it: settle the hand-over",
                        open_arms=(),
                        t_prev=t0,
                        p0=False,
                    )
                ]
            lines += [
                f"    robot.gripper({self.arm}=1.0)  # the {recv} gripper holds it: let go",
                "else:",
                f"    print('the {recv} gripper missed; keeping hold')",
            ]
            lines += self.w._log_view(None)
            plan = (
                f"The fingers stopped {gap * 1000:.1f} mm apart, so the {self.sc.noun} is held. "
                + self.say.pick(
                    [
                        f"I lift it and carry it to the middle by fixed displacements from where the fingers closed, while the {recv} gripper comes to the hand-over point; the {recv} gripper closes, and only if it holds does the {self.arm} gripper let go.",
                        f"Lift and carry it to the hand-over point in the middle (moves relative to the grasp, so the {self.sc.noun} follows the planned path) while the {recv} arm comes to meet it; close the {recv} fingers, check their gap, then open the {self.arm} fingers.",
                    ]
                )
            )
            self.phase = "second"
            return plan, r.fill("\n".join(lines)) + "\n"
        goal_lines, goal_words = self._goal_lines(r)
        lines += goal_lines
        lines += self._release_lines(self.sc.held, self.arm, from_grasp=True)
        lines += self.w._log_view(None)
        how = "drop it in from above" if self.sc.release_kind == "throw" else "set it down"
        plan = f"The fingers stopped {gap * 1000:.1f} mm apart, so the {self.sc.noun} is held. Lift it, carry it over and {how}. {goal_words}".strip()
        self.phase = "after"
        return plan, r.fill("\n".join(lines)) + "\n"

    def _release_lines(
        self, wps: list[dict[str, KeyPose]], arm: str, *, from_grasp: bool, other: str | None = None
    ) -> list[str]:
        """Carry ``arm`` along ``wps`` and let go: keys just after the grasp relative to where it
        closed (``from_grasp``), keys near the release relative to R (when a goal was read),
        the rest chosen points; a throw opens on the last segment."""
        goal = self.sc.goal is not None
        rel = np.asarray(self.sc.release.pos)
        if self.sc.release_kind == "throw" and goal:
            return self._drop_lines(wps, arm, from_grasp=from_grasp)
        throw = self.sc.release_kind == "throw"
        entries = []
        keys = [wp for wp in wps if arm in wp]
        lines = [f"p0 = np.asarray({self.w._where()})  # where it closed"] if from_grasp else []
        path, prev = 0.0, np.asarray(self.sc.grasp.pos)
        t_prev = keys[0][arm].t if keys else 0
        for i, wp in enumerate(keys):
            k = wp[arm]
            pos = np.asarray(k.pos)
            path += float(np.linalg.norm(pos - prev))
            prev = pos
            A, C = _axes(k.quat)
            q = f"quat_from_axes(approach={_vec(A)}, closing={_vec(C)})"
            near = goal and np.linalg.norm(pos - rel) <= _GOAL_NEAR_M
            if from_grasp and not near:
                p = f"tuple(p0 + np.array({_vec(pos - np.asarray(self.sc.grasp.pos), 0.005)}))"
            elif near:
                p = f"tuple(R + np.array({_vec(pos - rel, 0.005)}))"
            else:
                p = _vec(pos, 0.005)
            if throw and i == len(keys) - 1:
                extra = (
                    f", '{arm}_gripper': 1.0, 'duration': {max(0.15, (k.t - t_prev) / 30.0):.2f}"
                )
            elif throw:
                extra = f", 'duration': {max(0.1, (k.t - t_prev) / 30.0):.2f}"
            else:
                extra = f", 'duration': {_pace(k.t - t_prev)}"
            t_prev = k.t
            if other is not None and other in wp:
                ko = wp[other]
                Ao, Co = _axes(ko.quat)
                extra += f", '{other}': Pose({_vec(ko.pos, 0.005)}, quat_from_axes(approach={_vec(Ao)}, closing={_vec(Co)}))"
            entries.append(f"{{'{arm}': Pose({p}, {q}){extra}}}")
        lines += (
            ["r = robot.move_waypoints([  # carry and release"]
            + [f"    {e}," for e in entries]
            + ["])"]
        )
        lines.append("print(r.status, r.message[:200])")
        if not throw:
            lines.append(f"robot.gripper({arm}=1.0)")
        if self.sc.retreat:
            k = self.sc.retreat[-1]
            lines.append(f"p = robot.state().{arm}.pose.position")
            up = np.asarray(k.pos) - rel
            lines += self.w._guarded(
                f"robot.move({arm}=(p[0] + {fmt(_grid(up[0]))}, p[1] + {fmt(_grid(up[1]))}, p[2] + {fmt(max(0.03, _grid(up[2])))}))  # back off"
            )
        return lines

    def _drop_lines(
        self, wps: list[dict[str, KeyPose]], arm: str, *, from_grasp: bool
    ) -> list[str]:
        """A thrown release replaced by a planner's drop: lift as planned, then over the goal
        (read from the image) and open. Our motion speed limit cannot reproduce the throw."""
        self.events.append("throw_as_drop")
        lines = [f"p0 = np.asarray({self.w._where()})  # where it closed"] if from_grasp else []
        keys = [wp[arm] for wp in wps if arm in wp][:2] if from_grasp else []
        entries = []
        t_prev = self.sc.grasp.t
        for k in keys:
            A, C = _axes(k.quat)
            d = np.asarray(k.pos) - np.asarray(self.sc.grasp.pos)
            entries.append(
                f"{{'{arm}': Pose(tuple(p0 + np.array({_vec(d, 0.005)})), quat_from_axes(approach={_vec(A)}, closing={_vec(C)})), 'duration': {_pace(k.t - t_prev)}}}"
            )
            t_prev = k.t
        if entries:
            lines += (
                ["r = robot.move_waypoints([  # lift"] + [f"    {e}," for e in entries] + ["])"]
            )
        clear = _grid(float(self.rng.uniform(0.08, 0.14)))
        lines += [f"OVER = (R[0], R[1], R[2] + {fmt(clear)})  # above the {self.sc.goal.kind}"]
        lines += self.w._guarded(f"robot.move({arm}=OVER, duration=2.0)")
        lines += [f"robot.gripper({arm}=1.0)"]
        lines += self.w._guarded(
            f"robot.move({arm}=(OVER[0], OVER[1], OVER[2] + 0.05))  # back off"
        )
        return lines

    def _turn_second(self, obs: Any, r: Readings) -> tuple[str, str]:
        recv = self.sc.receiver
        gap = float(getattr(obs.robot_state, recv).gripper_width_m)
        if gap <= _EMPTY_GAP_M:
            return self._honest_stop(f"The {recv} gripper closed on nothing at the hand-over.")
        goal_lines, goal_words = self._goal_lines(r)
        lines = []
        if self.style.comments:
            lines.append(f"# The {recv} gripper has it; take it to the far side.")
        lines += goal_lines
        lines += self._release_lines(self.sc.second, recv, from_grasp=False, other=self.arm)
        lines += self.w._log_view(None)
        far = "the far side" if self.sc.goal is None else "the goal"
        plan = (
            f"The {recv} fingers stopped {gap * 1000:.1f} mm apart: it holds the {self.sc.noun}. "
            f"The {self.arm} arm moves out of the way, and the {recv} arm carries it to {far} and sets it down. {goal_words}"
        ).strip()
        self.phase = "after"
        return plan, r.fill("\n".join(lines)) + "\n"

    def _turn_after(self, obs: Any, r: Readings) -> tuple[str, str]:
        """The release did not end the episode (a sub-episode has stopped before this)."""
        return self._honest_stop(
            f"The {self.sc.noun} was released but the task is not reported complete."
        )

    def _regrasp(self, gap_m: float) -> tuple[str, str]:
        self.counts["grasps"] += 1
        if self.counts["grasps"] >= _MAX_GRASPS:
            return self._honest_stop("Two grasps closed on nothing.")
        self.events.append("regrasp")
        self.gz_extra += 0.01
        lines = []
        if self.style.comments:
            lines.append("# Closed on nothing: open, back off along the approach, look again.")
        lines += [
            "robot.gripper(**{ARM: 1.0})",
            f"p = np.asarray({self.w._where()})",
            "GZ = GZ - 0.01  # it sits lower than I judged",
        ]
        lines += self.w._guarded(self.w.move("p - PRE * A", grip=f"{self.sc.preshape:.1f}"))
        lines += self.w._log_view(None)
        lines.append(self.w._print_log())
        plan = self.say.pick(
            [
                f"The fingers closed to {gap_m * 1000:.1f} mm: nothing between them. I open, back off along the approach and look again; next time 1 cm deeper.",
                f"Gap {gap_m * 1000:.1f} mm means a miss. Re-open, return to the pre-grasp, re-check, and grasp 1 cm lower.",
            ]
        )
        self.phase = "check"
        return plan, "\n".join(lines) + "\n"

    def _turn_stop(self, obs: Any, r: Readings) -> tuple[str, str]:
        return self._honest_stop(
            "The error did not settle below the tolerance after several corrections."
        )

    def _honest_stop(self, reason: str) -> tuple[str, str]:
        self.events.append("honest_stop")
        self.phase = "end"
        return self.say.stop(reason), self.w.stop(f"Not completed: {reason}")


def _pace(frames: int) -> str:
    """Duration of a held segment: the expert's time at ``HELD_PACE``, to 0.1 s."""
    return f"{max(0.2, round(frames / 30.0 / HELD_PACE, 1)):.1f}"


def _grid(v: float) -> float:
    return round(float(v) * 200.0) / 200.0
