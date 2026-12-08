"""Privileged teacher for the reach, touch and grasp rungs ("learning by cheating").

The teacher reads simulator state to decide what to do (which object is the
target, how tall it is, where the camera really is) and writes each turn as a
student could have written it from its own observations: a short plan that
states what it reads off the image, and one cell that turns those readings and
the logged tool positions into motion. The method in every episode:

1. probe: lower the gripper to a working height and step it along three
   directions (two cells, two images each), logging the exact tool position at
   every image;
2. fit: from four gripper sightings, the image change per metre of motion (a
   local 2x3 map, height included, so the parallax between the gripper's height
   and the object's is removed);
3. go: move above the target's reading; look; correct by the stated error until
   it is under a tolerance; then finish, descend, or descend and close;
4. grasp rungs: read the finger gap from the robot state; lift when it holds
   something, re-open and look again when it closed on nothing.

Readings come from ``Oracle.project`` plus ``ReadingNoise``; every other number
in a cell is a teacher constant on a 5 mm grid or computed in the cell.
``last_metadata["teacher"]`` records each reading with its truth and its span.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from abc_harness.contract import ArmTarget, Observation, Waypoint
from abc_harness.geometry import Pose, quat_from_axes, top_down

from .cells import (
    CLOSE_MARK,
    CORRECT_MARK,
    NEAREST_MARK,
    WRIST_SHOW,
    CellWriter,
    Reading,
    Readings,
    Style,
    fmt,
)
from .interface import Interface, get_interface
from .mapping import fit_affine, fit_jacobian, xy_under
from .noise import NoiseConfig, ReadingNoise
from .plans import FRESH_OPENER, SECOND_OPENER, Phrases, goal_name
from .privileged import FULL_TASKS, Oracle, attach_full_task_plan, region_goal
from .truth import image_truth, long_axis
from .visibility import wrist_view

RUNGS = ("reach_above", "reach", "touch", "grasp_lift", "carry_to", "full")
#: Within this horizontal distance the hovering gripper hides most of the target from the top
#: camera (percept: < 50 % visible in 60 % of states at 2.5 cm hover): keep the earlier reading.
_OCCLUDED_M = 0.05
UNREACHABLE_MARK = "cannot reach:"
#: A restored start's first move: this far up from the start pose (no object height is known yet).
_LOCAL_PROBE_RISE_M = 0.03
#: Wrist-image pixels (640x480) of the target between the fingers for "between", and anywhere in
#: the image for "seen": the segmentation thresholds behind a wrist reading.
_WRIST_BETWEEN_PX = 200
_WRIST_SEEN_PX = 50
#: Before closing, "between" also needs the object's centroid within this many pixels of the point
#: midway between the fingertips: closer, 83 % of v7 grasps held; all grasps, 57 % (210 closes).
_WRIST_CENTRED_PX = 80
#: ... or the point between the fingertips within this many pixels of the object (a large object).
_WRIST_ON_OBJECT_PX = 15
#: The known lateral step of the wrist-map probe, and the largest wrist-directed shift.
_WRIST_PROBE_M = 0.01
_WRIST_SHIFT_MAX_M = 0.05
_NEAREST = re.compile(r"out of reach \((\w+)\); " + NEAREST_MARK + r" \([^)]*\), ([\d.]+) cm away")
_REASON = re.compile(r"reason='(\w+)'")
_EMPTY_GAP_M = 0.004  # fingers closer than this hold nothing
_MAX_CORRECTIONS = 4
#: teacher-v6 gap cells test the finger gap against a grid constant (0.004 sat within 1 mm of a
#: perturbed camera coordinate and tripped the leak scan).
_V6_GAP_M = 0.005
#: teacher-v6 hold checks at the object's top, before any probe: image units per metre of the
#: top camera at the workspace centre (measured at (0.30, 0, 0.05), unperturbed: u = -666 y,
#: v = -790 x; 620-860 across the workspace), rounded, the same constant in every episode.
NOMINAL_SCALE = ((0.0, -670.0), (-780.0, 0.0))


@dataclass(frozen=True)
class TeacherConfig:
    """Teacher settings; ``to_dict`` goes into every episode and the manifest."""

    interface: str = "minimal"
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    reread_target_prob: float = 0.4
    #: Unaided checks may read the target's offset from the gripper when both are close
    #: (smaller, assumed noise); False keeps every gripper reading absolute.
    offset_readings: bool = True
    #: Every check turn states the gripper's and the target's position in the current
    #: image as well as the offset (teacher-v4: readings tied to the image shown).
    explicit_check_readings: bool = False
    #: The view a check turn shows before reading (``top`` = the automatic top view only).
    check_view: str = "top"
    #: teacher-v5: at a check within _OCCLUDED_M of the target, keep the target reading
    #: from the earlier, separated view instead of re-reading it.
    keep_occluded_target: bool = False
    #: teacher-v5: ``carried`` keeps a static target's reading from the earlier clear view at
    #: every check (the gripper is always re-read); it is re-read only when the object has
    #: moved since. ``reread`` reads both positions at every check.
    target_mode: str = "reread"
    #: Scale on the first move toward the target (None: the sampled ``first_gain``); below 1
    #: the first check follows a large miss.
    first_gain: float | None = None
    #: Stop with done() on the last turn when the goal is not confirmed. Contract v3 hides the
    #: turn count from the model, so its teacher keeps working until the cap ends the episode.
    stop_on_last_turn: bool = True
    #: teacher-v6: a rung ends only on evidence. After the final motion a verify turn re-reads the
    #: gripper and the target in the new image and calls done() stating the measured error, or
    #: corrects; touch and grasp_lift decide from the finger gap; a full task reads the object
    #: against the goal after the release. No stop is decided from a count of turns or
    #: corrections, and none from the episode still running (the success detector is off).
    verify_stop: bool = False
    #: teacher-v6b: the verify turn reads the target afresh in the current image (never the
    #: carried or occlusion-kept value), so a wrong earlier reading is caught there.
    verify_reread_target: bool = False
    #: teacher-v6b: the turn-1 target reading is off by this many image units (0-1000 grid) in a
    #: seeded direction, as a misjudged first look; checks carry it, the verify turn catches it.
    first_read_error_units: float = 0.0
    #: The misjudged first reading lies across an elongated object's long axis (beside it).
    stale_read_beside: bool = False
    #: teacher-v7: the acting arm's wrist view where the top view cannot tell: before closing (is
    #: the object between the open fingers?), after closing or lifting, and before and after a
    #: release. Each such turn states what that wrist image shows (segmentation truth).
    wrist_moments: bool = False
    #: A goal start judges its first image with the nominal camera scale (teacher-v6). False: it
    #: probes and fits a measured map like any start, then verifies (one-version data step).
    goal_nominal_check: bool = True
    #: How an off-centre pre-close wrist view is corrected: ``probe`` (two known moves, a fitted
    #: wrist map, a shift) or ``top`` (rise to the hover height and read the target afresh).
    wrist_correction: str = "probe"
    #: Row tags carried into the episode record (origin, student adapter, DAgger round, ...).
    tags: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "noise": self.noise.to_dict()}


@dataclass
class _Sighting:
    """One top image of the gripper: its exact logged position, true pixel, stated reading."""

    position: tuple[float, float, float]
    truth_uv: tuple[float, float]
    reading: tuple[int, int] | None = None


class TeacherPolicy:
    """``reset``/``act`` policy over a live ``AbcCodeEnv``; privileged reads go through ``Oracle``."""

    name = "teacher"

    def __init__(self, env: Any, *, seed: int, config: TeacherConfig | None = None) -> None:
        self.env = env
        self.seed = int(seed)
        self.config = config or TeacherConfig()
        self.interface: Interface = get_interface(self.config.interface)
        self.metadata: dict[str, Any] = {"teacher": self.config.to_dict()}
        self.last_metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------ lifecycle
    def reset(self, observation: Observation) -> None:
        if self.env.task.rung is None and self.env.task.name in FULL_TASKS:
            attach_full_task_plan(self.env)
        self.oracle = Oracle(self.env)
        self._episode_sent = False
        self.rung = self.env.task.rung or "full"
        if self.rung not in RUNGS:
            raise ValueError(f"Expected a rung in {list(RUNGS)}, got {self.rung!r}")
        self.rng = np.random.default_rng([self.seed, 7919])
        self.noise = ReadingNoise(self.rng, self.config.noise)
        self.say = Phrases(self.rng)
        self.style = Style.sample(self.rng)
        self.target = self.oracle.target()
        self.target_read_xy: tuple[float, float] | None = None
        self.designator = self.target.designator
        self.arm = self._choose_arm()
        self.writer = CellWriter(self.style, self.interface, self.arm)
        self.renders: list[dict[str, Any]] = []
        # What each top image really shows (perception-row labels), keyed by render time.
        self.truths: dict[float, dict[str, Any]] = {}
        for image in observation.images:
            if image.camera == "top":
                self.truths[float(image.time_s)] = image_truth(self.oracle, image.time_s)
        self._hook_renders()
        self.sightings: list[_Sighting] = []
        if self.interface.one_cell_probe:
            # The first image already shows the gripper at its start pose: sighting 0.
            home = self.oracle.tool(self.arm)
            self.sightings.append(_Sighting(home, self.oracle.project(home)))
        self.phase = "probe1"
        self.stage = "hover"
        # Started from a restored mid-episode state (a student's): no track of earlier looks.
        self.restored = bool(getattr(self.env, "options", {}).get("reset"))
        if self.restored:
            self.stage = "servo"
        start = (getattr(self.env, "options", {}) or {}).get("reset") or {}
        if (
            self.config.verify_stop
            and start.get("type") == "goal"
            and self.config.goal_nominal_check
        ):
            # A start at (or a few cm from) the goal: judge from the first image whether to stop.
            self.phase = "verify0"
        self.pending: str | None = None  # where a check's "close enough" branch leads
        self.derived: list[float] = []  # numbers computed from readings (leak scan exempts them)
        self.events: list[str] = []
        self.yaw = 0.0
        self.misread: tuple[str, tuple[float, float, float]] | None = None
        self.target_reading: tuple[int, int] | None = None
        self.height: float | None = None
        self.counts = {"corrections": 0, "unreachable": 0, "grasps": 0, "low": 0}
        self.wrist_shown: str | None = None  # the moment the last cell's wrist image shows
        self.reread_next = False  # the next check reads the target afresh (after a wrist miss)
        self.reread_shifts: list[float] = []  # object displacement (m) at each recovery re-read
        self.wrist_frames: list[dict[str, Any]] = []  # what each acting-arm wrist frame showed
        self.wrist_truth: list[dict[str, Any]] = []
        rng = self.rng
        self.params: dict[str, Any] = {
            "work_h_m": _grid(rng.uniform(0.10, 0.13)),
            "above_m": _grid(rng.uniform(0.065, 0.085)),
            "tol_m": float(rng.choice([0.015, 0.02, 0.02, 0.025])),
            "gain": float(rng.choice([1.0, 1.0, 0.9, 0.8])),
            "axes": [str(a) for a in rng.permutation(["x", "y", "z"])],
            "lift_m": _grid(rng.uniform(0.08, 0.12)),
            "servo_above_m": _grid(rng.uniform(0.025, 0.04)),
            "tol_hover_m": float(rng.choice([0.02, 0.025, 0.03])),
            # Sources of remaining error that leave the readings correct: a probe that
            # samples less of the image (a cruder map), and a first move that stops short.
            "probe_scale": float(rng.choice([1.0, 1.0, 0.6, 0.4])),
            "first_gain": float(rng.choice([1.0, 1.0, 0.8, 0.6])),
        }
        if self.config.first_gain is not None:
            self.params["first_gain"] = float(self.config.first_gain)
        if self.restored and self.rung == "reach_above":
            # From a restored state the work happens at the rung's own height: 5-10 cm above the top.
            self.params["servo_above_m"] = self.params["above_m"]
        others = self.oracle.other_objects(self.target.name)
        if others and self.noise.misread():
            name = str(rng.choice(sorted(others)))
            self.misread = (name, others[name])
            self.events.append("misread_target")
        self.metadata["episode"] = {
            "rung": self.rung,
            "arm": self.arm,
            "style": self.style.to_dict(),
            "params": dict(self.params),
            "target": asdict(self.target),
            "misread": self.misread[0] if self.misread else None,
            "interface": self.interface.to_dict(),
            "privileged": self.oracle.privileged_values(),
            "reading_source": self.noise.source,
            "noise_scale": 0.0 if self.noise.source == "true" else self.config.noise.scale,
            "restored": self.restored,
            "check_view": self.config.check_view,
            "tags": {**self.config.tags, "target_mode": self.config.target_mode}
            if self.config.explicit_check_readings
            else dict(self.config.tags),
        }

    def act(self, observation: Observation) -> str | None:
        self._absorb_images(observation)
        # The gripper looks different in each orientation: one reading bias per orientation.
        quat = observation.robot_state.arm(self.arm).pose.quat
        self.look = ",".join(f"{abs(v):.1f}" for v in quat)
        readings = Readings()
        self._read_branch(observation.feedback or "")
        phase = self.phase
        # The placing check places (and calls done) or corrects; the turn limit ends it either way.
        if (
            self.config.stop_on_last_turn
            and observation.turns_remaining <= 1
            and phase not in ("probe1", "carry_check")
        ):
            plan, cell = self._honest_stop("This is the last turn and the goal is not confirmed.")
        elif UNREACHABLE_MARK in (observation.feedback or "") and phase in (
            "check",
            "low",
            "verify",
        ):
            plan, cell = self._turn_unreachable(observation)
        else:
            shown, self.wrist_shown = self.wrist_shown, None
            plan, cell = getattr(self, f"_turn_{phase}")(observation, readings)
            if shown is not None and phase not in ("wrist_grasp", "wrist_place"):
                gap = float(observation.robot_state.arm(self.arm).gripper_width_m)
                plan = (
                    self.say.wrist_after(
                        self.designator,
                        self._wrist_state(shown),
                        shown,
                        empty=gap <= _EMPTY_GAP_M,
                    )
                    + " "
                    + plan
                )
        near = _NEAREST.search(observation.feedback or "") if self.interface.kinematics else None
        if near:
            self.events.append("ik_nearest")
            plan = self.say.ik_nearest(near.group(1), float(near.group(2))) + " " + plan
        reply = compose_reply(plan, cell)
        self.last_metadata = {
            "raw_text": reply,
            "teacher": {
                "phase": phase,
                "readings": [asdict(r) for r in readings.items],
                "events": list(self.events),
                "derived": list(self.derived),
                "reread_shifts": list(self.reread_shifts),
                "wrist": list(self.wrist_truth),
                "reading_source": self.noise.source,
                "image_truth": [
                    self.truths[float(im.time_s)]
                    for im in observation.images
                    if im.camera == "top" and float(im.time_s) in self.truths
                ],
            },
        }
        if not getattr(self, "_episode_sent", False):
            # run_episode records policy.metadata before reset; the episode record rides on turn 1
            # (whatever its phase: a goal start opens with a verify turn).
            self._episode_sent = True
            self.last_metadata["teacher"]["episode"] = self.metadata["episode"]
        return cell

    # ------------------------------------------------------------------ privileged plumbing
    def _choose_arm(self) -> str:
        start = (getattr(self.env, "options", {}) or {}).get("reset") or {}
        arm = (start.get("params") or {}).get("arm")
        if start.get("type") == "goal" and arm in ("left", "right"):
            return arm  # the arm the start state put at (or near) the goal
        y = self.target.center[1]
        if abs(y) < 0.03:
            return str(self.rng.choice(["left", "right"]))
        return "left" if y > 0 else "right"

    def _grasp_yaw(self) -> float:
        ex, ey = self.target.extent_xy_m
        # top_down(0) closes the fingers along W y: close across the narrower side.
        return math.pi / 2 if ey > ex + 0.01 else 0.0

    def _hook_renders(self) -> None:
        """Record the true tool point at every top render (runner side, never shown)."""
        backend = self.oracle.backend
        original = backend.render

        def render(camera: str, depth: bool = False):
            frame = original(camera, depth)
            if camera == "top":
                tool = tuple(float(v) for v in backend.get_state().arm(self.arm).pose.position)
                self.renders.append(
                    {"time_s": float(frame.time_s), "tool": tool, "uv": self.oracle.project(tool)}
                )
                self.truths[float(frame.time_s)] = image_truth(self.oracle, frame.time_s)
            elif camera == f"{self.arm}_wrist" and self.config.wrist_moments:
                self.wrist_frames.append(wrist_view(backend, self.target.name, self.arm))
            return frame

        backend.render = render

    def _absorb_images(self, observation: Observation) -> None:
        """Each top image after a cell is one logged sighting, in the order the cell made them."""
        if observation.turn == 0:
            return
        for image in observation.images:
            if image.camera != "top":
                continue
            match = [r for r in self.renders if abs(r["time_s"] - float(image.time_s)) < 1e-9]
            if not match:
                raise RuntimeError(f"No top render at t={image.time_s} for image {image.label!r}")
            self.sightings.append(_Sighting(match[-1]["tool"], match[-1]["uv"]))

    def _reachable(self, points: list[tuple[float, float, float]], yaw: float) -> bool:
        """Whether the arm can pass through ``points`` (privileged planning, nothing moves)."""
        waypoints = [Waypoint(**{self.arm: ArmTarget(Pose(p, top_down(yaw)), 1.0)}) for p in points]
        return self.oracle.backend.check(waypoints).status == "ok"

    # ------------------------------------------------------------------ readings
    def _coords(self, uv: tuple[int, int]) -> str:
        if self.interface.coords == "pixel":
            return self.say.pick(
                [f"pixel ({uv[0]}, {uv[1]})", f"({uv[0]}, {uv[1]})", f"u={uv[0]}, v={uv[1]}"]
            )
        return self.say.pick(
            [
                f"({uv[0]}, {uv[1]})",
                f"image coordinates ({uv[0]}, {uv[1]})",
                f"x={uv[0]}, y={uv[1]}",
            ]
        )

    def _read_gripper(self, idx: int) -> Reading:
        s = self.sightings[idx]
        uv = self.noise.read(f"gripper:{self.look}", "gripper", s.truth_uv)
        s.reading = self.interface.to_coords(uv)
        return Reading(f"gripper_{idx}", "gripper", s.reading, self.interface.to_coords(s.truth_uv))

    def _read_target(self) -> Reading:
        top = (self.target.center[0], self.target.center[1], self.target.top_z_m)
        truth = self.oracle.project(top)
        if self.misread is not None:
            uv = self.noise.read(
                f"object:{self.misread[0]}", "object", self.oracle.project(self.misread[1])
            )
        else:
            uv = self.noise.read("object:target", "object", truth)
        self.target_reading = self.interface.to_coords(uv)
        self.target_read_xy = tuple(self.oracle.target().center[:2])
        return Reading("target", "object", self.target_reading, self.interface.to_coords(truth))

    def _misjudge(self, t: Reading) -> Reading:
        """The first look at the target, off by ``first_read_error_units`` (a misjudged reading); with
        ``stale_read_beside``, across an elongated object's long axis, so the approach lands beside it
        rather than off one end."""
        a = self.rng.uniform(0.0, 2 * math.pi)
        e = self.config.first_read_error_units
        u, v = t.value
        angle, _ = (
            long_axis(self.oracle, self.target.name) if self.config.stale_read_beside else (None, 0)
        )
        if angle is not None:
            # Image long axis (u right, v down) is (cos, -sin); across it, either side, in pixels.
            side = 1.0 if self.rng.random() < 0.5 else -1.0
            du, dv = side * math.sin(math.radians(angle)), side * math.cos(math.radians(angle))
            h, w = self.interface.image_size
            gu, gv = (
                du * 1000.0 / w,
                dv * 1000.0 / h,
            )  # the 0-1000 grid stretches the axes unequally
            a = math.atan2(gv, gu)
        wrong = (int(round(u + e * math.cos(a))), int(round(v + e * math.sin(a))))
        self.target_reading = wrong
        self.events.append("first_read_wrong")
        return Reading(t.name, t.kind, wrong, t.truth)

    def _target_moved(self) -> bool:
        """The target moved more than 1 cm since it was last read (a nudge, a slip)."""
        if self.target_read_xy is None:
            return True
        now = self.oracle.target().center[:2]
        return (
            float(np.hypot(now[0] - self.target_read_xy[0], now[1] - self.target_read_xy[1])) > 0.01
        )

    def _read_angle(self) -> Reading | None:
        """The target's long axis in the image (degrees), when it has one."""
        truth = self.truths[max(self.truths)]["target"]["angle_deg"]
        if truth is None:
            return None
        value = (
            truth
            if self.noise.source == "true"
            else truth + self.rng.normal(0.0, self.config.noise.angle_sigma_deg)
        )
        value = round(value) % 180
        return Reading("angle", "angle", (float(value),), (float(truth),))

    def _read_height(self) -> Reading:
        self.height = self.noise.height(self.target.top_z_m)
        return Reading("height", "height", (self.height,), (self.target.top_z_m,))

    # ------------------------------------------------------------------ the cell's arithmetic
    def _jacobian(self, upto: int) -> np.ndarray:
        idx = [i for i, s in enumerate(self.sightings) if s.reading is not None and i < upto]
        xs = [self.sightings[i].position for i in idx]
        us = [self.sightings[i].reading for i in idx]
        if self.style.estimator == "diff":
            return fit_jacobian(xs, us)
        return fit_affine(xs, us)[:, :3]

    def _error_at(self, idx: int) -> np.ndarray:
        jac = self._jacobian(idx + 1 if self.style.refit else 4)
        s = self.sightings[idx]
        goal = xy_under(jac, s.position, s.reading, self.target_reading, self.height)
        return goal - np.asarray(s.position[:2])

    # ------------------------------------------------------------------ turns
    def _local_probe_plan(self) -> None:
        """From a restored state: rise 3 cm from the start pose, then two small known steps toward the
        target, so one cell gives a local map (privileged reachability check)."""
        start = np.asarray(self.oracle.tool(self.arm))
        c = np.asarray(self.target.center)
        # 3 cm above where the grasp point starts (the robot state the model sees), never a height
        # taken from the object: nothing about the object has been measured yet.
        z = min(float(start[2]) + _LOCAL_PROBE_RISE_M, 0.30)
        self.derived.append(z)
        sx = 1.0 if c[0] > start[0] else -1.0
        sy = 1.0 if c[1] > start[1] else -1.0
        for scale in (1.0, 0.7, 0.5, -1.0):
            size = self.rng.uniform(0.03, 0.05) * abs(scale)
            flip = -1.0 if scale < 0 else 1.0  # last resort: step away from the target instead
            steps = [(_grid(flip * sx * size), 0.0, 0.0), (0.0, _grid(flip * sy * size), 0.0)]
            if self.rng.random() < 0.5:
                steps.reverse()
            p = np.array([start[0], start[1], z])
            points = [tuple(p)]
            for st in steps:
                p = p + np.asarray(st)
                points.append(tuple(p))
            if self._reachable(points, 0.0):
                break
        self.probe = {"offset": (0.0, 0.0, z), "steps": steps}

    def _probe_plan(self) -> None:
        """Working height, first offset and three probe steps the arm can reach (privileged check)."""
        if self.restored:
            return self._local_probe_plan()
        start = np.asarray(self.oracle.tool(self.arm))
        inward = -1.0 if self.arm == "left" else 1.0
        ty = self.target.center[1]
        for shrink in (1.0, 0.8, 0.6, 0.45):
            shrink *= self.params["probe_scale"]
            rng = self.rng
            h = self.params["work_h_m"]
            off = (_grid(rng.uniform(0.0, 0.05)), _grid(inward * rng.uniform(0.0, 0.06)), h)
            p = np.array([start[0] + off[0], start[1] + off[1], h])
            points, steps = [tuple(p)], []
            for axis in self.params["axes"]:
                if axis == "x":
                    size = rng.uniform(0.08, 0.14) * shrink * (1 if p[0] < 0.28 else -1)
                    step = (_grid(size), 0.0, 0.0)
                elif axis == "y":
                    sign = 1.0 if ty > p[1] else -1.0
                    step = (0.0, _grid(sign * rng.uniform(0.08, 0.14) * shrink), 0.0)
                else:
                    size = rng.uniform(0.04, 0.06) * shrink
                    sign = 1.0 if p[2] + size <= 0.165 else -1.0
                    step = (0.0, 0.0, _grid(sign * size))
                p = p + np.asarray(step)
                points.append(tuple(p))
                steps.append(step)
            if self._reachable(points, 0.0):
                break
        self.probe = {"offset": off, "steps": steps}

    def _turn_probe1(self, obs: Observation, r: Readings) -> tuple[str, str]:
        self._probe_plan()
        t = self._read_target()
        if self.config.first_read_error_units > 0:
            t = self._misjudge(t)
        if self.interface.one_cell_probe:
            return self._probe_one_cell(t, r)
        step = self.probe["steps"][0]
        axis = self.params["axes"][0]
        side = "left" if self.target.center[1] > 0 else "right"
        plan = self.say.first(
            self.designator,
            self._coords(self.target_reading),
            self.arm,
            side,
            self.params["work_h_m"],
            self.say.step_words(axis, sum(step)),
        )
        off = self.probe["offset"]
        cell = self.writer.probe_first(r, t, to_h=(off[0], off[1], off[2]), step=step, yaw=self.yaw)
        self.phase = "probe2"
        return plan, cell

    def _probe_one_cell(self, t: Reading, r: Readings) -> tuple[str, str]:
        home = self._read_gripper(0) if self.interface.gripper_by == "eye" else None
        if self.restored:
            flat = [("x" if st[0] else "y", st) for st in self.probe["steps"]]
        else:
            flat = [
                (a, st)
                for a, st in zip(self.params["axes"], self.probe["steps"], strict=True)
                if a != "z"
            ]
        side = "left" if self.target.center[1] > 0 else "right"
        plan = self.say.first_one_cell(
            self.designator,
            self._coords(self.target_reading),
            self.arm,
            side,
            self._coords(home.value) if home else None,
            self.params["work_h_m"],
            [self.say.step_words(a, sum(st)) for a, st in flat],
        )
        off = self.probe["offset"]
        rise = None
        if self.restored:
            rise = _LOCAL_PROBE_RISE_M
            plan = (
                self._situation(t.value, home.value if home else None)
                + " "
                + self.say.local_probe(
                    self._coords(self.target_reading),
                    self._coords(home.value) if home else None,
                    rise,
                    [self.say.step_words(a, sum(st)) for a, st in flat],
                )
            )
        cell = self.writer.probe_fast(
            r, t, home, (off[0], off[1], off[2]), [st for _, st in flat], rise=rise
        )
        self.phase = "go"
        return plan, cell

    def _situation(self, target_uv: tuple, gripper_uv: tuple | None) -> str:
        """What the first image shows, in image terms only: where the grasp point appears relative
        to the target (both read in this image); no distance before a map is measured."""
        if gripper_uv is None:
            return self.say.situation_unseen(self.arm, self.designator)
        du, dv = gripper_uv[0] - target_uv[0], gripper_uv[1] - target_uv[1]
        parts = []
        if abs(du) > 30:
            parts.append("left of" if du < 0 else "right of")
        if abs(dv) > 30:
            parts.append("above" if dv < 0 else "below")
        return self.say.situation(self.arm, " and ".join(parts), self.designator)

    def _turn_probe2(self, obs: Observation, r: Readings) -> tuple[str, str]:
        g0, g1 = self._read_gripper(0), self._read_gripper(1)
        (sb, sc), (ab, ac) = self.probe["steps"][1:], self.params["axes"][1:]
        plan = self.say.second(
            self.arm,
            self._coords(g0.value),
            self._coords(g1.value),
            self.say.step_words(ab, sum(sb)),
            self.say.step_words(ac, sum(sc)),
        )
        cell = self.writer.probe_second(r, g0, g1, sb, sc)
        self.phase = "go"
        return plan, cell

    def _turn_go(self, obs: Observation, r: Readings) -> tuple[str, str]:
        first = 1 if self.interface.one_cell_probe else 2
        grips = (
            {i: self._read_gripper(i) for i in range(first, 4)}
            if self.interface.gripper_by == "eye"
            else {}
        )
        target = None
        if self.rng.random() < self.config.reread_target_prob:
            first = np.asarray(self.target_reading, float)
            target = self._read_target()
            # both readings were stated in whole grid units; so is their average
            self.target_reading = tuple(
                int(round(v)) for v in (first + np.asarray(target.value, float)) / 2
            )
        height = self._read_height()
        new_yaw = None
        angle = None
        if self.rung in ("touch", "grasp_lift"):
            angle = self._read_angle()
            if angle is None:
                new_yaw = self._grasp_yaw()
                self.yaw = new_yaw
        above = self.params["servo_above_m"] if self.restored else self.params["above_m"]
        self.hover = self.height + above
        plan = self.say.go(
            self.arm,
            [self._coords(g.value) for _, g in sorted(grips.items())],
            self.designator,
            self.height,
            above,
            self._coords(target.value) if target else None,
            self.style.estimator,
        )
        cell = self.writer.go_hover(
            r,
            grips,
            height,
            target,
            above,
            new_yaw,
            angle=angle,
            first_gain=self.params["first_gain"],
        )
        if angle is not None:
            plan += " " + self.say.angle(self.designator, int(round(angle.value[0])))
        if self.params["first_gain"] < 1.0:
            plan += " " + self.say.coarse(self.params["first_gain"])
        self.phase = "check"
        return plan, cell

    def _close_action(self) -> tuple[str, str, str]:
        """(cell body on a small error, plan words, next phase) for this stage and rung.

        High above the object the parallax term depends on the map's least certain
        column, so the first small error only brings the gripper down to just above
        the object's top; the rung's own action follows a second check from there.
        """
        h = self.height
        if self.stage == "hover":
            z = h + self.params["servo_above_m"]
            self.derived.append(z)
            body = self.writer.descend_block(fmt(z), then_close=False)
            return (
                body,
                f"take out the small remaining error while lowering to {z * 100:.1f} cm, then check again from close by",
                "servo",
            )
        if self.config.verify_stop and self.rung in ("reach_above", "reach"):
            if self.rung == "reach_above":
                z_expr, what = (
                    self.writer.n["hover"],
                    "take out the remaining error at the hover height",
                )
            else:
                z = max(0.015, h + float(self.rng.choice([-0.01, -0.005, 0.0])))
                self.derived.append(z)
                z_expr, what = (
                    fmt(z),
                    f"descend to {z * 100:.1f} cm, taking out the remaining error",
                )
            self.final_z = z_expr
            body = self.writer.descend_block(z_expr, then_close=False)
            return body, self.say.settle(what), "verify"
        if self.rung == "reach_above":
            msg = f"The {self.arm} gripper hovers above {self.designator}; last measured error under tolerance."
            body = self.writer.descend_block(self.writer.n["hover"], then_close=False)
            return (
                body + f"\ndone({msg!r})",
                "take out the remaining error at the hover height and call done()",
                "end",
            )
        if self.rung == "reach":
            z = max(0.015, h + float(self.rng.choice([-0.01, -0.005, 0.0])))
            self.derived.append(z)
            body = self.writer.descend_block(fmt(z), then_close=False)
            return (
                body,
                f"descend to {z * 100:.1f} cm, correcting the small remaining error on the way",
                "low",
            )
        z = max(0.012, h * 0.5)
        self.grasp_z = z
        self.derived.append(z)
        if self.config.wrist_moments and self.rung in ("grasp_lift", "carry_to", "full"):
            body = self.writer.descend_block(fmt(z), then_close=False) + "\n" + WRIST_SHOW
            return (
                body,
                f"descend to {z * 100:.1f} cm, taking out the small remaining error, and look through the {self.arm} wrist camera before closing",
                "wrist_grasp",
            )
        if self.rung in ("carry_to", "full"):
            # Seven turns leave no room for a separate lift: close and lift in one cell.
            lift = self.params["lift_m"]
            body = self.writer.descend_block(fmt(z), then_close=True, lift_m=lift)
            return (
                body,
                f"descend to {z * 100:.1f} cm, taking out the small remaining error, close the fingers and lift {lift * 100:.0f} cm",
                "grasp",
            )
        body = self.writer.descend_block(fmt(z), then_close=True)
        return (
            body,
            f"descend to {z * 100:.1f} cm, taking out the small remaining error, and close the fingers",
            "grasp",
        )

    def _tol(self) -> float:
        return self.params["tol_hover_m"] if self.stage == "hover" else self.params["tol_m"]

    def _z_expr(self) -> str:
        """Height a correction keeps: the hover height, or just above the object's top."""
        if self.stage == "hover":
            return self.writer.n["hover"]
        return fmt(self.height + self.params["servo_above_m"])

    def _read_offset(self, idx: int) -> Reading | None:
        """Target minus gripper in one image, when they are close enough to judge together."""
        top = (self.target.center[0], self.target.center[1], self.target.top_z_m)
        t = np.asarray(self.oracle.project(top))
        truth = t - np.asarray(self.sightings[idx].truth_uv)
        if self.misread is not None or np.hypot(*truth) > self.config.noise.offset_max_px:
            return None
        noisy = self.noise.read_offset(tuple(truth))
        h, w = self.interface.image_size
        k = (1.0, 1.0) if self.interface.coords == "pixel" else (1000.0 / w, 1000.0 / h)
        value = (round(noisy[0] * k[0]), round(noisy[1] * k[1]))
        self.offset = value
        return Reading(
            f"offset_{idx}", "offset", value, (round(truth[0] * k[0]), round(truth[1] * k[1]))
        )

    def _turn_check(self, obs: Observation, r: Readings) -> tuple[str, str]:
        idx = len(self.sightings) - 1
        if self.interface.gripper_by == "marker":
            return self._check_marker(idx, r)
        if self.config.explicit_check_readings:
            return self._check_subtract(idx, r)
        rel = self._read_offset(idx) if self.config.offset_readings else None
        if rel is not None:
            return self._check_relative(idx, rel, r)
        g = self._read_gripper(idx)
        target = None
        misread_fix = None
        if self.misread is not None:
            misread_fix = "a different object"
            self.misread = None
            target = self._read_target()
            self.events.append("misread_corrected")
        body, words, nxt = self._close_action()
        plan = self.say.check(
            self._coords(g.value),
            self._tol(),
            words,
            self._coords(target.value) if target else None,
            self.designator,
            misread_fix,
        )
        cell = self.writer.check(
            r,
            idx,
            g,
            target,
            self._tol(),
            body,
            self._z_expr(),
            self.params["gain"],
            self.style.refit,
        )
        self._expect(nxt)
        return plan, cell

    def _check_relative(self, idx: int, rel: Reading, r: Readings) -> tuple[str, str]:
        body, words, nxt = self._close_action()
        plan = self.say.check_offset(
            self._offset_words(rel.value), self.designator, self._tol(), words
        )
        cell = self.writer.check(
            r,
            idx,
            None,
            None,
            self._tol(),
            body,
            self._z_expr(),
            self.params["gain"],
            False,
            rel=rel,
            view=self.config.check_view,
        )
        self._expect(nxt)
        return plan, cell

    def _check_subtract(
        self,
        idx: int,
        r: Readings,
        z_expr: str | None = None,
        body_close: tuple | None = None,
        clear_z: str | None = None,
    ) -> tuple[str, str]:
        """teacher-v4: read the gripper and the target in this image, subtract in code, refit the map
        from every logged (pose, reading) pair, then correct or finish."""
        g = self._read_gripper(idx)
        hidden = (
            self.config.keep_occluded_target and self.oracle.target_error_m(self.arm) < _OCCLUDED_M
        )
        fresh = (self.config.verify_reread_target and self.phase == "verify") or self.reread_next
        recovery, before = self.reread_next, self.target_reading
        if self.reread_next:
            # How far the object moved since the reset when a recovery re-reads it (selection drops
            # recoveries whose object was pushed before the fresh look).
            now = self.oracle.target().center
            self.reread_shifts.append(round(math.dist(now[:2], self.target.center[:2]), 4))
        self.reread_next = False
        hidden = hidden and not fresh
        carried = (
            not hidden
            and not fresh
            and self.config.target_mode == "carried"
            and self.misread is None
            and not self._target_moved()
        )
        if self.config.target_mode == "carried" and not hidden and not carried:
            self.events.append("target_reread_moved")
        t = None if hidden or carried else self._read_target()
        body, words, nxt = body_close or self._close_action()
        pairs = sum(1 for s in self.sightings[: idx + 1] if s.reading is not None)
        plan = self.say.subtract(
            self.designator,
            self._coords(t.value if t else self.target_reading),
            self.arm,
            self._coords(g.value),
            pairs,
            self._tol(),
            words,
            fresh=t is not None,
        )
        if recovery and t is not None and before is not None:
            moved = math.dist(before, t.value)
            plan = (
                self.say.reread_compare(
                    self.designator, self._coords(before), self._coords(t.value), moved <= 15
                )
                + " "
                + plan
            )
        if hidden:
            self.events.append("target_kept_occluded")
            plan = (
                self.say.occluded(self.designator, self._coords(self.target_reading)) + " " + plan
            )
        elif carried:
            self.events.append("target_carried")
            plan = self.say.carried(self.designator, self._coords(self.target_reading)) + " " + plan
        cell = self.writer.check(
            r,
            idx,
            None,
            None,
            self._tol(),
            body,
            z_expr or self._z_expr(),
            self.params["gain"],
            False,
            absolute=(g, t),
            view=self.config.check_view,
            kept="carried" if carried else "hidden",
            clear_z=clear_z,
        )
        self._expect(nxt)
        return plan, cell

    def _check_marker(
        self,
        idx: int,
        r: Readings,
        z_expr: str | None = None,
        body_close: tuple | None = None,
        clear_z: str | None = None,
    ) -> tuple[str, str]:
        """Aided: the cell measured the gripper with marker_position; the target is re-read by eye."""
        target = None
        misread_fix = None
        if self.misread is not None:
            misread_fix, self.misread = "a different object", None
            target = self._read_target()
            self.events.append("misread_corrected")
            average = False
        elif self.rng.random() < 0.5:
            first = np.asarray(self.target_reading, float)
            target = self._read_target()
            self.target_reading = tuple((first + np.asarray(target.value, float)) / 2)
            average = True
        else:
            average = False
        body, words, nxt = body_close or self._close_action()
        plan = self.say.check_marker(
            self.designator,
            self._coords(target.value) if target else None,
            self._tol(),
            words,
            misread_fix,
            average,
        )
        cell = self.writer.check(
            r,
            idx,
            None,
            target,
            self._tol(),
            body,
            z_expr or self._z_expr(),
            self.params["gain"],
            self.style.refit,
            average_target=average,
            clear_z=clear_z,
        )
        self._expect(nxt)
        return plan, cell

    def _offset_words(self, v: tuple[int, int]) -> str:
        unit = "px" if self.interface.coords == "pixel" else "units"
        horiz = f"{abs(v[0])} {unit} {'right of' if v[0] > 0 else 'left of'}"
        vert = f"{abs(v[1])} {unit} {'below' if v[1] > 0 else 'above'}"
        return f"{horiz} and {vert} the gripper tip, i.e. ({v[0]}, {v[1]})"

    def _expect(self, nxt: str) -> None:
        """The check cell just written leads to ``nxt`` if it prints the close branch."""
        self.pending = nxt

    def _read_branch(self, feedback: str) -> None:
        """Advance on what the last check cell printed, exactly as a student reads its output."""
        nxt, self.pending = self.pending, None
        if nxt is None:
            return
        if CLOSE_MARK in feedback:
            if nxt == "servo":
                self.stage = "servo"
            else:
                self.phase = nxt
        elif CORRECT_MARK in feedback:
            self.counts["corrections"] += 1
            if self.counts["corrections"] > _MAX_CORRECTIONS and not self.config.verify_stop:
                self.phase = "stop"

    def _turn_low(self, obs: Observation, r: Readings) -> tuple[str, str]:
        """Down at the object and the rung not met: correct horizontally at this height."""
        self.counts["low"] += 1
        if self.counts["low"] > 2:
            return self._honest_stop("Two corrections at the object did not complete the rung.")
        idx = len(self.sightings) - 1
        z = self.sightings[idx].position[2]
        if self.config.explicit_check_readings:
            body = (
                "print('within tolerance at this height; trying 1 cm lower')\n"
                + self.writer.descend_block(
                    fmt(max(0.012, z - 0.01)), then_close=self.rung == "touch"
                )
            )
            plan, cell = self._check_subtract(
                idx, r, z_expr=fmt(z), body_close=(body, "go 1 cm lower", "low")
            )
            self.pending = None  # the low phase decides on its own counter
            return self.say.low(
                "both positions are re-read below", "the position"
            ) + " " + plan, cell
        rel = self._read_offset(idx)
        g = None if rel is not None else self._read_gripper(idx)
        seen = self._offset_words(rel.value) if rel is not None else self._coords(g.value)
        plan = self.say.low(seen, "the position")
        body = (
            "print('within tolerance at this height; trying 1 cm lower')\n"
            + self.writer.descend_block(fmt(max(0.012, z - 0.01)), then_close=self.rung == "touch")
        )
        cell = self.writer.check(
            r,
            idx,
            g,
            None,
            self.params["tol_m"],
            body,
            fmt(z),
            self.params["gain"],
            self.style.refit and rel is None,
            rel=rel,
        )
        return plan, cell

    def _turn_grasp(self, obs: Observation, r: Readings) -> tuple[str, str]:
        gap = float(obs.robot_state.arm(self.arm).gripper_width_m)
        if gap > _V6_GAP_M and self.rung == "touch" and self.config.verify_stop:
            return self._gap_done(gap, f"the fingers are on {self.designator}", "Touching")
        if gap > _EMPTY_GAP_M and self.rung == "touch":
            return self._honest_stop("The fingers closed on something but no touch was detected.")
        if gap > _EMPTY_GAP_M and self.rung in ("carry_to", "full"):
            return self._turn_carry(obs, r)  # already lifted in the closing cell
        if gap > _EMPTY_GAP_M:
            self.phase = "lifted"
            if self.config.wrist_moments:
                self.wrist_shown = "post_lift"
            return self.say.lift(gap * 1000, self.params["lift_m"]), self.writer.lift(
                self.params["lift_m"], wrist=self.config.wrist_moments
            )
        return self._regrasp(gap)

    def _turn_lifted(self, obs: Observation, r: Readings) -> tuple[str, str]:
        gap = float(obs.robot_state.arm(self.arm).gripper_width_m)
        if gap > _EMPTY_GAP_M and self.rung in ("carry_to", "full"):
            return self._turn_carry(obs, r)
        if gap > _V6_GAP_M and self.config.verify_stop:
            return self._gap_done(gap, f"{self.designator} is held and lifted", "Holding")
        if gap > _EMPTY_GAP_M:
            return self._honest_stop("It is held but the lift did not complete the rung.")
        return self._regrasp(gap)

    def _read_goal(self) -> Reading:
        (gx, gy, gz), _ = region_goal(self.oracle)
        truth = self.oracle.project((gx, gy, gz))
        uv = self.noise.read("object:goal", "object", truth)
        self.goal_reading = self.interface.to_coords(uv)
        return Reading("goal", "object", self.goal_reading, self.interface.to_coords(truth))

    def _turn_carry(self, obs: Observation, r: Readings) -> tuple[str, str]:
        """Held and lifted: read the goal and its height in this view, refit, carry over it."""
        idx = len(self.sightings) - 1
        g = self._read_gripper(idx)
        goal = self._read_goal()
        (_, _, top), words = region_goal(self.oracle)
        self.goal_h = self.noise.height(top) if top > 0 else 0.0
        h_read = Reading("goal_height", "height", (self.goal_h,), (top,))
        z_now = self.sightings[idx].position[2]
        self.carry_z = _grid(max(z_now, self.goal_h + 0.5 * self.height + 0.06))
        self.derived.append(self.carry_z)
        plan = self.say.carry(
            self.designator,
            words,
            self._coords(goal.value),
            self.goal_h,
            self._coords(g.value),
            sum(1 for s in self.sightings[: idx + 1] if s.reading is not None) + 1,
            self.carry_z,
        )
        cell = self.writer.carry(r, idx, g, goal, h_read, self.carry_z)
        self.phase = "carry_check"
        self.stage = "servo"
        return plan, cell

    def _turn_carry_check(self, obs: Observation, r: Readings) -> tuple[str, str]:
        gap = float(obs.robot_state.arm(self.arm).gripper_width_m)
        if gap <= _EMPTY_GAP_M:
            return self._honest_stop(
                f"The fingers closed to {gap * 1000:.1f} mm: the object slipped out on the way."
            )
        idx = len(self.sightings) - 1
        g = self._read_gripper(idx)
        (gx, gy, _), words = region_goal(self.oracle)
        tool = np.asarray(self.oracle.tool(self.arm))
        hidden = float(np.hypot(gx - tool[0], gy - tool[1])) < _OCCLUDED_M
        carried = not hidden and self.config.target_mode == "carried"  # the goal never moves
        goal = None if hidden or carried else self._read_goal()
        if self.rung == "carry_to" and self.config.verify_stop:
            msg = (
                f"Holding {self.designator} {words}: "
                + "{np.hypot(*err) * 100:.1f} cm from the goal centre in the last image."
            )
            # The claim of holding rests on a live finger-gap check in this cell, both ways a stop.
            empty = "Not completed: the fingers closed to {w * 1000:.1f} mm: nothing is held."
            body = (
                "w = getattr(robot.state(), ARM).gripper_width_m\n"
                f"if w > 0.005:\n    done(f{msg!r})\nelse:\n    done(f{empty!r})"
            )
            what = "check the finger gap, then stop and call done() with the measured error"
        elif self.rung == "carry_to":
            msg = f"Holding {self.designator} {words}; last measured error under tolerance."
            body, what = f"done({msg!r})", "stop there and call done()"
        elif self.config.verify_stop and self.config.wrist_moments:
            body = self.writer.lower_and_look(fmt(self._place_z()))
            what = "lower it to just above where it rests and look through the wrist camera before opening"
        elif self.config.verify_stop:
            body = self._place_block()
            what = (
                "set it down, open the fingers and rise, then check where it rests in the new image"
            )
        else:
            body, what = self._place_block(), "set it down, open the fingers, rise and call done()"
        # A receptacle (bin, box) is wide: its centre need not be hit as closely as a spot.
        tol = (
            max(self._tol(), 0.04)
            if self.env.task.name.startswith(("bottle", "grab"))
            else self._tol()
        )
        plan = self.say.subtract(
            goal_name(words),
            self._coords(goal.value if goal else self.goal_reading),
            self.arm,
            self._coords(g.value),
            sum(1 for s in self.sightings[: idx + 1] if s.reading is not None),
            tol,
            what,
            fresh=goal is not None,
        )
        if hidden:
            plan = self.say.goal_covered(self._coords(self.goal_reading)) + " " + plan
        elif carried:
            plan = self.say.carried("the goal", self._coords(self.goal_reading)) + " " + plan
        cell = self.writer.check(
            r,
            idx,
            None,
            None,
            tol,
            body,
            fmt(self.carry_z),
            self.params["gain"],
            False,
            absolute=(g, goal),
            view=self.config.check_view,
            target_var="goal_px",
            height_var="goal_h",
            kept="carried" if carried else "hidden",
        )
        if self.rung == "full" and self.config.verify_stop:
            self._expect("wrist_place" if self.config.wrist_moments else "place_check")
        else:
            self._expect("end")
        return plan, cell

    def _place_z(self) -> float:
        """Where a full task sets its object down: its resting height, or just over the box."""
        if self.env.task.name == "put_relative":
            z = _grid(self.grasp_z + 0.01)
        else:
            z = _grid(self.goal_h + 0.5 * self.height + 0.03)
        self.derived.append(z)
        return z

    def _place_block(self) -> str:
        """Full task: lower the object to its resting height (or over the box), release, rise, done."""
        z = self._place_z()
        msg = f"Placed {self.designator}; released and clear."
        if self.config.verify_stop:
            return self.writer.place_block(fmt(z), fmt(self.carry_z), None)
        return self.writer.place_block(fmt(z), fmt(self.carry_z), msg)

    # ------------------------------------------------------------------ teacher-v7 wrist views
    def _wrist_state(self, moment: str) -> str:
        """What the acting arm's wrist image (rendered after the last cell) shows of the target:
        ``between`` the fingers, ``seen`` elsewhere in it, or ``absent``."""
        v = wrist_view(self.oracle.backend, self.target.name, self.arm)
        centred = v["between_px"] >= _WRIST_BETWEEN_PX and (
            moment != "pre_close"
            or _within(v.get("centre_off_px"), _WRIST_CENTRED_PX)
            or _within(v.get("mid_to_object_px"), _WRIST_ON_OBJECT_PX)
        )
        state = "between" if centred else "seen" if v["px"] >= _WRIST_SEEN_PX else "absent"
        self.wrist_truth.append({"moment": moment, "state": state, **v})
        return state

    def _turn_wrist_grasp(self, obs: Observation, r: Readings) -> tuple[str, str]:
        """At grasp height with the wrist image shown: close if the object sits between the open
        fingers, otherwise rise and correct from the top view."""
        state = self._wrist_state("pre_close")
        if state == "between":
            self.events.append("wrist_lined_up")
            lift = self.params["lift_m"] if self.rung in ("carry_to", "full") else None
            self.phase = "grasp"
            self.wrist_shown = "post_lift" if lift else "post_close"
            return (
                self.say.wrist_between(self.designator, self.arm, lift),
                self.writer.close_here(lift),
            )
        self.events.append("wrist_not_lined_up")
        self.counts["wrist_misses"] = self.counts.get("wrist_misses", 0) + 1
        if self.counts["wrist_misses"] > 2:
            return self._honest_stop(
                f"Three times the wrist view did not show {self.designator} between the fingers."
            )
        if (
            self.config.wrist_correction == "probe"
            and state == "seen"
            and self.wrist_frames
            and self.wrist_frames[-1]["target_px"]
        ):
            # In view but off the fingers: correct from the wrist image itself.
            self.events.append("wrist_probe")
            self.wrist_f0 = self.wrist_frames[-1]
            self.phase = "wrist_fix"
            return (
                self.say.wrist_probe(self.designator, _WRIST_PROBE_M * 100),
                self.writer.wrist_probe(_WRIST_PROBE_M),
            )
        # The top-view check thought it lined up: its target reading is stale. Rise to the hover
        # height, where the arm no longer hides the target, and read the target afresh.
        self.phase, self.stage, self.reread_next = "check", "hover", True
        return (
            self.say.wrist_not_between(self.designator, seen=state == "seen"),
            self.writer.rise_and_look(self.writer.n["hover"]),
        )

    def _turn_wrist_fix(self, obs: Observation, r: Readings) -> tuple[str, str]:
        """After the wrist probe: read the object in the three wrist frames and the middle between
        the fingertips, fit the wrist map, shift, and look again (back to ``wrist_grasp``)."""
        frames = [self.wrist_f0, *self.wrist_frames[-2:]]
        if len(frames) < 3 or any(f["target_px"] is None or f["mid_px"] is None for f in frames):
            # The object left the wrist view during the probe: fall back to the top view.
            self.events.append("wrist_probe_lost")
            self.phase, self.stage, self.reread_next = "check", "hover", True
            return (
                self.say.wrist_not_between(self.designator, seen=False),
                self.writer.rise_and_look(self.writer.n["hover"]),
            )
        h, w = self.interface.image_size
        k = (1000.0 / w, 1000.0 / h)
        reads = []
        for i, f in enumerate(frames):
            uv = self.noise.read(f"wrist_object_{i}", "object", tuple(f["target_px"]))
            reads.append(
                Reading(
                    f"wrist_object_{i}",
                    "object",
                    self.interface.to_coords(uv),
                    (round(f["target_px"][0] * k[0]), round(f["target_px"][1] * k[1])),
                )
            )
        mid_uv = self.noise.read("wrist_mid", "gripper", tuple(frames[-1]["mid_px"]))
        mid = Reading(
            "wrist_mid",
            "gripper",
            self.interface.to_coords(mid_uv),
            (round(frames[-1]["mid_px"][0] * k[0]), round(frames[-1]["mid_px"][1] * k[1])),
        )
        self.events.append("wrist_shift")
        self.phase = "wrist_grasp"
        plan = self.say.wrist_shift(
            self.designator, [self._coords(x.value) for x in reads], self._coords(mid.value)
        )
        return plan, self.writer.wrist_shift(r, reads, mid, _WRIST_SHIFT_MAX_M)

    def _turn_wrist_place(self, obs: Observation, r: Readings) -> tuple[str, str]:
        """Lowered over the goal with the wrist image shown: release, rise, then read the rest."""
        state = self._wrist_state("pre_open")
        gap = float(obs.robot_state.arm(self.arm).gripper_width_m)
        self.phase = "place_check"
        self.wrist_shown = "post_open"
        return (
            self.say.wrist_release(self.designator, state != "absent", gap * 1000),
            self.writer.release_here(fmt(self.carry_z)),
        )

    # ------------------------------------------------------------------ teacher-v6 stops
    def _turn_verify(self, obs: Observation, r: Readings) -> tuple[str, str]:
        """After the final motion: re-read in this image; done() stating the error, or correct."""
        idx = len(self.sightings) - 1
        success = (
            f"the {self.arm} grasp point hovers over {self.designator}"
            if self.rung == "reach_above"
            else f"the {self.arm} grasp point is at {self.designator}"
        )
        msg = (
            f"{success[0].upper() + success[1:]}: measured error "
            + "{np.hypot(*err) * 100:.1f} cm in the last image."
        )
        body = f"done(f{msg!r})"
        close = (body, "stop: call done() with the measured error", "end")
        before = self.target_reading
        clear = fmt(self.height + 0.04) if self.rung == "reach" else None
        if self.interface.gripper_by == "marker":
            plan, cell = self._check_marker(
                idx, r, z_expr=self.final_z, body_close=close, clear_z=clear
            )
        else:
            plan, cell = self._check_subtract(
                idx, r, z_expr=self.final_z, body_close=close, clear_z=clear
            )
        # The check text already states the stop rule; the rule is still drawn so the episode's
        # later phrase choices stay what they were.
        self.say.verify_rule(self._tol(), success)
        after = self.target_reading
        if (
            self.config.verify_reread_target
            and before is not None
            and after is not None
            and math.dist(before, after) > 25
        ):
            # The fresh look disagrees with the earlier one: say so, and trust this image.
            caught = self.say.reread_differs(
                self.designator, self._coords(after), self._coords(before)
            )
            if caught.startswith(FRESH_OPENER) and plan.startswith(FRESH_OPENER):
                plan = SECOND_OPENER + plan.removeprefix(FRESH_OPENER)
            plan = caught + " " + plan
            self.events.append("verify_caught_reading")
        return plan, cell

    def _turn_verify0(self, obs: Observation, r: Readings) -> tuple[str, str]:
        """A start near the goal, no earlier look: judge from this image with the table scale."""
        idx = len(self.sightings) - 1
        first = idx == 0 and not getattr(self, "_defined", False)
        self._defined = True
        g = self._read_gripper(idx)
        t = self._read_target()
        height = self._read_height()
        tol = self.params["tol_m"]
        cell = self.writer.verify0(
            r,
            idx,
            g,
            t,
            height,
            tol,
            first=first,
            success=(
                f"The {self.arm} grasp point is at {self.designator}: "
                "{np.hypot(*err) * 100:.1f} cm off, {up * 100:.1f} cm above its top, in this image."
            ),
            scale=NOMINAL_SCALE,
        )
        plan = (
            self.say.verify0(
                self.designator,
                self._coords(t.value),
                self.arm,
                self._coords(g.value),
                self.height,
            )
            + " "
            + self.say.verify_rule(tol, f"the {self.arm} gripper is already there")
        )
        self._expect("end")
        return plan, cell

    def _gap_done(self, gap: float, success: str, head: str) -> tuple[str, str]:
        """touch / grasp_lift: the finger gap in the robot state is the evidence."""
        self.phase = "end"
        plan = self.say.gap_done(gap * 1000, success)
        cell = self.writer.gap_done(f"{head} {self.designator}", self.params["above_m"])
        return plan, cell

    def _turn_place_check(self, obs: Observation, r: Readings) -> tuple[str, str]:
        """Full task, after the release: where does the object rest relative to the goal?"""
        self.phase = "end"
        self.target = self.oracle.target()  # the object has moved since the reset
        obj = self._read_target()
        (gx, gy, _), words = region_goal(self.oracle)
        goal = None if self.config.target_mode == "carried" else self._read_goal()
        plan = self.say.place_check(
            self.designator,
            self._coords(obj.value),
            self._coords(goal.value if goal else self.goal_reading),
        )
        if goal is None:
            plan = self.say.carried("the goal", self._coords(self.goal_reading)) + " " + plan
        tol = {"grab_from_clutter": 0.05, "bottle_placement": 0.07, "bottle_throw": 0.07}.get(
            self.env.task.name, 0.035
        )
        cell = self.writer.place_check(
            r,
            obj,
            goal,
            Reading("height_obj", "height", (self.height,), (self.target.top_z_m,)),
            tol,
            ok=f"Placed {self.designator} {words}: "
            + "{np.hypot(*err) * 100:.1f} cm from the goal in the last image.",
            bad=f"Not completed: {self.designator} rests "
            + "{np.hypot(*err) * 100:.1f} cm from the goal in the last image.",
        )
        return plan, cell

    def _regrasp(self, gap_m: float) -> tuple[str, str]:
        self.counts["grasps"] += 1
        if self.counts["grasps"] > 2 and not self.config.verify_stop:
            return self._honest_stop("Two grasps closed on nothing.")
        self.events.append("regrasp")
        if self.config.wrist_moments:
            # Never retry at the stored position: open here and judge from a fresh wrist frame.
            self.counts["empty_closes"] = self.counts.get("empty_closes", 0) + 1
            if self.counts["empty_closes"] > 3:
                return self._honest_stop("Four closes came up empty.")
            self.phase = "wrist_grasp"
            return self.say.missed_wrist(gap_m * 1000), self.writer.open_and_look()
        self.phase = "check"
        return self.say.missed(gap_m * 1000), self.writer.regrasp(self.params["above_m"])

    def _turn_unreachable(self, obs: Observation) -> tuple[str, str]:
        self.counts["unreachable"] += 1
        self.events.append("unreachable")
        if self.counts["unreachable"] > 2 and self.config.verify_stop:
            try:
                d = float(np.hypot(*self._error_at(len(self.sightings) - 1))) * 100
            except (ValueError, IndexError, np.linalg.LinAlgError):
                d = None  # no map from eye readings (aided episodes read the marker)
            if d is None:
                where = f"{self.designator} reads {self._coords(self.target_reading)}"
                return self._honest_stop(
                    f"{where[0].upper() + where[1:]} and three steps toward it were out of reach."
                )
            self.derived.append(round(d / 100, 4))
            return self._honest_stop(
                f"The last reading puts the goal {d:.1f} cm from the {self.arm} grasp point, and three steps toward it were out of reach."
            )
        if self.counts["unreachable"] > 2:
            return self._honest_stop("The goal stayed out of reach after shorter steps.")
        n = self.writer.n
        p = f"{n['log']}[-1]"
        lines = [f"p = {p}"]
        lines += self.writer._guarded(
            self.writer.move(f"((p[0] + gx) / 2, (p[1] + gy) / 2, {n['hover']})")
        )
        lines += self.writer._log_view(None)
        lines.append(self.writer._print_log())
        reason = _REASON.search(obs.feedback or "") if self.interface.kinematics else None
        say = self.say.unreachable_kin(reason.group(1)) if reason else self.say.unreachable()
        return say, "\n".join(lines) + "\n"

    def _turn_stop(self, obs: Observation, r: Readings) -> tuple[str, str]:
        return self._honest_stop(
            "The error did not settle below the tolerance after several corrections."
        )

    def _honest_stop(self, reason: str) -> tuple[str, str]:
        self.events.append("honest_stop")
        self.phase = "end"
        msg = f"Not completed: {reason}"
        return self.say.stop(reason), self.writer.stop(msg)


def _within(value: float | None, limit: float) -> bool:
    """A measured distance under ``limit`` (None: not measured)."""
    return value is not None and value <= limit


def compose_reply(plan: str, cell: str) -> str:
    """The model-facing reply of one turn: the plan text, then the cell in one python block. The
    one place a reply is composed (a reasoning passage before the code would go here)."""
    return f"{plan}\n\n```python\n{cell.rstrip()}\n```"


def _orients(yaw: float) -> list[tuple[float, float, float, float]]:
    """The orientations a cell's ``go`` tries, in order (see ``CellWriter._go_def``)."""
    return [
        top_down(yaw),
        top_down(yaw + math.pi),
        quat_from_axes(approach=(0.5, 0, -0.87), closing=(0, 1, 0)),
        quat_from_axes(approach=(0.71, 0, -0.71), closing=(0, 1, 0)),
    ]


def _grid(v: float) -> float:
    """Round to the 5 mm grid every teacher constant uses."""
    return round(float(v) * 200.0) / 200.0
