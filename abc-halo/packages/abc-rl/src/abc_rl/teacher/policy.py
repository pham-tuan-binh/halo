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

This module holds the policy's state, its readings and the turn dispatch; the turns themselves are in
``probe.py``, ``approach.py``, ``carry.py`` and ``stops.py``, and what they share in ``rules.py``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from abc_harness.contract import ArmTarget, Observation, Waypoint
from abc_harness.geometry import Pose, top_down

from .approach import ApproachTurns
from .carry import CarryTurns
from .cells import (
    CLOSE_MARK,
    CORRECT_MARK,
    CellWriter,
    Reading,
    Readings,
    Style,
    fmt,
)
from .interface import Interface, get_interface
from .mapping import fit_affine, fit_jacobian, xy_under
from .noise import NoiseConfig, ReadingNoise
from .plans import Phrases
from .privileged import FULL_TASKS, Oracle, attach_full_task_plan
from .probe import ProbeTurns
from .rules import (
    EMPTY_GAP_M,
    MAX_CORRECTIONS,
    NEAREST,
    RUNGS,
    UNREACHABLE_MARK,
    compose_reply,
    grid,
)
from .stops import StopTurns
from .truth import image_truth, long_axis
from .visibility import wrist_view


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
    #: teacher-v5: at a check within OCCLUDED_M of the target, keep the target reading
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


class TeacherPolicy(ProbeTurns, ApproachTurns, CarryTurns, StopTurns):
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
            "work_h_m": grid(rng.uniform(0.10, 0.13)),
            "above_m": grid(rng.uniform(0.065, 0.085)),
            "tol_m": float(rng.choice([0.015, 0.02, 0.02, 0.025])),
            "gain": float(rng.choice([1.0, 1.0, 0.9, 0.8])),
            "axes": [str(a) for a in rng.permutation(["x", "y", "z"])],
            "lift_m": grid(rng.uniform(0.08, 0.12)),
            "servo_above_m": grid(rng.uniform(0.025, 0.04)),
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
                        empty=gap <= EMPTY_GAP_M,
                    )
                    + " "
                    + plan
                )
        near = NEAREST.search(observation.feedback or "") if self.interface.kinematics else None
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
            if self.counts["corrections"] > MAX_CORRECTIONS and not self.config.verify_stop:
                self.phase = "stop"
