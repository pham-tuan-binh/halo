"""The probe turns: from the first image to the move above the target."""

from __future__ import annotations

import numpy as np
from abc_harness.contract import Observation

from .cells import (
    Reading,
    Readings,
)
from .rules import (
    LOCAL_PROBE_RISE_M,
    grid,
)


class ProbeTurns:
    """Turn methods of ``TeacherPolicy`` (``teacher/policy.py`` holds its state)."""

    # ------------------------------------------------------------------ turns
    def _local_probe_plan(self) -> None:
        """From a restored state: rise 3 cm from the start pose, then two small known steps toward the
        target, so one cell gives a local map (privileged reachability check)."""
        start = np.asarray(self.oracle.tool(self.arm))
        c = np.asarray(self.target.center)
        # 3 cm above where the grasp point starts (the robot state the model sees), never a height
        # taken from the object: nothing about the object has been measured yet.
        z = min(float(start[2]) + LOCAL_PROBE_RISE_M, 0.30)
        self.derived.append(z)
        sx = 1.0 if c[0] > start[0] else -1.0
        sy = 1.0 if c[1] > start[1] else -1.0
        for scale in (1.0, 0.7, 0.5, -1.0):
            size = self.rng.uniform(0.03, 0.05) * abs(scale)
            flip = -1.0 if scale < 0 else 1.0  # last resort: step away from the target instead
            steps = [(grid(flip * sx * size), 0.0, 0.0), (0.0, grid(flip * sy * size), 0.0)]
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
            off = (grid(rng.uniform(0.0, 0.05)), grid(inward * rng.uniform(0.0, 0.06)), h)
            p = np.array([start[0] + off[0], start[1] + off[1], h])
            points, steps = [tuple(p)], []
            for axis in self.params["axes"]:
                if axis == "x":
                    size = rng.uniform(0.08, 0.14) * shrink * (1 if p[0] < 0.28 else -1)
                    step = (grid(size), 0.0, 0.0)
                elif axis == "y":
                    sign = 1.0 if ty > p[1] else -1.0
                    step = (0.0, grid(sign * rng.uniform(0.08, 0.14) * shrink), 0.0)
                else:
                    size = rng.uniform(0.04, 0.06) * shrink
                    sign = 1.0 if p[2] + size <= 0.165 else -1.0
                    step = (0.0, 0.0, grid(sign * size))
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
            rise = LOCAL_PROBE_RISE_M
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
