"""The approach turns: check, descend, the wrist view before closing, close and lift."""

from __future__ import annotations

import math

import numpy as np
from abc_harness.contract import Observation

from .cells import (
    WRIST_SHOW,
    Reading,
    Readings,
    fmt,
)
from .rules import (
    EMPTY_GAP_M,
    OCCLUDED_M,
    V6_GAP_M,
    WRIST_BETWEEN_PX,
    WRIST_CENTRED_PX,
    WRIST_ON_OBJECT_PX,
    WRIST_PROBE_M,
    WRIST_SEEN_PX,
    WRIST_SHIFT_MAX_M,
    within,
)
from .visibility import wrist_view


class ApproachTurns:
    """Turn methods of ``TeacherPolicy`` (``teacher/policy.py`` holds its state)."""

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
            self.config.keep_occluded_target and self.oracle.target_error_m(self.arm) < OCCLUDED_M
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
        if gap > V6_GAP_M and self.rung == "touch" and self.config.verify_stop:
            return self._gap_done(gap, f"the fingers are on {self.designator}", "Touching")
        if gap > EMPTY_GAP_M and self.rung == "touch":
            return self._honest_stop("The fingers closed on something but no touch was detected.")
        if gap > EMPTY_GAP_M and self.rung in ("carry_to", "full"):
            return self._turn_carry(obs, r)  # already lifted in the closing cell
        if gap > EMPTY_GAP_M:
            self.phase = "lifted"
            if self.config.wrist_moments:
                self.wrist_shown = "post_lift"
            return self.say.lift(gap * 1000, self.params["lift_m"]), self.writer.lift(
                self.params["lift_m"], wrist=self.config.wrist_moments
            )
        return self._regrasp(gap)

    def _turn_lifted(self, obs: Observation, r: Readings) -> tuple[str, str]:
        gap = float(obs.robot_state.arm(self.arm).gripper_width_m)
        if gap > EMPTY_GAP_M and self.rung in ("carry_to", "full"):
            return self._turn_carry(obs, r)
        if gap > V6_GAP_M and self.config.verify_stop:
            return self._gap_done(gap, f"{self.designator} is held and lifted", "Holding")
        if gap > EMPTY_GAP_M:
            return self._honest_stop("It is held but the lift did not complete the rung.")
        return self._regrasp(gap)

    # ------------------------------------------------------------------ teacher-v7 wrist views
    def _wrist_state(self, moment: str) -> str:
        """What the acting arm's wrist image (rendered after the last cell) shows of the target:
        ``between`` the fingers, ``seen`` elsewhere in it, or ``absent``."""
        v = wrist_view(self.oracle.backend, self.target.name, self.arm)
        centred = v["between_px"] >= WRIST_BETWEEN_PX and (
            moment != "pre_close"
            or within(v.get("centre_off_px"), WRIST_CENTRED_PX)
            or within(v.get("mid_to_object_px"), WRIST_ON_OBJECT_PX)
        )
        state = "between" if centred else "seen" if v["px"] >= WRIST_SEEN_PX else "absent"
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
                self.say.wrist_probe(self.designator, WRIST_PROBE_M * 100),
                self.writer.wrist_probe(WRIST_PROBE_M),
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
        return plan, self.writer.wrist_shift(r, reads, mid, WRIST_SHIFT_MAX_M)
