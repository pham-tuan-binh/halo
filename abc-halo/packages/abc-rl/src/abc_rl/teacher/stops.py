"""The stopping turns: verify and stop, a re-grasp, an unreachable point, an honest stop."""

from __future__ import annotations

import math

import numpy as np
from abc_harness.contract import Observation

from .cells import (
    Readings,
    fmt,
)
from .plans import FRESH_OPENER, SECOND_OPENER
from .rules import (
    NOMINAL_SCALE,
    REASON,
)


class StopTurns:
    """Turn methods of ``TeacherPolicy`` (``teacher/policy.py`` holds its state)."""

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
        reason = REASON.search(obs.feedback or "") if self.interface.kinematics else None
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
