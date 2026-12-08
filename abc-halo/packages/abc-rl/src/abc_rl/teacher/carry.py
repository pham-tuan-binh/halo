"""The carry turns: read the goal, carry over it, place and check where it rests."""

from __future__ import annotations

import numpy as np
from abc_harness.contract import Observation

from .cells import (
    Reading,
    Readings,
    fmt,
)
from .plans import goal_name
from .privileged import region_goal
from .rules import (
    EMPTY_GAP_M,
    OCCLUDED_M,
    grid,
)


class CarryTurns:
    """Turn methods of ``TeacherPolicy`` (``teacher/policy.py`` holds its state)."""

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
        self.carry_z = grid(max(z_now, self.goal_h + 0.5 * self.height + 0.06))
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
        if gap <= EMPTY_GAP_M:
            return self._honest_stop(
                f"The fingers closed to {gap * 1000:.1f} mm: the object slipped out on the way."
            )
        idx = len(self.sightings) - 1
        g = self._read_gripper(idx)
        (gx, gy, _), words = region_goal(self.oracle)
        tool = np.asarray(self.oracle.tool(self.arm))
        hidden = float(np.hypot(gx - tool[0], gy - tool[1])) < OCCLUDED_M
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
            z = grid(self.grasp_z + 0.01)
        else:
            z = grid(self.goal_h + 0.5 * self.height + 0.03)
        self.derived.append(z)
        return z

    def _place_block(self) -> str:
        """Full task: lower the object to its resting height (or over the box), release, rise, done."""
        z = self._place_z()
        msg = f"Placed {self.designator}; released and clear."
        if self.config.verify_stop:
            return self.writer.place_block(fmt(z), fmt(self.carry_z), None)
        return self.writer.place_block(fmt(z), fmt(self.carry_z), msg)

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
