"""Plan text: the few sentences before each cell, varied in wording and in order.

Every sentence states only what a student could know: its readings, the logged
tool positions, the printed results of earlier cells, the robot state and its
own choices. Variation is in structure (which sentences, in what order) as well
as in wording.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

_AXIS_WORDS = {
    "x": ("forward", "away from the robot", "along +x"),
    "-x": ("back toward the robot", "toward the bases", "along -x"),
    "y": ("to the robot's left", "along +y", "left"),
    "-y": ("to the robot's right", "along -y", "right"),
    "z": ("up", "higher", "along +z"),
    "-z": ("down", "lower", "along -z"),
}


def _flat(text: str) -> str:
    """A region phrase without its own parenthesis, so it can sit inside a sentence."""
    return text.replace(" (", ", ").replace(")", "")


#: Region phrases that start with their own preposition; any other carry region reads "over the ...".
GOAL_PREPOSITIONS = ("in ", "to the ", "behind ", "in front of ", "on ")


def goal_name(region: str) -> str:
    """The carry goal as the subject of a sentence: "the goal over the opening of the bin", "the goal
    to the left of the mug" (a region's parenthesised detail was stated when the carry began)."""
    words = region.split(" (")[0]
    return "the goal" if words == "over the goal" else f"the goal {words}"


#: The stale-reading catch that opens with "Fresh look:"; the check text after it then opens otherwise.
FRESH_OPENER = "Fresh look: "
SECOND_OPENER = "Reading this view: "


def wrist_after_empty(designator: str) -> str:
    """The after-close wrist call when the image lines the object up with the fingertips but the
    finger gap reads empty."""
    return (
        f"In the wrist image {designator} lines up with the fingertips, but they closed on nothing."
    )


class Phrases:
    """Seeded phrase choices for one episode."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def pick(self, options: Sequence[str]) -> str:
        return str(options[int(self.rng.integers(len(options)))])

    def join(self, *groups: Sequence[str], shuffle_from: int = 1) -> str:
        """Sentences in order, the ones from ``shuffle_from`` on in a random order."""
        head = [g for g in groups[:shuffle_from] if g]
        tail = [g for g in groups[shuffle_from:] if g]
        order = self.rng.permutation(len(tail)) if len(tail) > 1 else range(len(tail))
        return " ".join([*head, *[tail[i] for i in order]])

    def step_words(self, axis: str, size_m: float) -> str:
        sign = "-" if size_m < 0 else ""
        word = self.pick(_AXIS_WORDS[sign + axis])
        return f"{abs(size_m) * 100:.0f} cm {word}"

    # ------------------------------------------------------------------ turns
    def first(self, designator: str, at: str, arm: str, side: str, h_m: float, step: str) -> str:
        see = self.pick(
            [
                f"In the top view {designator} is at about {at}.",
                f"I can see {designator} near {at} in the first image.",
                f"{designator[0].upper() + designator[1:]} sits at roughly {at} in the top view.",
            ]
        )
        arm_s = self.pick(
            [
                f"It is on the {side} side, so I use the {arm} arm.",
                f"The {arm} arm is the closer one.",
                f"I will work with the {arm} gripper; the target is on its side.",
            ]
        )
        method = self.pick(
            [
                "The camera is uncalibrated, so first I measure how the image moves when the gripper moves by known amounts.",
                "No calibration is given: I will learn the image-to-workspace relation from the gripper's own motion.",
                "Before moving to it I need the mapping from image positions to workspace positions, so I probe with the gripper.",
            ]
        )
        cell = self.pick(
            [
                f"This cell lowers the gripper to {h_m * 100:.0f} cm (image A), then moves it {step}; the top view after the cell shows the second pose.",
                f"Lower to {h_m * 100:.0f} cm and show the view (A), then step {step} and let the automatic top view show it.",
                f"First the gripper goes down to {h_m * 100:.0f} cm with a picture (A), then {step}; every pose is logged from robot.state().",
            ]
        )
        order = self.pick(["sam", "msa", "sma"])
        parts = {"s": see, "a": arm_s, "m": method}
        return " ".join([parts[k] for k in order] + [cell])

    def first_one_cell(
        self,
        designator: str,
        at: str,
        arm: str,
        side: str,
        home: str | None,
        h_m: float,
        steps: list[str],
    ) -> str:
        if home is None:
            see = (
                self.pick(
                    [
                        f"In the top view {designator} is at about {at}.",
                        f"I read {designator} at {at} in the first image.",
                    ]
                )
                + " The gripper I locate in code with marker_position at every pose."
            )
        else:
            see = self.pick(
                [
                    f"In the top view {designator} is at about {at}, and the {arm} gripper at {home}.",
                    f"I read {designator} at {at}; the {arm} gripper sits at {home} in the same image.",
                ]
            )
        arm_s = f"The target is on the {side} side, so the {arm} arm does the work."
        method = self.pick(
            [
                "The camera is uncalibrated: I measure the image-to-workspace map from the gripper's own moves.",
                "No calibration is given, so one probe cell first: known moves, one image after each.",
            ]
        )
        cell = (
            f"Down to {h_m * 100:.0f} cm (image A), {steps[0]} (image B), then {steps[1]}; with the start pose "
            "that is four sightings at two heights, enough for a map in x, y and z."
        )
        return " ".join([see, arm_s, method, cell])

    def second(self, arm: str, a: str, b: str, step_b: str, step_c: str) -> str:
        read = self.pick(
            [
                f"In image A the {arm} gripper is at {a}; in the latest top view it is at {b}.",
                f"The gripper reads {a} in image A and {b} in the newest view.",
                f"Sightings so far: {a} (image A) and {b} (latest view).",
            ]
        )
        cell = self.pick(
            [
                f"Two more steps, {step_b} (image B) and {step_c}, so all three directions are covered.",
                f"Next I move {step_b}, show image B, then {step_c}; with that the map has x, y and z.",
                f"To fit a full map I still need two directions: {step_b} and then {step_c}.",
            ]
        )
        return self.join(read, cell)

    def go(
        self,
        arm: str,
        seen: list[str],
        designator: str,
        height_m: float,
        above_m: float,
        target_at: str | None,
        estimator: str,
    ) -> str:
        labels = ["image A", "image B", "the latest view"][-len(seen) :] if seen else []
        read = (
            self.pick(
                [
                    "marker_position measured the painted fingertips in each image; the cell logged them with the poses.",
                    "The gripper coordinates come from marker_position on every logged image.",
                ]
            )
            if not seen
            else self.pick(
                [
                    "The gripper reads "
                    + ", ".join(f"{s} in {lab}" for s, lab in zip(seen, labels, strict=True))
                    + ".",
                    "Gripper sightings: "
                    + "; ".join(
                        f"{lab} {s.removeprefix('image coordinates ')}"
                        for s, lab in zip(seen, labels, strict=True)
                    )
                    + ".",
                ]
            )
        )
        reread = (
            f" {designator[0].upper() + designator[1:]} is at {target_at} in this view; I use the mean of this and my first reading."
            if target_at
            else ""
        )
        height = self.pick(
            [
                f"It looks about {height_m * 100:.1f} cm tall.",
                f"From its size and shading I judge its top at about {height_m * 100:.1f} cm.",
                f"I estimate its height at {height_m * 100:.1f} cm.",
            ]
        )
        fit = (
            "A least-squares fit of image position against the four logged positions gives"
            if estimator == "affine"
            else "The image differences between the four sightings give"
        )
        cell = self.pick(
            [
                f"{fit} how the image changes per metre in x, y and z, which also corrects for the parallax between the gripper's height and the object's. Then I go {above_m * 100:.1f} cm above its top.",
                f"{fit} the local map (height included). I convert the target reading to a workspace point at the object's height and move {above_m * 100:.1f} cm above it.",
            ]
        )
        return self.join(read + reread, height, cell)

    def check(
        self,
        at: str,
        tol_m: float,
        on_close: str,
        target_at: str | None,
        designator: str,
        misread_fix: str | None,
    ) -> str:
        read = self.pick(
            [
                f"In the latest view the gripper is at {at}.",
                f"The gripper now reads {at}.",
                f"Gripper in the newest image: {at}.",
            ]
        )
        fix = ""
        if misread_fix:
            fix = (
                f" The gripper is over {misread_fix}, not {designator}: I picked the wrong object."
                f" {designator[0].upper() + designator[1:]} is at {target_at}."
            )
        elif target_at:
            fix = f" {designator[0].upper() + designator[1:]} reads {target_at} in this view."
        rule = self.pick(
            [
                f"The cell turns the offset into centimetres with the map; under {tol_m * 100:.1f} cm I {on_close}, otherwise I step by the correction and look again.",
                f"If the remaining error is below {tol_m * 100:.1f} cm I {on_close}; if not, I correct and check once more.",
                f"Compute the error from the map: small enough (< {tol_m * 100:.1f} cm) means I {on_close}; larger means one more correction.",
            ]
        )
        return self.join(read + fix, rule)

    def check_offset(self, offset: str, designator: str, tol_m: float, on_close: str) -> str:
        read = self.pick(
            [
                f"In the latest view {designator} is {offset}.",
                f"Gripper and target are close in the image now: the target sits {offset}.",
                f"Reading the target against the gripper in this view: {offset}.",
            ]
        )
        rule = self.pick(
            [
                f"The map turns that offset into centimetres (the height column takes out the parallax); under {tol_m * 100:.1f} cm I {on_close}, otherwise I step by it.",
                f"Converted with the map, if the error is below {tol_m * 100:.1f} cm I {on_close}; if not, one more correction.",
            ]
        )
        return f"{read} {rule}"

    def check_marker(
        self,
        designator: str,
        target_at: str | None,
        tol_m: float,
        on_close: str,
        misread_fix: str | None,
        average: bool,
    ) -> str:
        if misread_fix:
            head = (
                f"The gripper went over {misread_fix}, not {designator}: I picked the wrong object. "
                f"{designator[0].upper() + designator[1:]} is at {target_at}."
            )
        elif target_at and average:
            head = f"{designator[0].upper() + designator[1:]} reads {target_at} now; I average it with my earlier reading."
        else:
            head = self.pick(
                [
                    "marker_position gives the gripper in the latest view; I keep my target reading.",
                    "The cell measures the gripper with marker_position and compares it with the target reading.",
                ]
            )
        rule = self.pick(
            [
                f"Converted with the map, under {tol_m * 100:.1f} cm I {on_close}; otherwise I step by the error.",
                f"If the error is below {tol_m * 100:.1f} cm I {on_close}; if not, one more correction. If the marker is not visible the gripper rises 3 cm and I look again.",
            ]
        )
        return f"{head} {rule}"

    def angle(self, designator: str, deg: int) -> str:
        return self.pick(
            [
                f"Its long axis lies at about {deg} degrees from the image's horizontal, so the fingers close across it.",
                f"{designator[0].upper() + designator[1:]} is elongated at about {deg} degrees in the image; I turn the gripper to close across that axis.",
            ]
        )

    def coarse(self, gain: float) -> str:
        return self.pick(
            [
                f"I go only {gain * 100:.0f} % of the way first and look again before closing in.",
                f"First a coarse move ({gain * 100:.0f} % of the way), then a fresh look.",
            ]
        )

    def situation(self, arm: str, where: str, designator: str) -> str:
        """The start, in image terms: where the grasp point appears relative to the target."""
        if not where:
            return f"In the first image the {arm} grasp point appears right over {designator}."
        return self.pick(
            [
                f"In the first image the {arm} grasp point appears {where} {designator}.",
                f"The first image shows the {arm} grasp point {where} {designator}.",
            ]
        )

    def situation_unseen(self, arm: str, designator: str) -> str:
        return f"The {arm} gripper starts somewhere near {designator}."

    def local_probe(
        self, target_at: str, gripper_at: str | None, rise_m: float, steps: list[str]
    ) -> str:
        g = f" and the gripper at {gripper_at}" if gripper_at else ""
        return self.pick(
            [
                f"I read the target at {target_at}{g}. I have no map of this view yet and do not know the object's height, so one short local probe: rise {rise_m * 100:.0f} cm from where the gripper starts (image A), then {steps[0]} (image B) and {steps[1]}; three nearby sightings give the local scale, then I correct.",
                f"Target at {target_at}{g}. Before correcting I measure the local image scale with small known moves, starting {rise_m * 100:.0f} cm above the start pose to stay clear of the object: (A), {steps[0]} (B), {steps[1]}.",
            ]
        )

    def subtract(
        self,
        designator: str,
        target_at: str,
        arm: str,
        gripper_at: str,
        pairs: int,
        tol_m: float,
        on_close: str,
        fresh: bool = True,
    ) -> str:
        read = (
            self.pick(
                [
                    f"In this image {designator} is at {target_at} and the {arm} grasp point at {gripper_at}.",
                    f"Reading this view: target {target_at}, {arm} gripper {gripper_at}.",
                    f"Fresh look: {designator} at {target_at}, the {arm} grasp point at {gripper_at}.",
                ]
            )
            if fresh
            else self.pick(
                [
                    f"In this image the {arm} grasp point is at {gripper_at}.",
                    f"Reading this view: {arm} gripper {gripper_at}; target {target_at} as before.",
                ]
            )
        )
        how = self.pick(
            [
                f"The cell subtracts the two, refits the map from all {pairs} logged pose-reading pairs, and converts the offset to centimetres;",
                f"Offset = target minus gripper, computed; the map is refitted by least squares over the {pairs} pairs logged so far;",
            ]
        )
        return f"{read} {how} under {tol_m * 100:.1f} cm I {on_close}, otherwise I step by it and look again."

    def carried(self, designator: str, earlier: str) -> str:
        return self.pick(
            [
                f"{designator[0].upper() + designator[1:]} has not moved, so its reading from the earlier clear view stands, {earlier}; only the gripper is re-read.",
                f"The target is static: I keep {earlier} for {designator} from the clear view and re-read the gripper.",
                f"Nothing has disturbed {designator}; I carry its earlier reading {earlier} forward and read only where the gripper is now.",
            ]
        )

    def reread_compare(self, designator: str, before: str, now: str, same: bool) -> str:
        """After a negative wrist call: the fresh reading against the one the approach used."""
        if same:
            return f"Read again from the top view, {designator} is at {now}, the same as before, so the reading was right and the miss came from where the move landed; I correct from this view."
        return f"Read again from the top view, {designator} is at {now}, not {before} as I had it, so that earlier reading was off; I correct from this one."

    def goal_covered(self, earlier: str) -> str:
        return f"The gripper is over the goal spot now, so I keep the goal's reading from the earlier, separated view: {earlier}."

    def occluded(self, designator: str, earlier: str) -> str:
        return self.pick(
            [
                f"The gripper now hides most of {designator}, so I keep the reading from the earlier, separated view: {earlier}.",
                f"{designator[0].upper() + designator[1:]} is under the gripper in this image; its earlier reading {earlier} stands.",
            ]
        )

    def carry(
        self,
        designator: str,
        region: str,
        goal_at: str,
        goal_h_m: float,
        gripper_at: str,
        pairs: int,
        z_m: float,
    ) -> str:
        h = (
            f"its surface at about {goal_h_m * 100:.0f} cm"
            if goal_h_m > 0
            else "on the table surface"
        )
        return self.pick(
            [
                f"{designator[0].upper() + designator[1:]} is held. The goal, {_flat(region)}, is at {goal_at} in this view, {h}; the gripper reads {gripper_at}. The cell refits the map from {pairs} pose-reading pairs and carries it there at {z_m * 100:.0f} cm.",
                f"Holding {designator}. Goal {region}: centre at {goal_at}, {h}. Gripper at {gripper_at}; refit from {pairs} pairs, then carry at {z_m * 100:.0f} cm.",
            ]
        )

    def unreachable(self) -> str:
        return self.pick(
            [
                "That goal was out of reach in one move. I take a shorter step, halfway toward it, and look again.",
                "The motion was rejected as unreachable, so nothing moved. A half step toward the goal first, then I re-check.",
            ]
        )

    def unreachable_kin(self, reason: str) -> str:
        """``unreachable`` for a profile with ``robot.ik``: the cell's own check said why."""
        return self.pick(
            [
                f"robot.ik found no way to put the grasp point there ({reason}), and the nearest reachable point is more than 1.5 cm off, so the goal estimate itself is probably wrong. Nothing moved; a half step toward it, then I read again.",
                f"Nothing moved: the planner reports {reason} for that goal and no reachable point close to it, which points at a bad estimate rather than a hard target. I take a half step toward it and re-read.",
            ]
        )

    def ik_nearest(self, reason: str, gap_cm: float) -> str:
        """The last ``go`` moved to the planner's nearest reachable point instead of its goal."""
        return self.pick(
            [
                f"The planned point was just outside what the arm can reach ({reason}), so the cell moved to the nearest reachable point, {gap_cm:.1f} cm from it, instead of wasting a turn.",
                f"robot.ik reported {reason} for the planned point; the nearest reachable point was only {gap_cm:.1f} cm away, so the arm went there and I continue from the actual pose.",
            ]
        )

    def low(self, at: str, kind: str) -> str:
        head = self.pick(
            [
                "The episode did not end, so the rung is not met yet.",
                "No completion was detected after that motion.",
            ]
        )
        return f"{head} In the latest view: {at}. I recompute the horizontal error at this height and adjust {kind}."

    def lift(self, gap_mm: float, dz_m: float) -> str:
        return self.pick(
            [
                f"The fingers stopped {gap_mm:.1f} mm apart, so something is between them. Lift {dz_m * 100:.0f} cm and check the gap again.",
                f"Finger gap {gap_mm:.1f} mm: the object is held. I lift by {dz_m * 100:.0f} cm.",
            ]
        )

    def wrist_between(self, designator: str, arm: str, lift_m: float | None) -> str:
        """Before closing: the wrist image shows the object between the open fingers."""
        then = (
            f"close the fingers and, if the gap shows something held, lift {lift_m * 100:.0f} cm"
            if lift_m
            else "close the fingers"
        )
        return self.pick(
            [
                f"In the {arm} wrist image {designator} sits centred between the two open fingertips, so the grasp is lined up: {then}, then look through the wrist camera again.",
                f"The wrist view shows {designator} centred between the fingertips. I {then} and check the wrist image after.",
            ]
        )

    def wrist_not_between(self, designator: str, seen: bool) -> str:
        """Before closing: the wrist image does not show the object between the fingers."""
        where = (
            f"shows {designator}, but not between the fingers"
            if seen
            else f"does not show {designator} at all"
        )
        return self.pick(
            [
                f"The wrist image {where}, so closing now could miss: either my target reading or where the last move landed is off. I rise to the hover height and read the target afresh in the top view.",
                f"Not lined up: the wrist camera {where}. Back up to the hover height and read the target again in the top image, to see whether the reading or the landing was off.",
            ]
        )

    def wrist_probe(self, designator: str, step_cm: float) -> str:
        """The wrist frame shows the object, but off the space between the fingers."""
        return self.pick(
            [
                f"The wrist image shows {designator}, but not centred between the fingertips: closing now could miss. The wrist camera moves with the gripper, so two known {step_cm:.0f} cm moves with a wrist frame after each give its image map; then I can shift by what the wrist image shows.",
                f"Off-centre: {designator} is in the wrist view but not centred between the fingertips. I make two {step_cm:.0f} cm moves (x, then y), looking through the wrist camera after each, to measure how the wrist image moves with the gripper.",
            ]
        )

    def wrist_shift(self, designator: str, frames: list[str], mid: str) -> str:
        """Fit the wrist map and shift by the object's offset from the finger midline."""
        return (
            f"In the three wrist frames {designator} reads {frames[0]}, {frames[1]} and {frames[2]}; "
            f"the middle between the fingertips is at {mid}. The cell fits the wrist map from the two "
            "known moves, solves the shift that brings the object to that middle, makes it at this "
            "height and looks through the wrist camera again before closing."
        )

    def wrist_after(self, designator: str, state: str, moment: str, empty: bool = False) -> str:
        """After closing, lifting or releasing: what the wrist image shows of the object. After an
        ``empty`` close the object can still line up with the fingertips in the image; it was not
        between the fingers, so the text says only what the view and the gap show."""
        if empty and state == "between" and moment != "post_open":
            return wrist_after_empty(designator)
        if moment == "post_open":  # the gripper rose after opening: the object is below it
            return {
                "between": f"In the wrist image {designator} lies below the open fingers.",
                "seen": f"The wrist image shows {designator} outside the space between the open fingers.",
                "absent": f"The wrist image no longer shows {designator}.",
            }[state]
        return {
            "between": f"In the wrist image {designator} is between the fingers.",
            "seen": f"The wrist image shows {designator}.",
            "absent": f"The wrist image shows nothing of {designator}.",
        }[state]

    def wrist_release(self, designator: str, seen: bool, gap_mm: float) -> str:
        """Before releasing over the goal: the wrist image and the finger gap."""
        if seen:
            return self.pick(
                [
                    f"The wrist image still shows {designator} and the fingers stay {gap_mm:.0f} mm apart, so it is held just above where it goes: open, rise, and check where it rests.",
                    f"Still held: {designator} is in the wrist view and the gap is {gap_mm:.0f} mm. I release it here, rise and read its resting place in the next image.",
                ]
            )
        return f"The wrist image no longer shows {designator} (finger gap {gap_mm:.0f} mm). I open and rise anyway, then read where it rests."

    def missed_wrist(self, gap_mm: float) -> str:
        """An empty close with wrist views: no retry at the old position, look again first."""
        return self.pick(
            [
                f"The fingers closed to {gap_mm:.1f} mm: nothing was between them, so my position for the object is off. I open here and look through the wrist camera before trying again.",
                f"Gap {gap_mm:.1f} mm means an empty grasp. Retrying at the same spot would miss again: open, and read the object afresh in the wrist view.",
            ]
        )

    def missed(self, gap_mm: float) -> str:
        return self.pick(
            [
                f"The fingers closed to {gap_mm:.1f} mm, so they hold nothing. Open, go back up and look again.",
                f"Gap {gap_mm:.1f} mm means a miss. I re-open, rise to the hover height and re-check the position.",
            ]
        )

    def settle(self, what: str) -> str:
        """After a final motion the stop is decided in the next image; a clause, not a sentence (it is
        followed by the plan's ", otherwise ...")."""
        return self.pick(
            [
                f"{what}, then check it in the new image before stopping",
                f"{what}, and decide whether to stop from the next image",
                f"{what}, and let the next look decide whether I stop",
            ]
        )

    def verify_rule(self, tol_m: float, success: str) -> str:
        return self.pick(
            [
                f"If the measured error is under {tol_m * 100:.1f} cm, {success} and call done(); otherwise I correct and look again.",
                f"Under {tol_m * 100:.1f} cm means {success}: done() with the measured error. Over it: one more correction.",
                f"The cell decides from these two readings: under {tol_m * 100:.1f} cm I call done() stating the error, else I step by it.",
            ]
        )

    def verify0(
        self, designator: str, target_at: str, arm: str, gripper_at: str, height_m: float
    ) -> str:
        """teacher-v6, a start with no earlier look: judge from this image alone."""
        head = self.pick(
            [
                f"First, is the {arm} gripper already there? In this image {designator} is at {target_at} and the {arm} grasp point at {gripper_at}.",
                f"Before moving, check the start: {designator} reads {target_at}, the {arm} grasp point {gripper_at}.",
                f"Read this view first: {designator} at {target_at}, {arm} grasp point at {gripper_at}.",
            ]
        )
        how = self.pick(
            [
                f"At this height (top at about {height_m * 100:.1f} cm) the offset converts to centimetres with the table scale: roughly 7 image units per cm.",
                f"Near the object's top ({height_m * 100:.1f} cm) the image offset is almost all horizontal error: about 7 units per cm.",
            ]
        )
        return f"{head} {how}"

    def reread_differs(self, designator: str, now: str, before: str) -> str:
        return self.pick(
            [
                f"{designator[0].upper() + designator[1:]} reads {now} in this image, not {before} as I read it earlier: the earlier look was off, so this reading counts.",
                f"Fresh look: {designator} is at {now}, not at {before}. I trust this image over my earlier reading.",
            ]
        )

    def gap_done(self, gap_mm: float, success: str) -> str:
        return self.pick(
            [
                f"The fingers stopped {gap_mm:.1f} mm apart: something is between them, so {success}. The cell re-checks the gap and calls done().",
                f"Finger gap {gap_mm:.1f} mm, not closed: {success}. Done, stating the gap.",
            ]
        )

    def place_check(self, designator: str, obj_at: str, goal_at: str) -> str:
        return self.pick(
            [
                f"Released. In this image {designator} reads {obj_at}; the goal is at {goal_at}. The cell converts the difference to centimetres and reports whether it rests there.",
                f"After the release: {designator} at {obj_at}, goal at {goal_at}. I compare them in centimetres and call done() with what I measure.",
            ]
        )

    def stop(self, reason: str) -> str:
        return self.pick(
            [f"{reason} I stop and report it honestly.", f"{reason} I end the episode and say so."]
        )
