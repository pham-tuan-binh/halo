"""Scripted bring-up controller for bottle placement: pick bottles, drop them in the bin."""

from __future__ import annotations

from abc_harness.contract import Observation

from .base import Script, ScriptedPolicy, load_cell, parse_feedback

#: One bottle per cell; ABC spawns at most 6 bottles.
_MAX_BOTTLE_CELLS = 7


class BottlePlacePolicy(ScriptedPolicy):
    """Find the bin and bottles in the top depth image and drop bottles into the bin.

    Cells: three helper definitions, a look that marks every detection with
    its workspace position (and commands one deliberately unreachable target),
    then one cell per bottle and a final count.
    """

    name = "scripted:bottle_place"

    def script(self, observation: Observation) -> Script:
        self.stage = "define_perception"
        yield load_cell("perception")
        self.stage = "define_motion"
        yield load_cell("motion")
        self.stage = "define_bottles"
        yield load_cell("bottles")
        self.stage = "look"
        obs = yield load_cell("bottle_look")
        if parse_feedback(obs.feedback).get("found") != "True":
            self.stage = "give_up"
            yield 'done("no bin found in the top view")\n'
            return
        dropped = 0
        for _ in range(_MAX_BOTTLE_CELLS):
            if obs.turns_remaining <= 2:
                break
            self.stage = "place_bottle"
            obs = yield load_cell("bottle_place")
            kv = parse_feedback(obs.feedback)
            if kv.get("next") == "none":
                break
            dropped += kv.get("outcome") == "dropped_over_bin"
        self.stage = "check"
        obs = yield load_cell("bottle_check")
        left = parse_feedback(obs.feedback).get("bottles_on_table", "unknown")
        self.stage = "done"
        yield f'done("dropped {dropped} bottle(s) over the bin; {left} still seen on the table")\n'
