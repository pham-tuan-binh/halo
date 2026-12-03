"""Scripted bimanual handover: giver picks, both hold in the air, receiver places."""

from __future__ import annotations

from abc_harness.contract import Observation

from .base import Script, ScriptedPolicy, load_cell, parse_feedback

#: Exchange cell per variant.  ``drop`` opens the giver before the receiver
#: closes, to record what a failed transfer looks like.
_EXCHANGE_CELLS = {"none": "handover_exchange", "drop": "handover_exchange_drop"}
#: A second attempt starts from wherever the first left the object.
_MAX_ATTEMPTS = 2
#: One look-pick-exchange-place attempt uses about 22k physics steps (44 s).
_ATTEMPT_PHYSICS_STEPS = 24_000


class HandoverPolicy(ScriptedPolicy):
    """Hand a lying object from the arm on its side to the other arm.

    Cells: three helper definitions (perception, motion, handover planning),
    then look, pick, exchange and place.  When the final look shows the object
    short of the receiver's side, or the pick comes back empty, the whole
    attempt is repeated once from a fresh look with the same roles.  Objects
    this controller does not handle (standing, too short for two hands) end
    the episode with ``done()`` and the reason.
    """

    def __init__(self, *, fault: str = "none") -> None:
        if fault not in _EXCHANGE_CELLS:
            raise ValueError(f"Unknown fault {fault!r}; valid: {sorted(_EXCHANGE_CELLS)}")
        self.fault = fault
        self.name = "scripted:handover" if fault == "none" else f"scripted:handover_{fault}"
        super().__init__()
        self.metadata = {"policy": self.name, "fault": fault}

    def script(self, observation: Observation) -> Script:
        self.stage = "define_perception"
        yield load_cell("perception")
        self.stage = "define_motion"
        yield load_cell("motion")
        self.stage = "define_handover"
        yield load_cell("handover")

        look = "handover_look"
        outcome = ""
        for attempt in range(_MAX_ATTEMPTS):
            self.stage = "look" if attempt == 0 else "relook"
            obs = yield load_cell(look)
            kv = parse_feedback(obs.feedback)
            if kv.get("ok") != "True":
                outcome = f"not attempting a handover: {kv.get('reason', 'look_failed')}"
                break
            self.stage = "pick"
            obs = yield load_cell("handover_pick")
            kv = parse_feedback(obs.feedback)
            if kv.get("holding") != "True":
                outcome = f"giver could not grasp the object ({kv.get('reason', 'empty_grasp')})"
                if kv.get("reason") == "no_reachable_grasp":
                    break
                look = "handover_relook"
                continue
            self.stage = "exchange"
            obs = yield load_cell(_EXCHANGE_CELLS[self.fault])
            kv = parse_feedback(obs.feedback)
            if "transfer_holding" not in kv:
                # The exchange cell stopped early (an unreachable receiver
                # pose): put the object down instead of carrying it off in
                # one hand.
                self.stage = "abort"
                yield load_cell("handover_abort")
                outcome = (
                    f"exchange did not complete (cell status {obs.cell_status}); object set down"
                )
                break
            transferred = kv["transfer_holding"] == "True"
            self.stage = "place"
            obs = yield load_cell("handover_place")
            kv = parse_feedback(obs.feedback)
            outcome = (
                f"handover attempt={attempt + 1} transfer_holding={transferred} "
                f"other_side={kv.get('other_side', 'unknown')} final_center={kv.get('center', 'none')}"
            )
            # The injected fault is a single, deliberate failure: no retry.
            if kv.get("other_side") == "True" or self.fault != "none":
                break
            if obs.turns_remaining < 5 or obs.physics_steps_remaining < _ATTEMPT_PHYSICS_STEPS:
                break
            look = "handover_relook"
        self.stage = "done"
        yield f'done("{outcome}")\n'
