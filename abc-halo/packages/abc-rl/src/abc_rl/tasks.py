"""Task registry: our task names -> ABC-Sim task, model-facing instruction, defaults.

The instruction text is what a human operator would be told: the goal and the
success criterion, never object coordinates or simulator internals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from abc_harness.contract import EpisodeLimits


@dataclass(frozen=True)
class TaskSpec:
    """One task: ABC task name, instruction, default limits and diagnostics kinds."""

    name: str  # our name, e.g. "handover"
    abc_task: str  # ABC SimTaskSpec name, e.g. "inhand_transfer_item_to_other_side"
    instruction: str  # model-visible
    default_limits: EpisodeLimits = field(default_factory=EpisodeLimits)
    #: default randomization request passed to the backend (e.g. {"bottle_count": 1}).
    randomization: dict[str, Any] = field(default_factory=dict)
    #: regex over MuJoCo free-joint names identifying task objects for diagnostics.
    object_joint_pattern: str = r"task_object_joint"
    #: which runner-side diagnostics apply: "handover" and/or "grasp".
    diagnostics: tuple[str, ...] = ("grasp",)
    #: the instruction names object colours, so perturbed surfaces avoid those hues
    colour_directive: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "abc_task": self.abc_task,
            "instruction": self.instruction,
            "default_limits": self.default_limits.to_dict(),
            "randomization": dict(self.randomization),
            "object_joint_pattern": self.object_joint_pattern,
            "diagnostics": list(self.diagnostics),
        }


HANDOVER_INSTRUCTION = (
    "Bimanual handover. One object lies on the table on one side (left or right half). "
    "Pick it up with the arm on the object's side, lift it, hand it over in the air to the other arm "
    "(the receiving gripper must take hold of it before the first gripper lets go), "
    "then set it down on the table on the other side of the table centre line. "
    "Success: the object ends resting on the table surface, at least 10 cm past the centre line on the side "
    "opposite to where it started, within the table edges. Pushing, sliding or throwing it across "
    "does not count as a handover. Call done() when you are finished."
)

BOTTLE_INSTRUCTION = (
    "Put all the plastic bottles on the table into the bin. "
    "Success: every bottle ends inside the bin. Use either or both arms. "
    "Call done() when you are finished."
)

TASKS: dict[str, TaskSpec] = {
    "handover": TaskSpec(
        name="handover",
        abc_task="inhand_transfer_item_to_other_side",
        instruction=HANDOVER_INSTRUCTION,
        default_limits=EpisodeLimits(max_turns=12, max_physics_steps=60_000),
        object_joint_pattern=r"task_object_joint",
        diagnostics=("handover", "grasp"),
        description="Transfer an object from one gripper to the other in the air and place it on the far side.",
    ),
    "bottle_placement": TaskSpec(
        name="bottle_placement",
        abc_task="put_plastic_bottles_in_bin",
        instruction=BOTTLE_INSTRUCTION,
        default_limits=EpisodeLimits(max_turns=16, max_physics_steps=90_000),
        object_joint_pattern=r"bottle_\d+_joint",
        diagnostics=("grasp",),
        description="Bring-up task: put plastic bottles in the bin.",
    ),
}


def get_task(name: str) -> TaskSpec:
    """Task spec by name; an unknown name lists the valid ones."""
    try:
        return TASKS[name]
    except KeyError:
        raise ValueError(f"Expected task in {sorted(TASKS)}, got {name!r}") from None


def resolve_randomization(task: TaskSpec, options: dict[str, Any] | None) -> dict[str, Any]:
    """Merge task default randomization with ``options["randomization"]`` and
    shorthand keys (``bottle_count``)."""
    out = dict(task.randomization)
    if options:
        out.update(options.get("randomization") or {})
        if "bottle_count" in options:
            out["bottle_count"] = int(options["bottle_count"])
    return out
