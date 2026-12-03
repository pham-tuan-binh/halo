"""Task catalogue: our task names -> ABC-Sim task, operator instruction, tier, defaults.

The instruction text is what a human operator would be told: the goal and the
success criterion, never object coordinates or simulator internals. Tasks whose
upstream prompt is sampled per episode (which object, which direction, how many)
carry ``{abc_prompt}`` in the instruction; ``TaskSpec.render_instruction`` fills
it from the reset scene.

Tiers (from ``docs/abc_task_survey.md``, measured at ABC ``d0832d1``):

- ``core``: reliable native evaluators, motions the waypoint SDK can do.
- ``stretch``: achievable but long, slow or strict; added once core trains.
- ``heldout``: never trained on; generalisation checks (a new family, new words).
- Excluded upstream specs are listed in ``EXCLUDED`` with the reason and are
  not runnable through ``get_task``.

``peak_memory_gb`` is the peak resident memory of one process running 10 seeds
of the scene (survey section 2); size simulator concurrency with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from abc_harness.contract import EpisodeLimits

Tier = Literal["core", "stretch", "heldout"]
TIERS: tuple[Tier, ...] = ("core", "stretch", "heldout")

_DONE = "Call done() when you are finished."
_FRAME = (
    "Directions are as seen from the robot: behind = farther from the robot, in front = "
    "closer to it, left and right = the robot's left and right."
)


@dataclass(frozen=True)
class TaskSpec:
    """One runnable task: ABC task, instruction, tier, defaults and screening rules."""

    name: str  # our name, e.g. "handover"
    abc_task: str  # ABC SimTaskSpec name, e.g. "inhand_transfer_item_to_other_side"
    instruction: str  # model-visible; may hold {abc_prompt}
    tier: Tier = "core"
    family: str = ""  # tasks of one family share skills; a held-out family is never trained
    default_limits: EpisodeLimits = field(default_factory=EpisodeLimits)
    #: default randomization request passed to the backend (e.g. {"bottle_count": 1}).
    randomization: dict[str, Any] = field(default_factory=dict)
    #: regex over MuJoCo free-joint names identifying task objects for diagnostics.
    object_joint_pattern: str = r"task_object_joint"
    #: which runner-side diagnostics apply: "handover" and/or "grasp".
    diagnostics: tuple[str, ...] = ("grasp",)
    #: the instruction names object colours, so perturbed surfaces avoid those hues
    colour_directive: bool = False
    #: peak RSS of one simulator process for this scene, GB (survey, 10 seeds)
    peak_memory_gb: float = 1.0
    #: whether ``object_lost_at_reset`` marks a broken scene; False where upstream parks
    #: unused bodies off the table on every seed (sweep trash slots, the chess tin box)
    screen_lost_objects: bool = True
    #: seeds known to be broken at reset, left out of every dataset
    excluded_seeds: tuple[int, ...] = ()
    description: str = ""
    #: rung tasks only (``abc_rl.rungs``): the rung and the catalogue task whose scene it uses
    rung: str | None = None
    base_task: str | None = None

    def render_instruction(self, abc_prompt: str | None) -> str:
        """The instruction with the episode's upstream prompt filled in.

        A rung task's instruction is written at reset by its installed scorer
        (``abc_rl.rung_scene.install_rung``); without one the backend would report the
        native task's prompt and score, so that raises.
        """
        if self.rung is not None and getattr(abc_prompt, "rung", None) != self.rung:
            raise ValueError(
                f"Rung task {self.name!r} has no rung scorer installed on its backend; build it "
                "with abc_rl.rung_scene.rung_backend_factory"
            )
        if "{abc_prompt}" not in self.instruction:
            return self.instruction
        if not abc_prompt:
            raise ValueError(f"Task {self.name!r} needs the scene's prompt, got {abc_prompt!r}")
        return self.instruction.format(abc_prompt=abc_prompt.strip().rstrip(".") + ".")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "abc_task": self.abc_task,
            "instruction": self.instruction,
            "tier": self.tier,
            "family": self.family,
            "default_limits": self.default_limits.to_dict(),
            "randomization": dict(self.randomization),
            "object_joint_pattern": self.object_joint_pattern,
            "diagnostics": list(self.diagnostics),
            "colour_directive": self.colour_directive,
            "peak_memory_gb": self.peak_memory_gb,
            "screen_lost_objects": self.screen_lost_objects,
            "excluded_seeds": list(self.excluded_seeds),
            "rung": self.rung,
            "base_task": self.base_task,
        }


@dataclass(frozen=True)
class ExcludedTask:
    """An upstream spec kept out of the catalogue, and why."""

    abc_task: str
    reason: str


HANDOVER_INSTRUCTION = (
    "Bimanual handover. One object lies on the table on one side (left or right half). "
    "Pick it up with the arm on the object's side, lift it, hand it over in the air to the other arm "
    "(the receiving gripper must take hold of it before the first gripper lets go), "
    "then set it down on the table on the other side of the table centre line. "
    "Success: the object ends resting on the table surface, at least 10 cm past the centre line on the side "
    "opposite to where it started, within the table edges. Pushing, sliding or throwing it across "
    "does not count as a handover. " + _DONE
)

BOTTLE_INSTRUCTION = (
    "Put all the plastic bottles on the table into the bin. "
    "Success: every bottle ends inside the bin. Use either or both arms. " + _DONE
)


def _spell(word: str, tier: Tier) -> TaskSpec:
    letters = ", ".join(word.upper())
    return TaskSpec(
        name=f"spell_{word}",
        abc_task=f"spell_{word}",
        instruction=(
            f"Spell the word {word.upper()} with the letter blocks on the table. Use the blocks "
            f"{letters}: place them in one row, side by side in that order reading left to right "
            "as seen from the robot, with small gaps (a few centimetres) between neighbours, each "
            "block resting on the table with its letter facing up. The other blocks do not matter. "
            "Success: every letter of the word is in place in the row. " + _DONE
        ),
        tier=tier,
        family="spell",
        default_limits=EpisodeLimits(max_turns=14, max_physics_steps=30_000),
        object_joint_pattern=r"block_[A-Z]_jnt",
        peak_memory_gb=1.1,
        description=f"Arrange letter blocks to spell {word!r}; scored from the reset baseline.",
    )


_TASK_LIST: tuple[TaskSpec, ...] = (
    # core ----------------------------------------------------------------------------------
    TaskSpec(
        name="handover",
        abc_task="inhand_transfer_item_to_other_side",
        instruction=HANDOVER_INSTRUCTION,
        family="handover",
        default_limits=EpisodeLimits(max_turns=12, max_physics_steps=60_000),
        object_joint_pattern=r"task_object_joint",
        diagnostics=("handover", "grasp"),
        peak_memory_gb=1.3,
        # Upstream spawns the cheese grater inside the table on these seeds and it is
        # launched metres up before the policy acts.
        excluded_seeds=(1, 6, 9),
        description="Transfer an object from one gripper to the other in the air and place it on the far side.",
    ),
    TaskSpec(
        name="bottle_placement",
        abc_task="put_plastic_bottles_in_bin",
        instruction=BOTTLE_INSTRUCTION,
        family="bottles",
        default_limits=EpisodeLimits(max_turns=16, max_physics_steps=90_000),
        object_joint_pattern=r"bottle_\d+_joint",
        colour_directive=True,
        peak_memory_gb=5.6,
        description="Put 2-6 lying plastic bottles into a bin of random scale and colour.",
    ),
    TaskSpec(
        name="bottle_throw",
        abc_task="throw_plastic_bottles_in_bin",
        instruction=(
            "Get all four plastic bottles on the table into the bin. You may place or toss them. "
            "Success: every bottle ends inside the bin. " + _DONE
        ),
        family="bottles",
        default_limits=EpisodeLimits(max_turns=16, max_physics_steps=90_000),
        object_joint_pattern=r"bottle_\d+_joint",
        colour_directive=True,
        peak_memory_gb=0.8,
        description="Four fixed bottle models scattered on the table, one bin.",
    ),
    TaskSpec(
        name="grab_from_clutter",
        abc_task="grab_specific_object_from_clutter",
        instruction=(
            "The table holds a cluttered group of objects and an open box. Task: {abc_prompt} "
            "Find the named object among the others, pick it up and put it inside the box; the "
            "other objects may stay where they are. Success: the named object rests inside the "
            "box. " + _DONE
        ),
        family="clutter",
        default_limits=EpisodeLimits(max_turns=10, max_physics_steps=25_000),
        object_joint_pattern=r"target_object_joint|clutter_obj_\d+_joint",
        peak_memory_gb=1.8,
        description="Language-grounded pick and place among 8-16 objects.",
    ),
    TaskSpec(
        name="put_relative",
        abc_task="put_relative",
        instruction=(
            "Several objects stand on the table. Task: {abc_prompt} " + _FRAME + " Move only the "
            "object named first, and set it down upright next to the second one, on the named "
            "side, close to it (roughly one object width away) and not off to the side. Success: "
            "the moved object rests in that spot. " + _DONE
        ),
        family="relative",
        default_limits=EpisodeLimits(max_turns=10, max_physics_steps=25_000),
        object_joint_pattern=r"relative_obj_\d+_joint",
        peak_memory_gb=1.9,
        description="Spatial-language pick and place; the reset state can already score up to 0.72.",
    ),
    _spell("cat", "core"),
    _spell("dog", "core"),
    _spell("fish", "core"),
    _spell("abc", "core"),
    _spell("yam", "core"),
    # stretch -------------------------------------------------------------------------------
    TaskSpec(
        name="count_into_box",
        abc_task="count_into_opaque_box",
        instruction=(
            "Small objects of different colours, shapes and sizes lie on the table next to a box "
            "with a lid flap. Task: {abc_prompt} Put exactly the objects the task asks for into "
            "the box through its opening and no others. Success: the box holds exactly the "
            "requested objects. " + _DONE
        ),
        tier="stretch",
        family="counting",
        default_limits=EpisodeLimits(max_turns=16, max_physics_steps=60_000),
        object_joint_pattern=r"count_obj_\d+_joint",
        colour_directive=True,
        peak_memory_gb=1.0,
        description="Counting and attribute grounding; wrong objects in the box cost reward.",
    ),
    TaskSpec(
        name="sweep_scraps",
        abc_task="sweep_away_paper_scraps_from_table",
        instruction=(
            "A few crumpled paper scraps lie on the table next to a garbage can, a brush and a "
            "dustpan. Clear the scraps from the table into the garbage can, by sweeping or by "
            "picking them up and dropping them in. Success: every scrap ends inside the can. "
            + _DONE
        ),
        tier="stretch",
        family="sweep",
        default_limits=EpisodeLimits(max_turns=14, max_physics_steps=60_000),
        object_joint_pattern=r"trash_\d+_jnt",
        peak_memory_gb=1.9,
        screen_lost_objects=False,
        description="Pick-into-can is the feasible strategy; a scrap touching the can may score at reset.",
    ),
    TaskSpec(
        name="chess_setup",
        abc_task="set_up_chess_pieces_on_board",
        instruction=(
            "A chess board stands on the table and some pieces are off the board. Put each of "
            "those pieces upright on its starting square of a standard chess setup, with white "
            "on the side of the board that the white pieces already on it occupy. Success: every "
            "displaced piece stands upright on a correct starting square. " + _DONE
        ),
        tier="stretch",
        family="chess",
        default_limits=EpisodeLimits(max_turns=20, max_physics_steps=90_000),
        randomization={"scenario": "table_setup"},
        object_joint_pattern=r"(black|white)_[a-z]+_\d+_jnt",
        peak_memory_gb=2.3,
        screen_lost_objects=False,
        description="Pinned to table_setup; 2.8 cm tolerance, RTF 1.8; instruction wording not checked against the evaluator.",
    ),
    TaskSpec(
        name="sort_nuts_bolts",
        abc_task="sort_nuts_and_bolts",
        instruction=(
            "Nuts and bolts are mixed on the table next to two bins. Sort them: all nuts into one "
            "bin and all bolts into the other. Success: every part is in a bin with only parts of "
            "its own kind. " + _DONE
        ),
        tier="stretch",
        family="nuts_bolts",
        default_limits=EpisodeLimits(max_turns=24, max_physics_steps=90_000),
        object_joint_pattern=r"(nut|bolt)_\d+_joint",
        peak_memory_gb=1.6,
        description="16-40 small parts; either bin assignment counts; RTF 2.1.",
    ),
    TaskSpec(
        name="conveyor_pick",
        abc_task="conveyor_pick",
        instruction=(
            "Objects ride along a moving conveyor belt; they keep moving while your motions run "
            "and fall off its end. Pick each object off the belt and put it in the bin. Success: "
            "all three objects end inside the bin. " + _DONE
        ),
        tier="stretch",
        family="conveyor",
        default_limits=EpisodeLimits(max_turns=12, max_physics_steps=30_000),
        object_joint_pattern=r"conveyor_object_\d+_joint",
        peak_memory_gb=2.1,
        description="Interception of moving objects; physics time only runs inside cells.",
    ),
    # held out ------------------------------------------------------------------------------
    TaskSpec(
        name="sort_lego",
        abc_task="sort_lego_blocks",
        instruction=(
            "Red, yellow and blue lego blocks lie on the table next to three bins, one per "
            "colour. Sort the blocks: each block into the bin of its colour. Success: every "
            "block is in its own colour's bin and none is in another bin. " + _DONE
        ),
        tier="heldout",
        family="lego_sorting",
        default_limits=EpisodeLimits(max_turns=24, max_physics_steps=90_000),
        object_joint_pattern=r"(red|yellow|blue)_lego_\d+_joint",
        colour_directive=True,
        peak_memory_gb=1.1,
        description="Held-out family that composes trained skills (pick/place, colour grounding).",
    ),
    TaskSpec(
        name="dish_rack",
        abc_task="load_plates_into_dish_rack",
        instruction=(
            "Plates lie on the table next to a dish rack. Load every plate into the rack, "
            "standing upright in a slot, and let go of it. Success: each plate stands in the rack "
            "without a gripper touching it. " + _DONE
        ),
        tier="heldout",
        family="dish_rack",
        default_limits=EpisodeLimits(max_turns=16, max_physics_steps=60_000),
        object_joint_pattern=r"plate_joint(_\d+)?",
        peak_memory_gb=2.6,
        description="Reserved by PLAN.md; needs a 90-degree plate re-orientation, expect about 0%.",
    ),
    _spell("bair", "heldout"),
    _spell("xdof", "heldout"),
    _spell("agi", "heldout"),
)

TASKS: dict[str, TaskSpec] = {t.name: t for t in _TASK_LIST}
_ALIASES: dict[str, str] = {t.abc_task: t.name for t in _TASK_LIST}

EXCLUDED: tuple[ExcludedTask, ...] = (
    ExcludedTask("ball_tray_balancing", "a no-op succeeds: the ball spawns centred at rest"),
    ExcludedTask("put_markers_in_top_drawer", "no native evaluator"),
    ExcludedTask("put_markers_in_middle_drawer", "no native evaluator"),
    ExcludedTask("put_markers_in_bottom_drawer", "no native evaluator"),
    ExcludedTask("build_wood_block_tower", "no native evaluator and no randomizer"),
    ExcludedTask("multi_drawer_search", "horizontal drawer pulls at the back wall, plus memory"),
    ExcludedTask("pouring", "needs a tilt of more than 90 degrees; real-time factor 1.5"),
    ExcludedTask("hang_mug_on_mug_rack", "6-DoF handle-on-peg threading above top-down reach"),
    ExcludedTask("turn_mug_right_side_up", "180-degree re-orientation needs a regrasp"),
    *(
        ExcludedTask(
            f"count_{n}_into_opaque_box",
            "duplicate of count_into_opaque_box: the sampled directive overrides its name",
        )
        for n in ("one", "two", "three", "four")
    ),
)


# rungs -----------------------------------------------------------------------------------
#: Rungs per scene, easiest first; the catalogue task itself is the rung above the last.
#: ``reach_both`` needs an object on each half (multi-object scenes); spell has no
#: carry_to because its row has no fixed place.
RUNG_LADDERS: dict[str, tuple[str, ...]] = {
    "handover": ("reach_above", "reach", "touch", "grasp_lift", "carry_to"),
    "bottle_placement": ("reach_above", "reach", "reach_both", "touch", "grasp_lift", "carry_to"),
    "bottle_throw": ("reach_above", "reach", "reach_both", "touch", "grasp_lift", "carry_to"),
    "grab_from_clutter": ("reach_above", "reach", "reach_both", "touch", "grasp_lift", "carry_to"),
    "put_relative": ("reach_above", "reach", "reach_both", "touch", "grasp_lift", "carry_to"),
    "spell_cat": ("reach_above", "reach", "reach_both", "touch", "grasp_lift"),
    "sort_lego": ("reach_above", "reach", "touch", "grasp_lift", "carry_to"),
}
#: Rung task prefix per scene; every spell word shares one scene.
_RUNG_PREFIX = {"spell_cat": "spell"}
#: Short episodes: a few turns and 40-60 s of simulated time. Locating objects without
#: calibration takes probing motions (about 25 s in the minimal-profile reference).
_RUNG_LIMITS = {
    "reach_above": EpisodeLimits(max_turns=8, max_physics_steps=20_000),
    "reach": EpisodeLimits(max_turns=8, max_physics_steps=20_000),
    "reach_both": EpisodeLimits(max_turns=8, max_physics_steps=24_000),
    "touch": EpisodeLimits(max_turns=8, max_physics_steps=20_000),
    "grasp_lift": EpisodeLimits(max_turns=10, max_physics_steps=24_000),
    "carry_to": EpisodeLimits(max_turns=12, max_physics_steps=30_000),
}
_RUNG_SUMMARY = {
    "reach_above": "hover one gripper 5-10 cm above a named object",
    "reach": "bring one gripper to a named object, as if about to grasp it",
    "reach_both": "hover each gripper above a different named object",
    "touch": "touch a named object with a finger without moving it",
    "grasp_lift": "pick up a named object and hold it at least 5 cm up",
    "carry_to": "pick up a named object and hold it over a named place",
}


def rung_task_name(scene: str, rung: str) -> str:
    """Name of the rung task for a scene in ``RUNG_LADDERS``: ``handover.reach``, ``spell.touch``."""
    return f"{_RUNG_PREFIX.get(scene, scene)}.{rung}"


def _rung_spec(base: TaskSpec, rung: str) -> TaskSpec:
    return TaskSpec(
        name=rung_task_name(base.name, rung),
        abc_task=base.abc_task,
        instruction="{abc_prompt}",
        tier=base.tier,
        family=base.family,
        default_limits=_RUNG_LIMITS[rung],
        randomization=dict(base.randomization),
        object_joint_pattern=base.object_joint_pattern,
        diagnostics=("grasp",),
        colour_directive=base.colour_directive,
        peak_memory_gb=base.peak_memory_gb,
        screen_lost_objects=base.screen_lost_objects,
        excluded_seeds=base.excluded_seeds,
        description=f"Rung {rung} on the {base.name} scene: {_RUNG_SUMMARY[rung]}.",
        rung=rung,
        base_task=base.name,
    )


_RUNG_LIST: tuple[TaskSpec, ...] = tuple(
    _rung_spec(TASKS[base], rung) for base, ladder in RUNG_LADDERS.items() for rung in ladder
)
RUNG_TASKS: dict[str, TaskSpec] = {t.name: t for t in _RUNG_LIST}


def rung_tasks(*tiers: Tier, rungs: tuple[str, ...] | None = None) -> tuple[TaskSpec, ...]:
    """Rung tasks on scenes of the given tiers (all tiers if none), optionally only ``rungs``."""
    unknown = sorted(set(tiers) - set(TIERS))
    if unknown:
        raise ValueError(f"Expected tiers in {list(TIERS)}, got {unknown}")
    return tuple(
        t
        for t in _RUNG_LIST
        if (not tiers or t.tier in tiers) and (rungs is None or t.rung in rungs)
    )


def get_task(name: str) -> TaskSpec:
    """Task spec by our name, its ABC task name or a rung task name (``<scene>.<rung>``);
    an unknown name lists the valid ones."""
    if name in RUNG_TASKS:
        return RUNG_TASKS[name]
    key = _ALIASES.get(name, name)
    try:
        return TASKS[key]
    except KeyError:
        excluded = next((e for e in EXCLUDED if e.abc_task == name), None)
        if excluded is not None:
            raise ValueError(f"Task {name!r} is excluded: {excluded.reason}") from None
        raise ValueError(f"Expected task in {sorted(TASKS)}, got {name!r}") from None


def tasks_in(*tiers: Tier) -> tuple[TaskSpec, ...]:
    """Catalogue entries of the given tiers, in catalogue order."""
    unknown = sorted(set(tiers) - set(TIERS))
    if unknown:
        raise ValueError(f"Expected tiers in {list(TIERS)}, got {unknown}")
    return tuple(t for t in _TASK_LIST if t.tier in tiers)


def resolve_randomization(task: TaskSpec, options: dict[str, Any] | None) -> dict[str, Any]:
    """Merge task default randomization with ``options["randomization"]`` and
    shorthand keys (``bottle_count``)."""
    out = dict(task.randomization)
    if options:
        out.update(options.get("randomization") or {})
        if "bottle_count" in options:
            out["bottle_count"] = int(options["bottle_count"])
    return out
