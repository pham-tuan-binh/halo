"""Model-facing text of the Halo episodes: system prompt, observation turns, nudges.

Generic manipulation guidance only; the task comes from the environment. The
SDK reference is the session's own description for its profile, so a
``minimal`` episode never mentions calibration helpers it cannot call.
"""

from __future__ import annotations

import re

PROMPT_VERSION = "abc-halo-v1"
#: System prompt of the ``minimal_v2`` profile (signal study); frozen by a test.
PROMPT_VERSION_V2 = "abc-halo-v2"
#: System prompt of ``minimal_v2_unaided`` (no training aids; deployment and evaluation).
PROMPT_VERSION_V2_UNAIDED = "abc-halo-v2-unaided"
#: System prompt of ``minimal_v3_unaided``: the v2 unaided text plus the arm's kinematics calls.
PROMPT_VERSION_V3_UNAIDED = "abc-halo-v3-unaided"
#: Suffix of the prompt version when no turn count reaches the model (contract v3).
HIDDEN_TURNS_SUFFIX = "-noturns"

_SYSTEM = """\
You control a bimanual robot by writing Python code. Two 6-DoF arms ("left" and "right") with parallel-jaw grippers are mounted side by side at one edge of a table; cameras watch the table (an overhead "top" camera and one camera on each wrist).

# The loop
Each turn you write ONE Python cell. It runs in a persistent interpreter private to this episode: variables and functions you define stay available in later cells (unless a cell times out, which restarts the interpreter and loses them). After the cell runs you receive its status (ok / error / unreachable / timeout / budget_exhausted / rejected), everything it printed, the traceback if it raised, the measured robot state and the remaining budgets. Then you write the next cell, adapting to what actually happened. The episode ends when you call done(...), when a budget runs out, or when the task is detected as complete. Motions and waits consume simulated time from the motion budget; looking, printing and computing do not.

{observation_rules}

# How to work well
1. Look before you move: print robot.state() and inspect the camera images.
2. Find objects by computation: segment them in the image arrays with numpy (colour or brightness against the table, connected regions, centroids, extents) and print the numbers.
3. Relate image positions to robot positions from evidence. {calibration_rule}
4. Move in small, verifiable steps. Grasp: open the gripper, move a few centimetres above the object with the fingers closing across its narrow side, descend, close, then check before lifting. After closing, read gripper_width_m from robot.state(): fully closed means you missed; stopped partly open means something is between the fingers.
5. Write reusable helpers early and call them in later cells.
6. Handle failures. An unreachable target raises UnreachableError and nothing of that motion executes: catch it and try another height, orientation, a closer point or the other arm. If an object slipped or moved, look again and re-plan.
7. When you believe the task is complete, check it, then call done("<one-line summary>"). Do not stop early while budget remains.

# Response format
Write a brief plan (a few sentences: what you know, what this cell does, how you will check it). Then write exactly one fenced code block:
```python
# your cell
```
Put all code for this turn in that block and write nothing after it. Use print() for anything you want to read next turn.

# Robot SDK reference
{sdk_description}
"""

_TEXT_RULES = """\
# What you observe
You receive text only: no images reach you. robot.look(camera).rgb returns the camera image as an H x W x 3 uint8 numpy array inside your cell. Analyse it there and print compact numbers (pixel coordinates, sizes, colours, counts), never whole arrays. show() has no effect for you."""

_IMAGE_RULES = """\
# What you observe
After each cell you also see the "top" camera image and any images your cell passed to show() (at most {max_images} per observation). Images are for understanding the scene; precise positions must come from code that analyses robot.look(camera).rgb."""

_CALIBRATION_MINIMAL = (
    "The cameras are uncalibrated and may sit differently in every episode, so measure the "
    "mapping yourself: move a gripper to known positions (robot.state() reports exactly where "
    "it is), find it in the image, and fit the pixel-to-workspace relation from those pairs. "
    "Re-check it near the object before a precise motion."
)
_CALIBRATION_FULL = (
    "Frames carry calibration: frame.pixel_to_world(u, v, z=<height>) and, with depth, "
    "frame.deproject(u, v) give workspace points; frame.project(xyz) maps back for checking."
)

LENGTH_CUTOFF_NUDGE = (
    "Your previous reply was cut off before its ```python block was complete, so nothing was "
    "executed. Reply with a short plan and one complete ```python block."
)
EMPTY_TURN_NUDGE = (
    "Your previous reply was empty, so nothing was executed. Reply with a short plan and one "
    "```python block."
)
NO_CODE_FEEDBACK = (
    "Your reply contained no ```python block, so nothing was executed and the turn was used. "
    "Reply with a short plan followed by exactly one ```python block."
)


_SYSTEM_V2 = """\
You control a bimanual robot by writing Python code. Two 6-DoF arms ("left" and "right") with parallel-jaw grippers are mounted side by side at one edge of a table; cameras watch the table (an overhead "top" camera and one camera on each wrist).

# The loop
Each turn you write ONE Python cell. It runs in a persistent interpreter private to this episode: variables stay available in later cells. After the cell runs you receive its status (ok / error / unreachable / timeout / budget_exhausted / rejected), what it printed, the error if it raised, the robot state, the remaining budgets and the images. The episode ends when you call done(...), when the task is detected as complete, or when the turns run out. Turns are few: plan to finish in about five cells.

{observation_rules}

# How to work well
1. Find the target in the top image and write its image coordinates (x, y), each 0-1000, in your plan.
2. Use the left arm for a target in the left half of the top image (x < 500) and the right arm otherwise. Bring that gripper near the target, about 10 cm above the table, and measure s (image units per metre) with one known 5 cm move along x, reading the gripper with marker_position.
3. Each turn, read the target by eye in the latest image, get the grasp point with marker_position, compute the step from their offset and s, and make it in one move. Do the final alignment a few cm above the object, then change only the height.
4. Watch the motion feedback: a WARNING that an arm is away from its commanded pose means it hit something; move it up and around.
5. Check the result in the image before you call done("<one-line summary>"). Do not stop early while turns remain.

# Response format
Write a brief plan: the target's image coordinates you read this turn, what you conclude, and what this cell does. Then write exactly one fenced code block:
```python
# your cell
```
Write nothing after the block. Use print() for numbers you want to read next turn.

# Robot SDK reference
{sdk_description}
"""

_IMAGE_RULES_V2 = """\
# What you observe
After each cell you see the "top" camera image and the images your cell passed to show() (at most {max_images} per observation). Positions in an image are image coordinates (x, y): x from 0 (left edge) to 1000 (right edge), y from 0 (top edge) to 1000 (bottom edge)."""


_SYSTEM_V2_UNAIDED = _SYSTEM_V2.replace(
    "measure s (image units per metre) with one known 5 cm move along x, reading the gripper "
    "with marker_position.",
    "measure s (image units per metre) with one known 5 cm move along x, reading where its "
    "grasp point (between the fingertips) appears in the image before and after.",
).replace(
    "read the target by eye in the latest image, get the grasp point with marker_position,",
    "read the target and the grasp point by eye in the latest image,",
)
_KINEMATICS_STEP_V3 = """\
4. Plan with the arm's kinematics, which move nothing and cost no time: once you have a target position in metres (the grasp point plus the image offset divided by s), check it with robot.ik or robot.orientations before moving, and check every waypoint of a carry the same way. When a check fails, read its reason, then pick the other arm, another orientation or a nearer waypoint instead of trying the move.
"""
_SYSTEM_V3_UNAIDED = (
    _SYSTEM_V2_UNAIDED.replace(
        "5. Check the result in the image", "6. Check the result in the image"
    )
    .replace("4. Watch the motion feedback", "5. Watch the motion feedback")
    .replace("5. Watch the motion feedback", _KINEMATICS_STEP_V3 + "5. Watch the motion feedback")
)
_V2_SYSTEMS = {
    "minimal_v2": _SYSTEM_V2,
    "minimal_v2_unaided": _SYSTEM_V2_UNAIDED,
    "minimal_v3_unaided": _SYSTEM_V3_UNAIDED,
}
_V2_VERSIONS = {
    "minimal_v2": PROMPT_VERSION_V2,
    "minimal_v2_unaided": PROMPT_VERSION_V2_UNAIDED,
    "minimal_v3_unaided": PROMPT_VERSION_V3_UNAIDED,
}
#: The v2 sentences that tell the model about the turn cap, and their replacements without it.
_TURN_SENTENCES = (
    (
        "The episode ends when you call done(...), when the task is detected as complete, or "
        "when the turns run out. Turns are few: plan to finish in about five cells.",
        "The episode ends when you call done(...) or when the task is detected as complete.",
    ),
    ("Do not stop early while turns remain.", "Do not stop early."),
)


def _without_turns(system: str) -> str:
    """The v2 system text with every mention of the turn cap removed."""
    for old, new in _TURN_SENTENCES:
        if old not in system:
            raise ValueError(f"Expected the v2 system text to contain {old!r}")
        system = system.replace(old, new)
    return system


def prompt_version(profile: str, *, show_turn_budget: bool = True) -> str:
    """Version of the system prompt shown for ``profile``, recorded with every episode."""
    version = _V2_VERSIONS.get(profile, PROMPT_VERSION)
    return version if show_turn_budget else version + HIDDEN_TURNS_SUFFIX


def system_prompt(
    sdk_description: str,
    *,
    profile: str,
    observation: str,
    max_images: int,
    show_turn_budget: bool = True,
) -> str:
    """The episode's system turn for an SDK profile and an observation mode; without
    ``show_turn_budget`` it never mentions turns running out (v2 profiles only)."""
    if profile in _V2_SYSTEMS:
        rules = (
            _TEXT_RULES if observation == "text" else _IMAGE_RULES_V2.format(max_images=max_images)
        )
        system = _V2_SYSTEMS[profile] if show_turn_budget else _without_turns(_V2_SYSTEMS[profile])
        return system.format(observation_rules=rules, sdk_description=sdk_description.strip())
    if not show_turn_budget:
        raise ValueError(f"Expected a v2 profile for a hidden turn budget, got {profile!r}")
    rules = _TEXT_RULES if observation == "text" else _IMAGE_RULES.format(max_images=max_images)
    calibration = _CALIBRATION_FULL if profile == "full" else _CALIBRATION_MINIMAL
    return _SYSTEM.format(
        observation_rules=rules,
        calibration_rule=calibration,
        sdk_description=sdk_description.strip(),
    )


def first_turn_text(instruction: str, state_text: str, budget_text: str) -> str:
    """The first user turn: the task, the robot state and the budgets."""
    return (
        f"# Task\n{instruction}\n\nInitial observation (no cell has run yet).\n\n"
        f"# Robot state\n{state_text}\n\n# Budgets\n{budget_text}\n\nWrite your first cell."
    )


def observation_text(
    turn: int,
    feedback: str,
    state_text: str,
    budget_text: str,
    *,
    last: bool,
    show_turn_budget: bool = True,
) -> str:
    """The user turn after cell ``turn``: its feedback, the robot state and the budgets.
    Without ``show_turn_budget`` the last turn is not announced and the feedback's turn
    count is removed."""
    if not show_turn_budget:
        feedback, last = hide_turns(feedback), False
    tail = (
        "This is your last turn: finish, check, then call done(...)."
        if last
        else "Write the next cell."
    )
    return (
        f"# Result of cell {turn}\n{feedback.strip() or '(no output)'}\n\n"
        f"# Robot state\n{state_text}\n\n# Budgets\n{budget_text}\n\n{tail}"
    )


#: The turn count in ``abc_rl``'s cell feedback, and its turn-budget end message.
_FEEDBACK_TURNS = re.compile(r"^budget: turns \d+/\d+ used \(\d+ left\); ", re.MULTILINE)
_FEEDBACK_TURN_END = "Episode ended: turn budget exhausted."


def hide_turns(feedback: str) -> str:
    """Cell feedback without its turn count (the motion budget stays)."""
    return _FEEDBACK_TURNS.sub("budget: ", feedback).replace(_FEEDBACK_TURN_END, "Episode ended.")


_TURNS_REMAINING = re.compile(r"Turns remaining: \d+\. ")
_LAST_TURN_TAIL = "This is your last turn: finish, check, then call done(...)."


def system_without_turns(system: str) -> str:
    """A rendered v2 system turn as ``show_turn_budget: false`` renders it."""
    return _without_turns(system)


def user_text_without_turns(text: str) -> str:
    """A rendered user turn's text as ``show_turn_budget: false`` renders it."""
    text = _TURNS_REMAINING.sub("", hide_turns(text))
    return text.replace(_LAST_TURN_TAIL, "Write the next cell.")


def budget_text(
    turns_remaining: int | None, physics_steps_remaining: int, physics_dt_s: float
) -> str:
    """The budgets line; ``turns_remaining`` None leaves the turn count out."""
    turns = "" if turns_remaining is None else f"Turns remaining: {turns_remaining}. "
    return (
        f"{turns}Motion budget remaining: {physics_steps_remaining} "
        f"physics steps (~{physics_steps_remaining * physics_dt_s:.1f} s of simulated motion)."
    )
