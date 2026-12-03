"""Policies for the rung tasks: blind baselines and reference solutions.

Blind policies send fixed cells that never look at a camera; they bound what a
rung pays for motion that ignores the scene (Q17). Reference policies prove a
rung is achievable through the public SDK and measure its ceiling: ``full``
uses depth and calibration, ``minimal`` uses only RGB images and tool poses,
``minimal_depth`` adds the profile's estimated depth map to ``minimal``.
"""

from __future__ import annotations

import re
from pathlib import Path

from abc_harness.contract import Observation

from .policies.scripted.base import load_cell

_TD = "top_down(0.0)"


def _move(left=None, right=None, grip=None, duration_s=1.5) -> str:
    parts = []
    if left is not None:
        parts.append(f"left=Pose({tuple(left)}, {_TD})")
    if right is not None:
        parts.append(f"right=Pose({tuple(right)}, {_TD})")
    if grip is not None:
        parts += [f"left_gripper={grip}", f"right_gripper={grip}"]
    return f"robot.move({', '.join(parts)}, duration={duration_s})"


def _try(*lines: str) -> str:
    """Each motion in its own try block: an unreachable pose is skipped, not fatal."""
    out = []
    for line in lines:
        out += ["try:", f"    {line}", "except UnreachableError as e:", "    print('skip', e)"]
    return "\n".join(out)


#: Fixed cells per blind policy; none of them calls ``robot.look``.
BLIND_CELLS: dict[str, tuple[str, ...]] = {
    "noop": ("done()",),
    # Hover over the table centre, a guess at where objects usually are.
    "centre_hover": (_try(_move((0.30, 0.10, 0.12), (0.30, -0.10, 0.12))), "done()"),
    # Go low at the table centre with open grippers, close, lift.
    "centre_grasp": (
        _try(
            _move((0.30, 0.10, 0.10), (0.30, -0.10, 0.10)),
            _move((0.30, 0.10, 0.03), (0.30, -0.10, 0.03)),
            _move((0.30, 0.10, 0.03), (0.30, -0.10, 0.03), grip=0.0, duration_s=0.8),
            _move((0.30, 0.10, 0.12), (0.30, -0.10, 0.12)),
        ),
        "done()",
    ),
    # Straight down from the home pose, close, lift: rewards targets under the home tools.
    "home_grasp": (
        _try(
            _move((0.20, 0.31, 0.10), (0.16, -0.29, 0.10)),
            _move((0.20, 0.31, 0.03), (0.16, -0.29, 0.03)),
            _move((0.20, 0.31, 0.03), (0.16, -0.29, 0.03), grip=0.0, duration_s=0.8),
            _move((0.20, 0.31, 0.12), (0.16, -0.29, 0.12)),
        ),
        "done()",
    ),
    # Sweep both grippers low through each half, then stop hovering mid-half.
    "sweep": (
        _try(
            _move((0.15, 0.40, 0.04), (0.15, -0.40, 0.04)),
            _move((0.42, 0.40, 0.04), (0.42, -0.40, 0.04), duration_s=2.0),
            _move((0.42, 0.08, 0.04), (0.42, -0.08, 0.04), duration_s=2.0),
            _move((0.15, 0.08, 0.04), (0.15, -0.08, 0.04), duration_s=2.0),
            _move((0.28, 0.24, 0.10), (0.28, -0.24, 0.10)),
        ),
        "done()",
    ),
}


class BlindPolicy:
    """Sends ``BLIND_CELLS[kind]`` in order, ignoring every observation."""

    def __init__(self, kind: str) -> None:
        if kind not in BLIND_CELLS:
            raise ValueError(f"Expected blind policy in {sorted(BLIND_CELLS)}, got {kind!r}")
        self.kind = kind
        self.name = f"blind:{kind}"
        self._cells: list[str] = []

    def reset(self, observation: Observation) -> None:
        self._cells = list(BLIND_CELLS[self.kind])

    def act(self, observation: Observation) -> str | None:
        return self._cells.pop(0) if self._cells else None


# --------------------------------------------------------------------------- #
# reference policies
# --------------------------------------------------------------------------- #
_CELLS_DIR = Path(__file__).parent / "rung_cells"
_RUNG_PATTERNS = (
    (
        "reach_both",
        re.compile(
            r"above (?P<left>.+?), and the right gripper's grasp point hover .*? above (?P<right>.+?)\. "
        ),
    ),
    (
        "reach_above",
        re.compile(r"hovers 5 to 10 cm directly above (?P<any>.+?), and leave it there"),
    ),
    ("reach", re.compile(r"Bring one gripper to (?P<any>.+?), open, as if")),
    (
        "grasp_lift",
        re.compile(r"Pick up (?P<any>.+?) with one gripper and hold it in the air, at least"),
    ),
)
_SPATIAL_KINDS = (
    ("farthest to the left", "max_y"),
    ("farthest to the right", "min_y"),
    ("closest to the robot", "min_x"),
    ("farthest from the robot", "max_x"),
    ("closest to the middle of the table", "min_abs_y"),
    ("closest to the table's side edge", "max_abs_y"),
    ("closest to the bin", "near_receptacle"),
    ("closest to the box", "near_receptacle"),
)


def _rung_cell(name: str) -> str:
    lines = (_CELLS_DIR / f"{name}.py").read_text().splitlines()
    return "\n".join(line for line in lines if not line.startswith("# ruff:")).strip() + "\n"


def parse_designator(phrase: str) -> dict[str, str] | None:
    """Designator phrase -> ``{"kind", "half"}``; a lone label is ``"only"``; None for
    names a script cannot ground (a label among several objects is tried as ``only``)."""
    half = None
    m = re.search(r" on the (left|right) half of the table", phrase)
    if m:
        half = m.group(1)
    for text, kind in _SPATIAL_KINDS:
        if phrase.endswith(text):
            return {"kind": kind, "half": half}
    if re.match(r"the (red|yellow|blue) lego block", phrase) or "letter" in phrase:
        return None
    return {"kind": "only", "half": half}


def parse_instruction(text: str) -> tuple[str, dict[str, dict[str, str] | None]] | None:
    """(rung, {key: designator spec}) from a rung instruction, or None for other rungs."""
    for rung, pattern in _RUNG_PATTERNS:
        m = pattern.search(text)
        if m:
            return rung, {k: parse_designator(v) for k, v in m.groupdict().items()}
    return None


class ReferencePolicy:
    """Scripted reference for reach_above, reach, reach_both (every profile) and
    grasp_lift (``full`` only). It reads only the instruction, images and tool poses
    (plus depth and calibration under ``full``, estimated depth under
    ``minimal_depth``), never simulator state."""

    def __init__(self, *, profile: str) -> None:
        if profile not in ("full", "minimal", "minimal_depth"):
            raise ValueError(
                f"Expected profile in ['full', 'minimal', 'minimal_depth'], got {profile!r}"
            )
        self.profile = profile
        self.name = f"reference:{profile}"
        self._cells: list[str] = []

    def reset(self, observation: Observation) -> None:
        parsed = parse_instruction(observation.instruction)
        if parsed is None or (parsed[0] == "grasp_lift" and self.profile != "full"):
            self._cells = ['done("reference: rung not covered")\n']
            return
        rung, targets = parsed
        if any(t is None for t in targets.values()):
            self._cells = ['done("reference: designator needs recognition")\n']
            return
        spec = f"RUNG = {rung!r}\nTARGETS = {targets!r}\n"
        if self.profile == "full":
            helpers = [
                load_cell("perception"),
                load_cell("motion"),
                _rung_cell("resolve") + _rung_cell("full"),
            ]
            act = spec + _FULL_ACT
        else:
            helpers = [
                _rung_cell("minimal_camera"),
                _rung_cell("minimal_scene") + _rung_cell("resolve"),
            ]
            act = spec + _MINIMAL_ACT
            if self.profile == "minimal_depth":
                helpers.append(_rung_cell("minimal_depth"))
                act = spec + _MINIMAL_DEPTH_ACT
        self._cells = [*helpers, act, "done()\n"]

    def act(self, observation: Observation) -> str | None:
        return self._cells.pop(0) if self._cells else None


_FULL_ACT = """objects = detect()
picked = {k: resolve(objects, t) for k, t in TARGETS.items()}
print("resolved", {k: (o["center"], o["height_m"]) if o else None for k, o in picked.items()})
for key, obj in picked.items():
    if obj is None:
        continue
    arm = arm_for(obj["center"]) if key == "any" else key
    try:
        if RUNG == "grasp_lift":
            grasp_lift(arm, obj)
        else:
            reach(arm, obj, RUNG)
    except UnreachableError as e:
        print("unreachable", arm, e)
"""

_MINIMAL_ACT = """cam, background = calibrate()
objects = find_objects_rgb(cam, background)
print("objects", [(tuple(round(c, 3) for c in o["center"]), o["receptacle"]) for o in objects])
picked = {k: resolve(objects, t) for k, t in TARGETS.items()}
for key, obj in picked.items():
    if obj is None:
        print("unresolved", key)
        continue
    arm = arm_for(obj["center"]) if key == "any" else key
    goal = goal_point(RUNG, obj)
    print(f"target {key} arm={arm} center={tuple(round(c, 3) for c in obj['center'])}")
    try:
        goal = corrected_goal(cam, arm, goal)
        move_to(arm, goal)
        print(f"reached arm={arm} goal={tuple(round(v, 3) for v in goal)}")
    except UnreachableError as e:
        print("unreachable", arm, e)
"""

_MINIMAL_DEPTH_ACT = """cam, background, est = calibrate(depth=True)
objects = find_objects_depth(cam, background, est)
print("objects", [(tuple(round(c, 3) for c in o["center"]), round(o["height_m"], 3), o["receptacle"]) for o in objects])
""" + _MINIMAL_ACT.split("\n", 3)[3]
