"""What every teacher turn shares: the rungs, measured thresholds, and the small helpers turns use."""

from __future__ import annotations

import math
import re

from abc_harness.geometry import quat_from_axes, top_down

from .cells import NEAREST_MARK

RUNGS = ("reach_above", "reach", "touch", "grasp_lift", "carry_to", "full")
#: Within this horizontal distance the hovering gripper hides most of the target from the top
#: camera (percept: < 50 % visible in 60 % of states at 2.5 cm hover): keep the earlier reading.
OCCLUDED_M = 0.05
UNREACHABLE_MARK = "cannot reach:"
#: A restored start's first move: this far up from the start pose (no object height is known yet).
LOCAL_PROBE_RISE_M = 0.03
#: Wrist-image pixels (640x480) of the target between the fingers for "between", and anywhere in
#: the image for "seen": the segmentation thresholds behind a wrist reading.
WRIST_BETWEEN_PX = 200
WRIST_SEEN_PX = 50
#: Before closing, "between" also needs the object's centroid within this many pixels of the point
#: midway between the fingertips: closer, 83 % of v7 grasps held; all grasps, 57 % (210 closes).
WRIST_CENTRED_PX = 80
#: ... or the point between the fingertips within this many pixels of the object (a large object).
WRIST_ON_OBJECT_PX = 15
#: The known lateral step of the wrist-map probe, and the largest wrist-directed shift.
WRIST_PROBE_M = 0.01
WRIST_SHIFT_MAX_M = 0.05
NEAREST = re.compile(r"out of reach \((\w+)\); " + NEAREST_MARK + r" \([^)]*\), ([\d.]+) cm away")
REASON = re.compile(r"reason='(\w+)'")
EMPTY_GAP_M = 0.004  # fingers closer than this hold nothing
MAX_CORRECTIONS = 4
#: teacher-v6 gap cells test the finger gap against a grid constant (0.004 sat within 1 mm of a
#: perturbed camera coordinate and tripped the leak scan).
V6_GAP_M = 0.005
#: teacher-v6 hold checks at the object's top, before any probe: image units per metre of the
#: top camera at the workspace centre (measured at (0.30, 0, 0.05), unperturbed: u = -666 y,
#: v = -790 x; 620-860 across the workspace), rounded, the same constant in every episode.
NOMINAL_SCALE = ((0.0, -670.0), (-780.0, 0.0))


def within(value: float | None, limit: float) -> bool:
    """A measured distance under ``limit`` (None: not measured)."""
    return value is not None and value <= limit


def compose_reply(plan: str, cell: str) -> str:
    """The model-facing reply of one turn: the plan text, then the cell in one python block. The
    one place a reply is composed (a reasoning passage before the code would go here)."""
    return f"{plan}\n\n```python\n{cell.rstrip()}\n```"


def orients(yaw: float) -> list[tuple[float, float, float, float]]:
    """The orientations a cell's ``go`` tries, in order (see ``CellWriter._go_def``)."""
    return [
        top_down(yaw),
        top_down(yaw + math.pi),
        quat_from_axes(approach=(0.5, 0, -0.87), closing=(0, 1, 0)),
        quat_from_axes(approach=(0.71, 0, -0.71), closing=(0, 1, 0)),
    ]


def grid(v: float) -> float:
    """Round to the 5 mm grid every teacher constant uses."""
    return round(float(v) * 200.0) / 200.0
