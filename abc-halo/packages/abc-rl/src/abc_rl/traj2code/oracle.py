"""Stage-A check: the expert's segments replayed as cells with exact (privileged) key poses.

Each segment (both arms between two gripper events) is one ``robot.move_waypoints``
call over the union of both arms' key frames, at the expert's pace where our
speed limits allow, followed by the segment's gripper events. While a hand is
open its fingers follow the expert's pre-shaping; a throw opens the fingers on
the motion's last waypoint. Nothing here is student-plausible: it measures
whether the waypoint abstraction and our controller reproduce the expert.
"""

from __future__ import annotations

from typing import Any

from .chunk import KeyPose, Segment
from .source import FPS


def _pose(k: KeyPose) -> str:
    p, q = k.pos, k.quat
    return (
        f"Pose(({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}), "
        f"({q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f}, {q[3]:.4f}))"
    )


#: Motion while holding runs at this fraction of the expert's pace (our controller's
#: min-jerk segments accelerate harder than the teleoperated arm; slower keeps the grip).
HELD_PACE = 0.5
#: A grasp closes this much below the expert's grasp point (a firmer, deeper grip).
GRASP_DEPTH_M = 0.005


def segment_cell(seg: Segment, held: dict[str, bool]) -> str:
    """Code for one segment; ``held`` (arm -> holding) is updated by its events."""
    throws = {p.arm for p in seg.events if p.name == "release" and p.extra.get("kind") == "throw"}
    closing = {p.arm for p in seg.events if p.name == "close"}
    lines = [f"# {' + '.join(seg.names)}"]
    if seg.waypoints:
        wps, prev = [], seg.t0
        for i, (t, wp) in enumerate(zip(seg.frames, seg.waypoints, strict=True)):
            parts = []
            last = i == len(seg.waypoints) - 1
            for arm, k in wp.items():
                if arm in closing and last:
                    k = KeyPose(k.t, (k.pos[0], k.pos[1], k.pos[2] - GRASP_DEPTH_M), k.quat, k.grip)
                parts.append(f"'{arm}': {_pose(k)}")
                if arm in throws and i == len(seg.waypoints) - 1:
                    parts.append(f"'{arm}_gripper': 1.0")
                elif not held[arm]:
                    parts.append(f"'{arm}_gripper': {max(0.2, round(k.grip, 1)):.1f}")
            pace = HELD_PACE if any(held[a] for a in wp) and not throws else 1.0
            parts.append(f"'duration': {max(0.1, (t - prev) / FPS / pace):.2f}")
            prev = t
            wps.append("{" + ", ".join(parts) + "}")
        lines.append("r = robot.move_waypoints([\n    " + ",\n    ".join(wps) + "])")
        lines.append("print(r.status, r.message[:200])")
    for p in seg.events:
        if p.name in ("close", "exchange"):
            lines.append(f"robot.gripper({p.arm}=0.0)")
            held[p.arm] = True
        else:
            if p.arm not in throws:
                lines.append(f"robot.gripper({p.arm}=1.0)")
            held[p.arm] = False
    lines.append(
        "st = robot.state(); print('widths', round(st.left.gripper_width_m, 4), "
        "round(st.right.gripper_width_m, 4))"
    )
    return "\n".join(lines) + "\n"


def oracle_cells(segs: list[Segment]) -> list[str]:
    held = {"left": False, "right": False}
    return [segment_cell(s, held) for s in segs]


class CellListPolicy:
    """Plays a fixed list of cells, then stops (``act`` returns None)."""

    name = "traj2code-oracle"

    def __init__(self, cells: list[str], metadata: dict[str, Any] | None = None) -> None:
        self.cells = list(cells)
        self.metadata = metadata or {}
        self.last_metadata: dict[str, Any] = {}
        self._i = 0

    def reset(self, observation: Any) -> None:
        self._i = 0

    def act(self, observation: Any) -> str | None:
        if self._i >= len(self.cells):
            return None
        cell = self.cells[self._i]
        self._i += 1
        self.last_metadata = {"raw_text": f"```python\n{cell}```"}
        return cell
