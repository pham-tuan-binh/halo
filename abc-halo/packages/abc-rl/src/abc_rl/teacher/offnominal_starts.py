"""Off-nominal start states the teacher makes itself (the one-version data step's replacement for student starts).

``offnominal_start`` resets a scene, moves the arm nearer the target runner side (no cell) to a perturbed pose,
optionally half-closes its gripper, and snapshots there. The teacher then plays the episode from that state with
no history, as it does from goal and mid-task starts. Kinds:

- ``far``: 10-40 cm from the target horizontally, 8-25 cm above the table (a wrong or unfinished approach);
- ``near``: 2-8 cm off, 3-10 cm above the object's top (a correction is due);
- ``hover``: 0-3 cm off, 4-8 cm above the top, gripper open (an approach start: the descent and the wrist check
  come at once, so wrist recoveries fit the token limit);
- ``half_closed``: as ``near`` with the gripper at 0.4 (a hesitant or interrupted grasp).

A state is kept only when no object moved more than 5 mm and the task is not already passed. The record has the
layout of the other starts (``reset.type == "offnominal"``), so ``generate`` runs the teacher from it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

KINDS = ("far", "near", "hover", "half_closed")
_BANDS = {
    "far": ((0.10, 0.40), (0.08, 0.25), False),
    "near": ((0.02, 0.08), (0.03, 0.10), True),
    "hover": ((0.0, 0.03), (0.04, 0.08), True),
    "half_closed": ((0.02, 0.08), (0.03, 0.10), True),
}
_MOVED_M = 0.005


def offnominal_start(
    task: str, seed: int, perturbation: str, kind: str, index: int
) -> dict[str, Any]:
    """One start record, or ``{"skipped": reason}``."""
    from abc_harness.contract import ArmTarget, EpisodeLimits, Waypoint  # noqa: PLC0415
    from abc_harness.geometry import Pose  # noqa: PLC0415

    from ..backend.snapshot import capture_state  # noqa: PLC0415
    from ..env import AbcCodeEnv, EnvConfig, InfrastructureError  # noqa: PLC0415
    from ..tasks import get_task  # noqa: PLC0415
    from .policy import _orients  # noqa: PLC0415
    from .privileged import FULL_TASKS, Oracle, attach_full_task_plan  # noqa: PLC0415

    if kind not in KINDS:
        raise ValueError(f"Expected kind in {list(KINDS)}, got {kind!r}")
    spec = get_task(task)
    env = AbcCodeEnv(
        EnvConfig(
            sdk_profile="minimal_v2_unaided",
            record_video=False,
            sandbox="inprocess",
            auto_views=(),
            perturbation=perturbation,
        )
    )
    try:
        try:
            env.reset(task, int(seed), EpisodeLimits(max_turns=1, max_physics_steps=30000))
        except InfrastructureError as e:
            return {"skipped": f"reset: {e}"}
        if spec.rung is None and spec.name in FULL_TASKS:
            attach_full_task_plan(env)
        oracle = Oracle(env)
        target = oracle.target()
        arm = "left" if target.center[1] > 0 else "right"
        rng = np.random.default_rng([int(seed), index, KINDS.index(kind), 13])
        (r_lo, r_hi), (z_lo, z_hi), above_top = _BANDS[kind]
        r, a = rng.uniform(r_lo, r_hi), rng.uniform(0.0, 2 * math.pi)
        x, y = target.center[0] + r * math.cos(a), target.center[1] + r * math.sin(a)
        z = (target.top_z_m if above_top else 0.0) + rng.uniform(z_lo, z_hi)
        grip = 0.4 if kind == "half_closed" else 1.0
        before = oracle.other_objects("")
        moved = None
        for q in _orients(0.0) + _orients(math.pi / 2):
            path = [(x, y, max(z, target.top_z_m + 0.08)), (x, y, z)]
            results = [
                env.backend.execute([Waypoint(**{arm: ArmTarget(Pose(p, q), 1.0)})]) for p in path
            ]
            if all(res.status == "ok" for res in results):
                moved = q
                break
        if moved is None:
            return {"skipped": "unreachable"}
        if grip != 1.0:
            env.backend.execute([Waypoint(**{arm: ArmTarget(None, grip)})])
        after = oracle.other_objects("")
        shift = max(
            (math.dist(before[k][:2], after[k][:2]) for k in before if k in after), default=0.0
        )
        if shift > _MOVED_M:
            return {"skipped": f"object moved {shift * 100:.1f} cm"}
        verdict = env.backend.evaluate()
        if bool(verdict.get("success")):
            return {"skipped": "already passed"}
        tool = oracle.tool(arm)
        metrics = {
            "arm": arm,
            "dist_xy_cm": round(
                math.hypot(tool[0] - target.center[0], tool[1] - target.center[1]) * 100, 2
            ),
            "above_top_cm": round((tool[2] - target.top_z_m) * 100, 2),
            "gripper": grip,
            "success": False,
            "objective": float(verdict.get("reward") or 0.0),
        }
        snap = capture_state(env.backend).to_b64()
    finally:
        env.close()
    reset = {
        "task": task,
        "seed": int(seed),
        "perturbation": perturbation,
        "type": "offnominal",
        "index": index,
        "difficulty": kind,
        "situation": "",
        "params": metrics,
        "native_reward": metrics["objective"],
        "noop_success": False,
        "release_success": False,
        "attempts": 1,
        "state": snap,
    }
    return {
        "state_id": f"{task}-s{seed}-{perturbation}-{kind}{index}",
        "task": task,
        "seed": int(seed),
        "perturbation": perturbation,
        "bin": kind,
        "flags": [kind],
        "metrics": metrics,
        "origin": "offnominal-start",
        "reset": reset,
    }
