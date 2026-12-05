"""Start states at the goal and a few centimetres off it, for teaching the stop (teacher-v6).

``goal_start`` resets a ``reach`` rung, moves the nearer arm runner side (no cell) to the
object's top, either within 1 cm of the rung's spot (``hold``: the right action is to verify in
the image and call done() without moving) or 3.5-7 cm off it (``near``: one more correction),
and snapshots the simulator there. A state is kept only when no object moved and the rung's
own evaluator agrees with the label (``hold`` passes, ``near`` does not). The record has the
layout of ``make_teacher_dataset.py select``'s starts, with ``reset.type == "goal"``, so
``generate --starts`` runs the teacher from it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

KINDS = ("hold", "near")
_HOLD_M = (0.0, 0.01)
_NEAR_M = (0.035, 0.07)
_MOVED_M = 0.005


def goal_start(task: str, seed: int, perturbation: str, kind: str, index: int) -> dict[str, Any]:
    """One start record, or ``{"skipped": reason}``."""
    from abc_harness.contract import ArmTarget, EpisodeLimits, Waypoint  # noqa: PLC0415
    from abc_harness.geometry import Pose  # noqa: PLC0415

    from ..backend.snapshot import capture_state  # noqa: PLC0415
    from ..env import AbcCodeEnv, EnvConfig, InfrastructureError  # noqa: PLC0415
    from ..tasks import get_task  # noqa: PLC0415
    from .policy import _orients  # noqa: PLC0415
    from .privileged import Oracle  # noqa: PLC0415

    if kind not in KINDS:
        raise ValueError(f"Expected kind in {list(KINDS)}, got {kind!r}")
    spec = get_task(task)
    if spec.rung != "reach":
        raise ValueError(f"Expected a reach rung task, got {task!r}")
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
        oracle = Oracle(env)
        target = oracle.target()
        arm = "left" if target.center[1] > 0 else "right"
        rng = np.random.default_rng([int(seed), index, KINDS.index(kind), 7])
        lo, hi = _HOLD_M if kind == "hold" else _NEAR_M
        r, a = rng.uniform(lo, hi), rng.uniform(0.0, 2 * math.pi)
        x, y = target.center[0] + r * math.cos(a), target.center[1] + r * math.sin(a)
        z = target.top_z_m + rng.uniform(0.005, 0.015)
        before = oracle.other_objects("")
        moved = None
        for q in _orients(0.0) + _orients(math.pi / 2):
            path = [(x, y, z + 0.08), (x, y, z)]
            results = [
                env.backend.execute([Waypoint(**{arm: ArmTarget(Pose(p, q), 1.0)})]) for p in path
            ]
            if all(res.status == "ok" for res in results):
                moved = q
                break
        if moved is None:
            return {"skipped": "unreachable"}
        after = oracle.other_objects("")
        shift = max(
            (math.dist(before[k][:2], after[k][:2]) for k in before if k in after), default=0.0
        )
        if shift > _MOVED_M:
            return {"skipped": f"object moved {shift * 100:.1f} cm"}
        tool = oracle.tool(arm)
        d = math.hypot(tool[0] - target.center[0], tool[1] - target.center[1])
        verdict = env.backend.evaluate()
        success = bool(verdict.get("success"))
        if (kind == "hold") != success:
            return {"skipped": f"{kind} state evaluates success={success} at {d * 100:.1f} cm"}
        metrics = {
            "arm": arm,
            "dist_xy_cm": round(d * 100, 2),
            "above_top_cm": round((tool[2] - target.top_z_m) * 100, 2),
            "success": success,
            "objective": float(verdict.get("reward") or 0.0),
        }
        snap = capture_state(env.backend).to_b64()
    finally:
        env.close()
    state_id = f"{task}-s{seed}-{perturbation}-{kind}{index}"
    reset = {
        "task": task,
        "seed": int(seed),
        "perturbation": perturbation,
        "type": "goal",
        "index": index,
        "difficulty": kind,
        "situation": "",
        "params": metrics,
        "native_reward": metrics["objective"],
        "noop_success": success,
        "release_success": False,
        "attempts": 1,
        "state": snap,
    }
    return {
        "state_id": state_id,
        "task": task,
        "seed": int(seed),
        "perturbation": perturbation,
        "bin": kind,
        "flags": [kind],
        "metrics": metrics,
        "origin": "goal-start",
        "reset": reset,
    }
