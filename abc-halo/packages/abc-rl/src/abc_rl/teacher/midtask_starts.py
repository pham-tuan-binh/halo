"""Mid-task starts for the full bottle tasks (teacher-v6): every bottle but one already in the bin.

bottle_placement and bottle_throw succeed only when every bottle ends inside the bin, too many
carries for one episode under a turn cap. ``bottle_start`` resets the full task, moves all
bottles but one into the bin runner side (free-joint poses over the bin, then the scene settles
with the arms holding still), and snapshots it when every moved bottle rests inside the bin and
the task is not yet complete. The teacher then fetches the last bottle (target given in
``reset.params.bottle``) and checks the result in the image. Records have the layout of
``make_teacher_dataset.py select``'s starts with ``reset.type == "midtask"``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

BOTTLE_TASKS = ("bottle_placement", "bottle_throw")
_SETTLE_S = 1.5


def bottle_start(task: str, seed: int, perturbation: str, index: int) -> dict[str, Any]:
    """One start record, or ``{"skipped": reason}``."""
    import mujoco  # noqa: PLC0415
    from abc_harness.contract import EpisodeLimits, Waypoint  # noqa: PLC0415

    from ..backend.snapshot import capture_state  # noqa: PLC0415
    from ..env import AbcCodeEnv, EnvConfig, InfrastructureError  # noqa: PLC0415
    from ..rung_scene import SceneReader  # noqa: PLC0415
    from ..tasks import get_task  # noqa: PLC0415

    if task not in BOTTLE_TASKS:
        raise ValueError(f"Expected a task in {list(BOTTLE_TASKS)}, got {task!r}")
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
            env.reset(task, int(seed), EpisodeLimits(max_turns=1, max_physics_steps=90000))
        except InfrastructureError as e:
            return {"skipped": f"reset: {e}"}
        backend = env.backend
        reader = SceneReader(backend, spec.object_joint_pattern)
        bin_region = reader.body_region("bin_container", 0.0)
        inner = reader.body_region("bin_container", 0.03)
        bottles = sorted(reader.probe.names)
        outside = [b for b in bottles if not bin_region.contains(reader.box(b).center[:2])]
        if len(outside) < 1:
            return {"skipped": "no bottle outside the bin"}
        rng = np.random.default_rng([int(seed), index, 11])
        keep = str(rng.choice(outside))
        m, d = backend.sim.model, backend.sim.data
        c, s = math.cos(inner.yaw_rad), math.sin(inner.yaw_rad)
        for k, name in enumerate(b for b in bottles if b != keep and b in outside):
            jid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name))
            adr = int(m.jnt_qposadr[jid])
            u, v = rng.uniform(-0.6, 0.6, 2) * np.asarray(inner.half_xy)
            w = np.array(
                [
                    inner.center_xy[0] + c * u - s * v,
                    inner.center_xy[1] + s * u + c * v,
                    0.12 + 0.06 * k,
                ]
            )
            d.qpos[adr : adr + 3] = backend.W_to_world(w)
            d.qpos[adr + 3 : adr + 7] = (1.0, 0.0, 0.0, 0.0)
            d.qvel[int(m.jnt_dofadr[jid]) : int(m.jnt_dofadr[jid]) + 6] = 0.0
        mujoco.mj_forward(m, d)
        res = backend.execute([Waypoint(duration_s=_SETTLE_S)])
        if res.status != "ok":
            return {"skipped": f"settle: {res.status}"}
        inside = [b for b in bottles if bin_region.contains(reader.box(b).center[:2])]
        if sorted(inside) != sorted(b for b in bottles if b != keep):
            return {
                "skipped": f"{len(inside)} of {len(bottles) - 1} placed bottles rest in the bin"
            }
        verdict = backend.evaluate()
        if verdict.get("success"):
            return {"skipped": "already complete"}
        box = reader.box(keep)
        metrics = {
            "bottle": keep,
            "bottles": len(bottles),
            "in_bin": len(inside),
            "bottle_xy": [round(float(v), 3) for v in box.center[:2]],
            "success": False,
            "objective": float(verdict.get("reward") or 0.0),
        }
        snap = capture_state(backend).to_b64()
    finally:
        env.close()
    reset = {
        "task": task,
        "seed": int(seed),
        "perturbation": perturbation,
        "type": "midtask",
        "index": index,
        "difficulty": f"{len(bottles) - 1}_in_bin",
        "situation": "",
        "params": metrics,
        "native_reward": metrics["objective"],
        "noop_success": False,
        "release_success": False,
        "attempts": 1,
        "state": snap,
    }
    return {
        "state_id": f"{task}-s{seed}-{perturbation}-mid{index}",
        "task": task,
        "seed": int(seed),
        "perturbation": perturbation,
        "bin": "midtask",
        "flags": [],
        "metrics": metrics,
        "origin": "midtask-start",
        "reset": reset,
    }
