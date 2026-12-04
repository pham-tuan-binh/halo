"""Start states from a recording: the rebuilt scene with the objects where the expert found them.

The randomizer reproduces the recorded spawn poses, but objects spawn above the
table and roll on landing, so after our reset settle they can lie centimetres
from where the recording starts. A start state is therefore the rebuilt scene
(under the episode's perturbation preset) with every task object posed from
``scene_qpos[frame]``, both arms at our home pose with open grippers, settled,
validated and captured as an ``abc_rl.resets`` record: a row's ``reset`` that
``AbcCodeEnv.reset`` restores. Frame 0 starts a whole episode; a later frame
starts a per-object sub-episode with the earlier objects already done.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np
from abc_harness.contract import EpisodeLimits

from ..backend.snapshot import capture_state
from ..env import EnvConfig, abc_backend_factory
from ..perturb import apply_perturbation, resolve_perturbation
from ..resets.episode import ResetState
from ..tasks import get_task
from .expert import SceneMismatch, _canonical, _mismatch, object_joints
from .source import Episode

#: Type name of these reset records.
START_TYPE = "expert_start"
_SETTLE_S = 0.4
_STILL_M = 0.01


class StartRejected(ValueError):
    """The posed scene does not hold still, or already succeeds."""


def build_start(
    episode: Episode,
    *,
    perturbation: str = "none",
    frame: int = 0,
    situation: str | None = "",
    edit: Callable[[Any], dict[str, Any]] | None = None,
) -> ResetState:
    """The episode's scene at ``frame`` as a reset record (see the module docstring).

    ``situation`` is the sentence appended to the instruction; None derives it from the
    native evaluator (bottles already in the bin). ``edit(backend)`` changes the posed scene
    before it settles (an off-path start) and returns a record kept in ``params["edit"]``.

    Raises ``SceneMismatch`` when the scene does not rebuild exactly and
    ``StartRejected`` when an object moves more than 1 cm while settling, an arm
    touches an object, or the native evaluator already reports success.
    """
    spec = get_task(episode.source.task)
    preset = resolve_perturbation(perturbation)
    if preset.name == "heldout":
        raise ValueError("Expected a training perturbation preset, got the heldout band")
    backend = abc_backend_factory(
        task=spec,
        seed=episode.seed,
        config=EnvConfig(perturbation=perturbation, record_video=False),
        limits=EpisodeLimits(max_physics_steps=10**9),
    )
    applied = None
    try:
        ours = backend.scene_config().get("randomization")
        if _canonical(ours) != _canonical(episode.randomization):
            raise SceneMismatch(_mismatch(ours or {}, episode.randomization))
        if not preset.is_identity:
            applied = apply_perturbation(
                backend,
                preset,
                task=spec.name,
                seed=episode.seed,
                avoid_task_hues=spec.colour_directive,
            )
        m, d = backend.sim.model, backend.sim.data
        joints = object_joints(backend, spec.object_joint_pattern)
        q = episode.scene_qpos[frame]
        # Every free body (task objects, bins, boxes, clutter) where the recording has it.
        free = [
            int(m.jnt_qposadr[j])
            for j in range(m.njnt)
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        ]
        for adr in free:
            d.qpos[adr : adr + 7] = q[adr : adr + 7]
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                d.qvel[m.jnt_dofadr[j] : m.jnt_dofadr[j] + 6] = 0.0
        mujoco.mj_forward(m, d)
        edit_record = edit(backend) if edit is not None else None
        posed = {n: d.qpos[a : a + 3].copy() for n, a in joints.items()}
        backend.settle(_SETTLE_S)
        moved = {n: float(np.linalg.norm(d.qpos[a : a + 3] - posed[n])) for n, a in joints.items()}
        worst = max(moved.values(), default=0.0)
        if worst > _STILL_M:
            raise StartRejected(f"object moved {worst * 100:.1f} cm while settling")
        if _arm_touches_object(backend, joints):
            raise StartRejected("an arm touches an object at home")
        native = backend.evaluate()
        if native.get("success"):
            raise StartRejected("the native evaluator already reports success")
        if situation is None:
            done = int(native.get("num_bottles_in_bin") or 0)
            situation = (
                f"{done} bottle{'s' if done > 1 else ''} already in the bin." if done else ""
            )
        snap = capture_state(backend)
        return ResetState(
            task=spec.name,
            seed=episode.seed,
            perturbation=preset.name,
            type=START_TYPE,
            index=int(frame),
            difficulty="",
            situation=situation,
            params={
                "episode": episode.id,
                "dataset_task": episode.dataset_task,
                "frame": int(frame),
                "settle_moved_m": round(worst, 4),
                **({"edit": edit_record} if edit_record is not None else {}),
            },
            native_reward=float(native.get("reward") or 0.0),
            noop_success=False,
            release_success=False,
            attempts=1,
            state=snap.to_b64(),
        )
    finally:
        if applied is not None:
            applied.restore()
        backend.close()


def _arm_touches_object(backend: Any, joints: dict[str, int]) -> bool:
    m, d = backend.sim.model, backend.sim.data
    obj_bodies = {
        int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_qposadr[j] in joints.values()
    }
    arm_bodies = {
        b
        for b in range(m.nbody)
        if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(("left_", "right_"))
    }
    for k in range(int(d.ncon)):
        c = d.contact[k]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if (b1 in obj_bodies and b2 in arm_bodies) or (b2 in obj_bodies and b1 in arm_bodies):
            return True
    return False
