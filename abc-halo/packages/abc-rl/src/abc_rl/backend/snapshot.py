"""Capture and restore the full simulator state of one ``AbcBackend`` episode.

A ``SimSnapshot`` holds MuJoCo's integration state (``mjSTATE_INTEGRATION``: time,
qpos, qvel, act, warm start, ctrl, mocap, user data, plugin state, equality flags),
the backend's commanded joint and gripper targets with the hold integrator, and the
native evaluator's arrays (latches such as ``ever_success``). It is bound to one
scene: the ABC task, the seed and the physics hash of the model after any
perturbation and the randomizer's record (``scene_key``); restoring onto another
scene raises. The settled reset qpos is compared with a tolerance, not bit for bit:
resting contacts settle a few ulps differently on another CPU.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import zlib
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np
from abc_harness.contract import ARMS

_STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
_SNAPSHOT_FORMAT = 2
#: Largest settled-reset qpos difference (m, or quaternion units) still the same scene.
_RESET_QPOS_TOL = 0.02


class SnapshotMismatch(ValueError):
    """A snapshot restored onto a backend whose scene differs from the one it was taken on."""


@dataclass(frozen=True)
class SimSnapshot:
    """Everything that decides the next control steps of one episode's simulator."""

    abc_task: str
    seed: int
    #: hash of the model's physics arrays, the randomizer's record and the home pose
    scene_key: str
    physics: np.ndarray
    #: the scene's settled qpos before any motion
    reset_qpos: np.ndarray
    cmd_q: dict[str, np.ndarray]
    cmd_grip: dict[str, float]
    bias: dict[str, np.ndarray]
    bias_scale: float
    home: dict[str, np.ndarray]
    physics_steps: int = 0
    evaluator: dict[str, np.ndarray] = field(default_factory=dict)

    def to_b64(self) -> str:
        """Compressed, JSON-safe encoding (``from_b64`` reads it back bit for bit)."""
        arrays: dict[str, np.ndarray] = {"physics": self.physics, "reset_qpos": self.reset_qpos}
        for arm in ARMS:
            arrays[f"cmd_q.{arm}"] = self.cmd_q[arm]
            arrays[f"bias.{arm}"] = self.bias[arm]
            arrays[f"home.{arm}"] = self.home[arm]
        arrays["cmd_grip"] = np.array([self.cmd_grip[a] for a in ARMS])
        arrays["bias_scale"] = np.array([self.bias_scale])
        arrays["physics_steps"] = np.array([self.physics_steps])
        for name, value in self.evaluator.items():
            arrays[f"evaluator.{name}"] = value
        meta = f"{_SNAPSHOT_FORMAT}\n{self.abc_task}\n{self.seed}\n{self.scene_key}"
        arrays["meta"] = np.frombuffer(meta.encode(), dtype=np.uint8)
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        return base64.b64encode(zlib.compress(buf.getvalue(), 9)).decode()

    @classmethod
    def from_b64(cls, text: str) -> SimSnapshot:
        with np.load(io.BytesIO(zlib.decompress(base64.b64decode(text)))) as z:
            arrays = {k: z[k] for k in z.files}
        fmt, abc_task, seed, scene_key = arrays.pop("meta").tobytes().decode().split("\n")
        if int(fmt) != _SNAPSHOT_FORMAT:
            raise ValueError(f"Expected snapshot format {_SNAPSHOT_FORMAT}, got {fmt}")
        grip = arrays.pop("cmd_grip")
        return cls(
            abc_task=abc_task,
            seed=int(seed),
            scene_key=scene_key,
            physics=arrays.pop("physics"),
            reset_qpos=arrays.pop("reset_qpos"),
            cmd_q={a: arrays.pop(f"cmd_q.{a}") for a in ARMS},
            cmd_grip={a: float(grip[i]) for i, a in enumerate(ARMS)},
            bias={a: arrays.pop(f"bias.{a}") for a in ARMS},
            bias_scale=float(arrays.pop("bias_scale")[0]),
            home={a: arrays.pop(f"home.{a}") for a in ARMS},
            physics_steps=int(arrays.pop("physics_steps")[0]),
            evaluator={k.split(".", 1)[1]: v for k, v in arrays.items()},
        )


def _rounded(x: Any) -> Any:
    """``x`` with every float rounded to 9 decimals: libm differs in the last ulp across CPUs."""
    if isinstance(x, dict):
        return {str(k): _rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rounded(v) for v in x]
    if isinstance(x, float):
        return round(x, 9)
    return x


def scene_key(backend: Any) -> str:
    """Identity of a backend's scene: model physics after perturbation, the randomizer's
    record (seeded draws, identical on every machine) and the home pose."""
    record = {
        "randomization": _rounded(backend.scene_config().get("randomization")),
        "home": {a: np.round(backend._home[a], 9).tolist() for a in ARMS},
    }
    digest = hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode())
    return f"{backend._model_hash()}:{digest.hexdigest()[:16]}"


def _evaluator(backend: Any) -> Any:
    env = backend.sim
    if getattr(env, "_task_runtime", None) is not None:
        raise ValueError(
            f"Expected a task without a task runtime, got {backend.abc_task!r}: its runtime "
            "keeps state outside MjData that a snapshot would not carry"
        )
    return getattr(env, "_task_evaluator", None)


def _evaluator_arrays(evaluator: Any) -> dict[str, np.ndarray]:
    if evaluator is None:
        return {}
    return {k: v.copy() for k, v in vars(evaluator).items() if isinstance(v, np.ndarray)}


def capture_state(backend: Any) -> SimSnapshot:
    """Snapshot of ``backend``'s simulator, commanded targets and evaluator arrays."""
    m, d = backend.sim.model, backend.sim.data
    physics = np.empty(mujoco.mj_stateSize(m, _STATE_SPEC))
    mujoco.mj_getState(m, d, physics, _STATE_SPEC)
    return SimSnapshot(
        abc_task=backend.abc_task,
        seed=int(backend.seed),
        scene_key=scene_key(backend),
        physics=physics,
        reset_qpos=np.array(backend._initial_qpos, dtype=float),
        cmd_q={a: np.array(backend._cmd_q[a], dtype=float) for a in ARMS},
        cmd_grip={a: float(backend._cmd_grip[a]) for a in ARMS},
        bias={a: np.array(backend._bias[a], dtype=float) for a in ARMS},
        bias_scale=float(backend._bias_scale),
        home={a: np.array(backend._home[a], dtype=float) for a in ARMS},
        physics_steps=int(backend.physics_steps),
        evaluator=_evaluator_arrays(_evaluator(backend)),
    )


def restore_state(backend: Any, snap: SimSnapshot, *, episode_start: bool = False) -> None:
    """Write ``snap`` into ``backend``; the next control steps replay those after the capture.

    ``episode_start`` makes the restored state a new episode's first state: the
    evaluator's latches are cleared (``reset``), the episode clock and the physics
    budget start at zero, and the lost and moving objects are read from the restored
    state. The scene key is unchanged, so the backend's base snapshot stays restorable. Raises ``SnapshotMismatch``
    when the backend's scene is not the one the snapshot was taken on.
    """
    if snap.abc_task != backend.abc_task or snap.seed != int(backend.seed):
        raise SnapshotMismatch(
            f"Expected a backend for ({snap.abc_task!r}, seed {snap.seed}), "
            f"got ({backend.abc_task!r}, seed {backend.seed})"
        )
    key = scene_key(backend)
    if key != snap.scene_key:
        raise SnapshotMismatch(
            f"Expected scene {snap.scene_key}, got {key}: rebuild the backend with the "
            "perturbation and randomization the snapshot was taken under"
        )
    m, d = backend.sim.model, backend.sim.data
    if snap.physics.size != mujoco.mj_stateSize(m, _STATE_SPEC):
        raise SnapshotMismatch("Expected a snapshot of this model's state size")
    gap = float(np.max(np.abs(snap.reset_qpos - backend._initial_qpos), initial=0.0))
    if gap > _RESET_QPOS_TOL:
        raise SnapshotMismatch(
            f"Expected the scene's settled reset within {_RESET_QPOS_TOL} of the snapshot's, got "
            f"{gap:.4f}: the scene differs from the one the snapshot was taken on"
        )
    mujoco.mj_setState(m, d, snap.physics, _STATE_SPEC)
    mujoco.mj_forward(m, d)
    backend._cmd_q = {a: snap.cmd_q[a].copy() for a in ARMS}
    backend._cmd_grip = dict(snap.cmd_grip)
    backend._bias = {a: snap.bias[a].copy() for a in ARMS}
    backend._bias_scale = snap.bias_scale
    backend._home = {a: snap.home[a].copy() for a in ARMS}
    evaluator = _evaluator(backend)
    if episode_start:
        if evaluator is not None:
            evaluator.reset(nworld=1)
        backend.physics_steps = 0
        backend.unbudgeted_physics_steps = 0
        backend._over = False
        backend._t0_s = float(d.time)
        backend._lost_objects = backend._objects_off_table()
        backend._moving_objects = backend._objects_moving()
        return
    backend.physics_steps = snap.physics_steps
    if evaluator is not None:
        for name, value in snap.evaluator.items():
            setattr(evaluator, name, value.copy())
