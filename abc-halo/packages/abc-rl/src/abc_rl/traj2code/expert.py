"""An expert episode in our backend: the rebuilt scene, posed frames, tool tracks, source checks.

``rebuild`` constructs ``AbcBackend`` for the episode's catalogue task with the
recorded randomizer seed and requires the randomizer's record (object poses,
scales, variants, prompt metadata) to equal the recorded one: then an ordinary
``(task, seed)`` reset of ``AbcCodeEnv`` starts in the expert's scene, and any
frame can be posed from ``scene_qpos``. ``track`` turns the recorded joints into
tool poses in the workspace frame W with our FK and tool convention.
``source_check`` poses every frame: the native evaluator at the last frame and
the contact diagnostics (handover verdict, grasps) over the whole recording.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from ..backend.core import AbcBackend
from ..backend.geometry import mat_to_quat
from ..backend.snapshot import _rounded
from ..diagnostics import EpisodeDiagnostics, MujocoContactProbe
from ..tasks import get_task
from .source import FPS, GRIP_INDEX, Episode

ARMS = ("left", "right")
#: A commanded gripper at or below this is "closed" (the teleop trigger pre-shapes above it,
#: around 0.3-0.8; some operators squeeze only to about 0.1).
CLOSED_CMD = 0.12


class SceneMismatch(ValueError):
    """The rebuilt scene's randomizer record differs from the recorded one."""


def _canonical(record: Any) -> str:
    return json.dumps(_rounded(record), sort_keys=True, default=str)


def rebuild(episode: Episode, **backend_kwargs: Any) -> AbcBackend:
    """``AbcBackend`` for the episode's scene; raises ``SceneMismatch`` (after closing it)
    when the randomizer does not reproduce the recorded record from the recorded seed."""
    spec = get_task(episode.source.task)
    backend = AbcBackend(spec.abc_task, seed=episode.seed, enable_depth=False, **backend_kwargs)
    ours = backend.scene_config().get("randomization")
    if _canonical(ours) != _canonical(episode.randomization):
        backend.close()
        raise SceneMismatch(_mismatch(ours or {}, episode.randomization))
    if backend.sim.model.nq != episode.scene_qpos.shape[1]:
        backend.close()
        raise SceneMismatch(
            f"model nq {backend.sim.model.nq} != recorded {episode.scene_qpos.shape[1]}"
        )
    return backend


def _mismatch(ours: dict[str, Any], rec: dict[str, Any]) -> str:
    for key in ("object_states", "scale_states", "metadata"):
        if _canonical(ours.get(key)) != _canonical(rec.get(key)):
            a, b = ours.get(key) or {}, rec.get(key) or {}
            if isinstance(a, dict) and isinstance(b, dict):
                if set(a) != set(b):
                    return f"{key}: keys differ ({len(a)} vs {len(b)})"
                diff = sorted(k for k in a if _canonical(a[k]) != _canonical(b[k]))
                return f"{key}: {diff[:4]} differ"
            return f"{key} differs"
    return "record differs"


def pose_frame(backend: AbcBackend, qpos: np.ndarray) -> None:
    """Write a recorded scene qpos into the backend's simulator (velocities zero)."""
    m, d = backend.sim.model, backend.sim.data
    d.qpos[:] = qpos
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)


def object_joints(backend: AbcBackend, pattern: str) -> dict[str, int]:
    """Free joints of task objects: name -> qpos address."""
    m = backend.sim.model
    rx = re.compile(pattern)
    out = {}
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if rx.fullmatch(name) and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            out[name] = int(m.jnt_qposadr[j])
    return out


@dataclass
class ExpertTrack:
    """Tool poses (W), gripper channels and object positions (W) per recorded frame."""

    episode_id: str
    task: str
    seed: int
    pos: dict[str, np.ndarray]  # arm -> (T, 3)
    quat: dict[str, np.ndarray]  # arm -> (T, 4), w-first, the contract's convention
    grip_cmd: dict[str, np.ndarray]  # arm -> (T,), 1 open .. 0 closed
    grip_state: dict[str, np.ndarray]
    objects: dict[str, np.ndarray]  # joint name -> (T, 3) centre in W
    object_quats: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.grip_cmd["left"])

    def time(self, t: int) -> float:
        return t / FPS

    def closed(self, arm: str) -> np.ndarray:
        return self.grip_cmd[arm] <= CLOSED_CMD


def track(backend: AbcBackend, episode: Episode) -> ExpertTrack:
    """Expert tool poses by our FK on the recorded joints; objects from ``scene_qpos``."""
    q = episode.scene_qpos
    kin = backend.kin
    pos = {a: np.empty((len(q), 3)) for a in ARMS}
    quat = {a: np.empty((len(q), 4)) for a in ARMS}
    for t in range(len(q)):
        for a in ARMS:
            p, R = kin.fk(a, q[t, kin.qadr[a]])
            pos[a][t] = backend.world_to_W(p)
            quat[a][t] = mat_to_quat(R)
    spec = get_task(episode.source.task)
    joints = object_joints(backend, spec.object_joint_pattern)
    objects = {
        n: np.asarray([backend.world_to_W(row[a : a + 3]) for row in q]) for n, a in joints.items()
    }
    object_quats = {n: q[:, a + 3 : a + 7].copy() for n, a in joints.items()}
    return ExpertTrack(
        episode_id=episode.id,
        task=spec.name,
        seed=episode.seed,
        pos=pos,
        quat=quat,
        grip_cmd={a: episode.actions[:, GRIP_INDEX[a]].copy() for a in ARMS},
        grip_state={a: episode.states[:, GRIP_INDEX[a]].copy() for a in ARMS},
        objects=objects,
        object_quats=object_quats,
    )


def source_check(backend: AbcBackend, episode: Episode, *, stride: int = 1) -> dict[str, Any]:
    """Native evaluation of the posed last frame and contact diagnostics over posed frames.

    Leaves the backend posed at the last frame.
    """
    spec = get_task(episode.source.task)
    m, d = backend.sim.model, backend.sim.data
    probe = MujocoContactProbe(m, d, spec.object_joint_pattern)
    diag = EpisodeDiagnostics(spec.diagnostics)
    frames = list(range(0, len(episode), stride))
    if frames[-1] != len(episode) - 1:
        frames.append(len(episode) - 1)
    for t in frames:
        pose_frame(backend, episode.scene_qpos[t])
        diag.add(probe.sample(t / FPS, t))
    native = backend.evaluate()
    summary = diag.summarize(native)
    out = {
        "success": bool(native.get("success")),
        "reward": float(native.get("reward") or 0.0),
        "native": {k: v for k, v in native.items() if isinstance(v, int | float | bool | str)},
        "handover_verdict": summary.get("handover_verdict"),
        "grasp": summary.get("grasp"),
    }
    if "bottles_in_bin" in native:
        out["bottles_in_bin"] = list(native.get("bottles_in_bin") or [])
    return out


def render_check(
    episode: Episode, frames: list[int] | None = None, camera: str = "top"
) -> dict[str, Any]:
    """Our render of posed frames against the recorded video (grey level, 4x downsampled).

    Returns the mean absolute difference to the same frame and, as a control, to the
    other checked frames. Builds its own backend at the dataset's image size.
    """
    import imageio.v3 as iio  # noqa: PLC0415  (only this check decodes video)

    h, w = int(episode.metadata["image_height"]), int(episode.metadata["image_width"])
    cams = list(episode.metadata["cameras"])
    row = cams.index(camera)
    video = iio.imread(episode.path / episode.metadata["videos"]["combined"])
    frames = frames or [0, len(episode) // 2, len(episode) - 1]
    backend = rebuild(episode, image_size=(h, w))
    cam = {"top": "top", "left": "left_wrist", "right": "right_wrist"}[camera]

    def small(a: np.ndarray) -> np.ndarray:
        g = a.astype(float).mean(-1)
        return g[: h // 4 * 4, : w // 4 * 4].reshape(h // 4, 4, w // 4, 4).mean((1, 3))

    try:
        ours = {}
        for t in frames:
            pose_frame(backend, episode.scene_qpos[t])
            ours[t] = small(backend.render(cam).rgb)
    finally:
        backend.close()
    rec = {t: small(video[t][row * h : (row + 1) * h]) for t in frames}
    same = [float(np.abs(ours[t] - rec[t]).mean()) for t in frames]
    other = [
        float(np.mean([np.abs(ours[t] - rec[s]).mean() for s in frames if s != t])) for t in frames
    ]
    return {"frames": frames, "mae_same": same, "mae_other": other}
