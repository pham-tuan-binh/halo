"""The state timeline of one episode: qpos at every control step, and what the robot was doing then.

``TimelineRecorder`` chains onto the backend's ``on_control_step`` hook, so it samples exactly the states the
simulator passed through while the harness ran each cell. It also logs each backend call a cell makes that
moves the robot or takes a picture (``execute``, ``execute_joints``, ``render``) with the frame range it
covered. The browser sets each qpos row into MuJoCo's kinematic twin (``scene.py``) and draws it: recorded
states, never re-stepped physics.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: Backend calls a cell can make that move the arms or grippers, and the one that takes a picture.
_MOTION_CALLS = ("execute", "execute_joints")
_LOOK_CALL = "render"


@dataclass
class Event:
    kind: str  # "motion" or "look"
    turn: int
    start: int  # first frame index
    end: int  # last frame index (inclusive)
    detail: dict[str, Any] = field(default_factory=dict)


def _target_joints(backend: Any) -> list[str]:
    """The object joints the task names as its target: a rung's ``rung_targets``, else the full task's mover."""
    native = backend.evaluate() or {}
    names = []
    for value in (native.get("rung_targets") or {}).values():
        names += (
            [value] if isinstance(value, str) else [v for v in value or [] if isinstance(v, str)]
        )
    if not names:
        meta = (backend.scene_config().get("randomization") or {}).get("metadata") or {}
        if meta.get("mover_object"):
            names = [f"{meta['mover_object']}_joint"]
    model = backend.sim.model
    known = {model.joint(j).name for j in range(model.njnt)}
    return [n for n in names if n in known]


class TimelineRecorder:
    """Samples one backend's qpos at each control step; ``turn`` says which cell is running."""

    def __init__(self) -> None:
        self.times: list[float] = []
        self.qpos: list[np.ndarray] = []
        self.events: list[Event] = []
        self.turn = 0
        #: per frame: [left opening, right opening, left tool x y z, right tool x y z] (workspace frame)
        self.arms: list[list[float]] = []
        #: per frame: workspace position of each object joint named in ``targets``
        self.objects: list[list[float]] = []
        self.targets: list[str] = []
        self._backend: Any = None

    def attach(self, backend: Any) -> None:
        """Start sampling ``backend`` (an ``AbcBackend`` right after reset); takes the reset frame now."""
        self._backend = backend
        self.targets = _target_joints(backend)
        chained = backend.on_control_step

        def on_step(b: Any = None) -> None:
            if chained is not None:
                chained(b)
            self.sample()

        backend.on_control_step = on_step
        for name in (*_MOTION_CALLS, _LOOK_CALL):
            self._log_calls(backend, name)
        self.sample()

    def _log_calls(self, backend: Any, name: str) -> None:
        call = getattr(backend, name)

        def logged(*args: Any, **kwargs: Any) -> Any:
            start = len(self.times) - 1
            out = call(*args, **kwargs)
            detail: dict[str, Any] = {}
            if name == _LOOK_CALL:
                detail["camera"] = str(args[0] if args else kwargs.get("camera"))
            else:
                detail["status"] = str(getattr(out, "status", ""))
            self.events.append(
                Event(
                    "look" if name == _LOOK_CALL else "motion",
                    self.turn,
                    start,
                    len(self.times) - 1,
                    detail,
                )
            )
            return out

        setattr(backend, name, logged)

    def sample(self) -> None:
        backend = self._backend
        data = backend.sim.data
        self.times.append(float(backend.time_s))
        self.qpos.append(np.array(data.qpos, dtype=np.float32))
        state = backend.get_state()
        self.arms.append(
            [
                state.left.gripper,
                state.right.gripper,
                *state.left.pose.position,
                *state.right.pose.position,
            ]
        )
        model = backend.sim.model
        row = []
        for name in self.targets:
            adr = int(model.jnt_qposadr[model.joint(name).id])
            row += [float(v) for v in backend.world_to_W(data.qpos[adr : adr + 3])]
        self.objects.append(row)

    def series(self) -> dict[str, Any]:
        """What the time-series views plot, one value per frame (workspace frame, metres).

        ``distance_m`` is from the acting gripper (the arm whose tool travelled furthest) to the nearest
        target object; absent when the task names no target.
        """
        arms = np.asarray(self.arms)
        out: dict[str, Any] = {
            "gripper_left": arms[:, 0],
            "gripper_right": arms[:, 1],
            "tool_height_left_m": arms[:, 4],
            "tool_height_right_m": arms[:, 7],
        }
        travel = [np.abs(np.diff(arms[:, c : c + 3], axis=0)).sum() for c in (2, 5)]
        acting = int(np.argmax(travel))
        out["acting_arm"] = ("left", "right")[acting]
        if self.targets:
            tool = arms[:, 2 + 3 * acting : 5 + 3 * acting]
            objects = np.asarray(self.objects).reshape(len(arms), len(self.targets), 3)
            out["distance_m"] = np.linalg.norm(objects - tool[:, None, :], axis=2).min(axis=1)
            out["targets"] = list(self.targets)
        return {
            k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in out.items()
        }

    def frame(self) -> int:
        """Index of the latest frame."""
        return len(self.times) - 1

    def to_bytes(self) -> bytes:
        """Gzipped little-endian float32: ``n`` times, then ``n`` rows of ``nq`` qpos values."""
        times = np.asarray(self.times, dtype="<f4")
        qpos = np.stack(self.qpos).astype("<f4")
        return gzip.compress(times.tobytes() + qpos.tobytes(), compresslevel=6, mtime=0)
