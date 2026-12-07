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


class TimelineRecorder:
    """Samples one backend's qpos at each control step; ``turn`` says which cell is running."""

    def __init__(self) -> None:
        self.times: list[float] = []
        self.qpos: list[np.ndarray] = []
        self.events: list[Event] = []
        self.turn = 0
        self._backend: Any = None

    def attach(self, backend: Any) -> None:
        """Start sampling ``backend`` (an ``AbcBackend`` right after reset); takes the reset frame now."""
        self._backend = backend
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
        sim = self._backend.sim
        self.times.append(float(self._backend.time_s))
        self.qpos.append(np.array(sim.data.qpos, dtype=np.float32))

    def frame(self) -> int:
        """Index of the latest frame."""
        return len(self.times) - 1

    def to_bytes(self) -> bytes:
        """Gzipped little-endian float32: ``n`` times, then ``n`` rows of ``nq`` qpos values."""
        times = np.asarray(self.times, dtype="<f4")
        qpos = np.stack(self.qpos).astype("<f4")
        return gzip.compress(times.tobytes() + qpos.tobytes(), compresslevel=6, mtime=0)
