"""A state timeline of a teacher episode for the dataset viewer (never part of a training row).

``TimelineRecorder`` wraps a policy: at reset it chains a recorder onto the backend's control-step hook (qpos at
reset and after every control step), marks the first frame of every turn, and logs each backend call that moves
or looks with its frame span. ``write`` stores beside ``episode.json``:

- ``state_timeline.bin.gz``: gzip of float32 little-endian ``times[n]`` then ``qpos[n][nq]``;
- ``state_timeline.json``: ``{"frames": n, "nq": nq, "turn_frames": {turn: [first, last]}, "calls": [...]}``, each call
  ``{"turn", "kind": "execute"|"execute_joints"|"render", "start_frame", "end_frame", "camera"}``.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np


class TimelineRecorder:
    """Forwards everything to ``policy``; records the state timeline on the side."""

    def __init__(self, policy: Any) -> None:
        self._policy = policy
        self._times: list[float] = []
        self._qpos: list[np.ndarray] = []
        self._turn = 0
        self._turn_first: dict[int, int] = {}
        self._calls: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)

    def _sample(self, backend: Any) -> None:
        self._times.append(float(backend.time_s))
        self._qpos.append(np.asarray(backend._env.data.qpos, dtype=np.float32).copy())

    def reset(self, observation: Any) -> None:
        self._policy.reset(observation)
        backend = self._policy.oracle.backend
        hook = backend.on_control_step

        def on_step(b: Any) -> None:
            if hook is not None:
                hook(b)
            self._sample(b)

        backend.on_control_step = on_step
        self._sample(backend)  # the reset state, frame 0
        for kind in ("execute", "execute_joints", "render"):
            original = getattr(backend, kind, None)
            if original is not None:
                setattr(backend, kind, self._logged(kind, original))

    def _logged(self, kind: str, original: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            start = len(self._qpos) - 1
            result = original(*args, **kwargs)
            camera = args[0] if kind == "render" and args else kwargs.get("camera")
            self._calls.append(
                {
                    "turn": self._turn,
                    "kind": kind,
                    "start_frame": start,
                    "end_frame": len(self._qpos) - 1,
                    "camera": camera,
                }
            )
            return result

        return call

    def act(self, observation: Any) -> Any:
        self._turn += 1
        self._turn_first[self._turn] = len(self._qpos) - 1
        return self._policy.act(observation)

    def write(self, run_dir: Path) -> None:
        if not self._qpos:
            return
        n, nq = len(self._qpos), int(self._qpos[0].shape[0])
        blob = (
            np.asarray(self._times, dtype="<f4").tobytes()
            + np.stack(self._qpos).astype("<f4").tobytes()
        )
        (run_dir / "state_timeline.bin.gz").write_bytes(gzip.compress(blob))
        turns = sorted(self._turn_first)
        spans = {
            t: [self._turn_first[t], (self._turn_first[nxt] if nxt else n - 1)]
            for t, nxt in zip(turns, [*turns[1:], None], strict=True)
        }
        (run_dir / "state_timeline.json").write_text(
            json.dumps({"frames": n, "nq": nq, "turn_frames": spans, "calls": self._calls})
        )
