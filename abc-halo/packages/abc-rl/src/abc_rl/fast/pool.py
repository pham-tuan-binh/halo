"""Idle ABC-Sim environments kept between episodes, so a worker resets in place."""

from __future__ import annotations

import atexit
import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

# Large arrays fixed by the mesh assets: no perturbation edits them, and hashing them
# would cost more than a reset.
_UNHASHED_PREFIXES = ("bvh_", "mesh_face", "mesh_graph", "mesh_poly", "names", "name_", "text_")
_array_names: tuple[str, ...] | None = None


def model_fingerprint(model: Any) -> str:
    """Hash of every editable ``MjModel`` array and option struct, to notice edits made in an episode."""
    global _array_names
    if _array_names is None:
        _array_names = tuple(
            n
            for n in dir(model)
            if not n.startswith(("_", *_UNHASHED_PREFIXES))
            and isinstance(getattr(model, n, None), np.ndarray)
        )
    h = hashlib.sha256()
    for name in _array_names:
        arr = getattr(model, name)
        if arr.size:
            h.update(name.encode())
            h.update(np.ascontiguousarray(arr).view(np.uint8).tobytes())
    for attr in ("opt", "vis", "stat"):
        h.update(repr(getattr(model, attr)).encode())
    return h.hexdigest()[:16]


@dataclass
class IdleEnv:
    """An environment between episodes, with what the next backend may reuse."""

    env: Any
    #: the model was edited during the last episode (an in-place reset would keep the edit)
    dirty: bool
    #: the render context built for ``env.model``; valid only while the reset keeps that model
    canvas: Any = None

    def close(self) -> None:
        if self.canvas is not None:
            self.canvas.close()
        self.env.close()


class EnvPool:
    """Most-recently-used idle environments keyed by ABC task name; thread safe.

    The caller resets a taken environment and must discard it when ``dirty`` is set
    and the reset kept the same ``MjModel`` (the edit would carry over).
    """

    def __init__(self, capacity: int = 1):
        self.capacity = int(capacity)
        self._idle: OrderedDict[int, tuple[str, IdleEnv]] = OrderedDict()
        self._lock = threading.Lock()
        self._exit_hook = False

    def take(self, key: str) -> IdleEnv | None:
        """Most recently returned idle environment for ``key``, or None."""
        with self._lock:
            for slot, (k, idle) in reversed(self._idle.items()):
                if k == key:
                    del self._idle[slot]
                    return idle
        return None

    def give(self, key: str, idle: IdleEnv) -> None:
        """Keep ``idle`` for ``key``; closes whatever no longer fits."""
        with self._lock:
            self._idle[id(idle)] = (key, idle)
            if not self._exit_hook:
                # Idle envs hold GL contexts. Exit hooks run last-registered first, and the
                # GL backend registered its own (which unloads EGL) when the first context
                # was made, so this one runs before it and frees the contexts cleanly.
                atexit.register(self.clear)
                self._exit_hook = True
        self._trim()

    def resize(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self._trim()

    def clear(self) -> None:
        """Close every idle environment."""
        with self._lock:
            evicted = [idle for _, idle in self._idle.values()]
            self._idle.clear()
        for idle in evicted:
            idle.close()

    def _trim(self) -> None:
        evicted = []
        with self._lock:
            while len(self._idle) > max(0, self.capacity):
                evicted.append(self._idle.popitem(last=False)[1][1])
        for idle in evicted:
            idle.close()

    def __len__(self) -> int:
        return len(self._idle)
