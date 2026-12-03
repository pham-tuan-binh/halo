"""What the teacher may read and a student may not: the true camera, the target, object heights.

Everything here is runner side. The teacher uses it to decide what to do and to
fill in the numbers a student would read off the image (through
``teacher.noise``); no value read here is ever written into a cell. ``Oracle``
wraps one live ``AbcCodeEnv`` whose backend has a rung installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

_TOP = "top"


@dataclass(frozen=True)
class TargetTruth:
    """The rung target as the simulator knows it (W frame, metres)."""

    name: str
    designator: str
    center: tuple[float, float, float]
    top_z_m: float
    extent_xy_m: tuple[float, float]


class Oracle:
    """Privileged reads of one episode: camera projection, rung target, other objects."""

    def __init__(self, env: Any) -> None:
        self.env = env
        backend = env.backend
        if getattr(backend, "rung", None) is None:
            raise ValueError(f"Expected a rung task (backend.rung), got task {env.task.name!r}")
        self.backend = backend
        self.rung = backend.rung

    # ------------------------------------------------------------------ camera
    def camera(self) -> tuple[tuple[float, float, float, float], np.ndarray]:
        """Top camera intrinsics ``(fx, fy, cx, cy)`` and 4x4 camera-to-W, as rendered now."""
        cams = self.backend.cameras
        cams.sync(self.backend.sim.model, self.backend.sim.data)
        return cams.calibration(self.backend.sim.data, _TOP)

    def project(self, xyz: Any) -> tuple[float, float]:
        """Pixel (u, v) of a W point in the top view at the configured image size."""
        (fx, fy, cx, cy), cam_to_w = self.camera()
        p = np.linalg.inv(cam_to_w) @ np.r_[np.asarray(xyz, dtype=float), 1.0]
        return float(fx * p[0] / p[2] + cx), float(fy * p[1] / p[2] + cy)

    def image_size(self) -> tuple[int, int]:
        """(height, width) of observation images."""
        return tuple(int(v) for v in self.env.config.image_size)

    # ------------------------------------------------------------------ scene
    def target(self, key: str = "any") -> TargetTruth:
        name = self.rung.plan.targets[key]
        box = self.rung.reader.box(name)
        lo, hi = np.asarray(box.lo), np.asarray(box.hi)
        center = (lo + hi) / 2.0
        return TargetTruth(
            name=name,
            designator=str(self.rung.plan.designators[key]),
            center=tuple(float(v) for v in center),
            top_z_m=float(hi[2]),
            extent_xy_m=(float(hi[0] - lo[0]), float(hi[1] - lo[1])),
        )

    def target_keys(self) -> tuple[str, ...]:
        return tuple(self.rung.plan.targets)

    def other_objects(self, exclude: str) -> dict[str, tuple[float, float, float]]:
        """Top-centre points of the other task objects (for misreads: a wrong object picked)."""
        out = {}
        for name in self.rung.reader.probe.names:
            if name == exclude:
                continue
            box = self.rung.reader.box(name)
            c = (np.asarray(box.lo) + np.asarray(box.hi)) / 2.0
            out[name] = (float(c[0]), float(c[1]), float(box.hi[2]))
        return out

    def tool(self, arm: str) -> tuple[float, float, float]:
        return tuple(float(v) for v in self.backend.get_state().arm(arm).pose.position)

    def target_error_m(self, arm: str, key: str = "any") -> float:
        """Horizontal distance from the arm's tool point to the target centre (decisions only)."""
        t = self.target(key)
        p = self.tool(arm)
        return float(np.hypot(p[0] - t.center[0], p[1] - t.center[1]))

    def privileged_values(self) -> dict[str, float]:
        """Values that must never appear in a cell (leak scan): target, camera, objects."""
        (fx, _, cx, cy), cam_to_w = self.camera()
        values = {"cam_f_px": fx, "cam_cx_px": cx, "cam_cy_px": cy}
        for i, axis in enumerate("xyz"):
            values[f"cam_pos_{axis}_m"] = float(cam_to_w[i, 3])
        for key in self.target_keys():
            t = self.target(key)
            for i, axis in enumerate("xyz"):
                values[f"target_{key}_{axis}_m"] = t.center[i]
            values[f"target_{key}_top_m"] = t.top_z_m
        for name, (x, y, z) in self.other_objects("").items():
            values[f"{name}_x_m"], values[f"{name}_y_m"], values[f"{name}_top_m"] = x, y, z
        return {k: float(v) for k, v in values.items()}
