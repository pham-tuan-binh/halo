"""Reading noise: what a student's "the mug is at about pixel (412, 263)" gets wrong.

Calibrated on the pointing probe of the base model (Qwen3.5-9B, 640x480, Qwen's
0-1000 answer grid scored in pixels; ``data/pointing_errors_qwen3.5-9b.json``,
288 object and 394 gripper answers). Measured: the radial error of one answer,
objects median 10.9 px (0.66 within 20 px), grippers 19.7 px (0.51); the tail
above 60 px (21 % objects, 11 % grippers) is mostly the wrong thing picked.

Assumed, not measured (the probe asked each scene once): the error direction is
uniform; an answer is ``sqrt(persist)`` of a per-episode, per-thing bias plus
``sqrt(1 - persist)`` of a fresh draw, so looking again at the same thing moves
the reading a little and keeps most of the error; the gross tail is drawn apart
as explicit misreads (``misread_prob``), so the continuous part uses the
answers within ``gross_px``. ``scale`` shrinks or widens every error.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

_DATA = Path(__file__).parent / "measured" / "pointing_errors_qwen3.5-9b.json"


@dataclass(frozen=True)
class NoiseConfig:
    """Reading-noise parameters; ``to_dict`` goes into the dataset manifest."""

    scale: float = 1.0
    #: True readings: every by-eye number is the privileged value at the convention's
    #: resolution (positions 0-1000 integers, heights on the 5 mm grid); no misreads.
    exact: bool = False
    #: A long-axis angle judged by eye (assumed, not measured), degrees.
    angle_sigma_deg: float = 15.0
    persist: float = 0.85
    gross_px: float = 60.0
    misread_prob: float = 0.08
    #: Height of an object judged by eye: multiplicative log-normal sigma, plus an additive sigma.
    height_log_sigma: float = 0.2
    height_add_sigma_m: float = 0.006
    #: Offset of the target from the gripper read in one image, when they are close.
    offset_base_px: float = 2.0
    offset_frac: float = 0.12
    offset_max_px: float = 80.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_errors(path: Path = _DATA) -> dict[str, np.ndarray]:
    raw = json.loads(path.read_text())
    return {kind: np.asarray(raw[kind], dtype=float) for kind in ("object", "gripper")}


class ReadingNoise:
    """Seeded per episode; ``read(thing, kind, true_uv)`` returns a noisy pixel reading."""

    def __init__(self, rng: np.random.Generator, config: NoiseConfig | None = None) -> None:
        self.rng = rng
        self.config = config or NoiseConfig()
        errors = load_errors()
        self._core = {k: v[v <= self.config.gross_px] for k, v in errors.items()}
        self._bias: dict[str, np.ndarray] = {}

    def _draw(self, kind: str) -> np.ndarray:
        if self.config.exact:
            return np.zeros(2)
        radius = float(self.rng.choice(self._core[kind])) * self.config.scale
        angle = float(self.rng.uniform(0.0, 2.0 * math.pi))
        return radius * np.array([math.cos(angle), math.sin(angle)])

    def read(self, thing: str, kind: str, true_uv: tuple[float, float]) -> tuple[float, float]:
        """Noisy (u, v) pixel reading of ``thing`` (``kind`` "object" or "gripper")."""
        if kind not in self._core:
            raise ValueError(f"Expected kind in {sorted(self._core)}, got {kind!r}")
        if thing not in self._bias:
            self._bias[thing] = self._draw(kind)
        p = self.config.persist
        err = math.sqrt(p) * self._bias[thing] + math.sqrt(1.0 - p) * self._draw(kind)
        return float(true_uv[0] + err[0]), float(true_uv[1] + err[1])

    def read_offset(self, true_offset: tuple[float, float]) -> tuple[float, float]:
        """The target's offset from the gripper judged in one image (assumed, not measured:
        ``offset_base_px`` plus ``offset_frac`` of the offset, per coordinate)."""
        c = self.config
        if c.exact:
            return float(true_offset[0]), float(true_offset[1])
        sigma = c.offset_base_px + c.offset_frac * math.hypot(*true_offset)
        return (
            float(true_offset[0] + self.rng.normal(0.0, sigma) * c.scale),
            float(true_offset[1] + self.rng.normal(0.0, sigma) * c.scale),
        )

    def forget(self, thing: str) -> None:
        """A new look at a thing whose appearance changed (e.g. the gripper turned)."""
        self._bias.pop(thing, None)

    def height(self, true_m: float) -> float:
        """An object's height judged from its appearance, metres, rounded to 5 mm."""
        c = self.config
        if c.exact:
            return max(0.01, round(true_m * 200.0) / 200.0)
        est = true_m * math.exp(self.rng.normal(0.0, c.height_log_sigma))
        est += self.rng.normal(0.0, c.height_add_sigma_m)
        return max(0.01, round(est * 200.0) / 200.0)

    def misread(self) -> bool:
        return not self.config.exact and bool(self.rng.random() < self.config.misread_prob)

    @property
    def source(self) -> str:
        """The ``reading_source`` tag of rows built from these readings."""
        return "true" if self.config.exact or self.config.scale == 0 else "noised"
