"""Coloured finger markers: their colours, and finding them in an RGB image.

Profiles with ``finger_markers`` show each gripper's fingers in one colour (the backend
paints them). ``marker_position`` finds those pixels in an image the cell already has,
by hue alone: it reads no calibration and no simulator state, so it is what a cell could
compute itself with numpy.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Finger colours (RGBA, 0..1): magenta left, cyan right. Both sit at least 40 degrees of
#: hue from every colour a task names (red, orange, yellow, green, blue, purple).
FINGER_MARKER_RGBA: dict[str, tuple[float, float, float, float]] = {
    "left": (1.0, 0.1, 0.75, 1.0),
    "right": (0.0, 0.85, 0.95, 1.0),
}
#: Hue window (degrees) per arm; lighting and tint perturbations shift hue by a few degrees.
_HUE_DEG = {"left": (295.0, 335.0), "right": (170.0, 200.0)}
_MIN_SATURATION = 0.45
_MIN_VALUE = 0.25
_MIN_PIXELS = 12
#: Share of the marker pixels lowest in the image whose mean is reported: the fingers point
#: down and the top camera looks from above and behind, so their lower half sits around the
#: grasp point (measured on training scenes: ``baseline-sample/signal/marker_check.py``).
_TIP_SHARE = 0.5


def _hue_sat_val(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = rgb.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(axis=-1), a.min(axis=-1)
    delta = mx - mn
    safe = np.where(delta > 1e-6, delta, 1.0)
    hue = np.where(
        mx == r,
        ((g - b) / safe) % 6.0,
        np.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0),
    )
    sat = np.where(mx > 1e-6, delta / np.where(mx > 1e-6, mx, 1.0), 0.0)
    return np.where(delta > 1e-6, hue * 60.0, -1.0), sat, mx


def marker_mask(image: Any, arm: str) -> np.ndarray:
    """H x W bool mask of the pixels in ``arm``'s marker colour."""
    if arm not in _HUE_DEG:
        raise ValueError(f"Expected arm in {sorted(_HUE_DEG)}, got {arm!r}")
    rgb = np.asarray(getattr(image, "rgb", image))
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"Expected an H x W x 3 image, got shape {rgb.shape}")
    hue, sat, val = _hue_sat_val(rgb[..., :3])
    lo, hi = _HUE_DEG[arm]
    return (hue >= lo) & (hue <= hi) & (sat >= _MIN_SATURATION) & (val >= _MIN_VALUE)


def marker_position(image: Any, arm: str) -> tuple[float, float] | None:
    """Image coordinates (x, y), 0-1000 each, near ``arm``'s grasp point, or None if unseen.

    The mean of the lower half (in the image) of the arm's marker pixels; with the gripper
    pointing down it falls within about 2 cm of the grasp point.
    """
    mask = marker_mask(image, arm)
    rows, cols = np.nonzero(mask)
    if rows.size < _MIN_PIXELS:
        return None
    k = max(_MIN_PIXELS, int(rows.size * _TIP_SHARE))
    low = np.argsort(rows)[-k:]
    h, w = mask.shape
    return (
        round(float(cols[low].mean() + 0.5) * 1000.0 / w, 1),
        round(float(rows[low].mean() + 0.5) * 1000.0 / h, 1),
    )
