"""Numpy-only drawing aid for model-side image annotation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from .frame import Frame

_FONT_ROWS = {
    "0": "111101101101111",
    "1": "010110010010111",
    "2": "111001111100111",
    "3": "111001111001111",
    "4": "101101111001001",
    "5": "111100111001111",
    "6": "111100111101111",
    "7": "111001001001001",
    "8": "111101111101111",
    "9": "111101111001111",
    "A": "010101111101101",
    "B": "110101110101110",
    "C": "011100100100011",
    "D": "110101101101110",
    "E": "111100110100111",
    "F": "111100110100100",
    "G": "011100101101011",
    "H": "101101111101101",
    "I": "111010010010111",
    "J": "001001001101010",
    "K": "101101110101101",
    "L": "100100100100111",
    "M": "101111111101101",
    "N": "110101101101101",
    "O": "010101101101010",
    "P": "110101110100100",
    "Q": "010101101110011",
    "R": "110101110101101",
    "S": "011100010001110",
    "T": "111010010010010",
    "U": "101101101101111",
    "V": "101101101101010",
    "W": "101101111111101",
    "X": "101101010101101",
    "Y": "101101010010010",
    "Z": "111001010100111",
    "-": "000000111000000",
    ".": "000000000000010",
    ",": "000000000010100",
    ":": "000010000010000",
    "(": "010100100100010",
    ")": "010001001001010",
    "_": "000000000000111",
    "+": "000010111010000",
    "/": "001001010100100",
    "=": "000111000111000",
    "#": "101111101111101",
    " ": "000000000000000",
    "?": "111001010000010",
}
_FONT = {k: np.array([int(c) for c in v], dtype=bool).reshape(5, 3) for k, v in _FONT_ROWS.items()}

_PALETTE = [
    (255, 40, 40),
    (40, 220, 40),
    (60, 120, 255),
    (255, 220, 0),
    (255, 0, 255),
    (0, 230, 230),
    (255, 140, 0),
]


def _to_rgb_uint8(image: Any) -> np.ndarray:
    if isinstance(image, Frame):
        image = image.rgb
    a = np.asarray(image)
    if a.ndim == 2:
        a = a.astype(float)
        finite = np.isfinite(a)
        lo = float(a[finite].min()) if finite.any() else 0.0
        hi = float(a[finite].max()) if finite.any() else 1.0
        g = np.where(finite, (a - lo) / max(hi - lo, 1e-9), 0.0)
        a = np.repeat((g * 255).astype(np.uint8)[..., None], 3, axis=2)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"Expected image of shape (H, W, 3) or (H, W), got {a.shape}")
    a = a[..., :3]
    if a.dtype != np.uint8:
        a = a.astype(float)
        if np.nanmax(a) <= 1.0:
            a = a * 255.0
        a = np.clip(np.nan_to_num(a), 0, 255).astype(np.uint8)
    return a


def _draw_text(
    img: np.ndarray, x: int, y: int, text: str, color: tuple, scale: int = 2, bg: tuple = (0, 0, 0)
) -> None:
    text = str(text).upper()
    H, W = img.shape[:2]
    cw, ch = 4 * scale, 6 * scale
    x0, y0 = max(0, min(x, W - cw * len(text) - 1)), max(0, min(y, H - ch - 1))
    img[y0 : y0 + ch + scale, x0 : x0 + cw * len(text) + scale] = bg
    for i, c in enumerate(text):
        g = _FONT.get(c, _FONT["?"])
        big = np.kron(g, np.ones((scale, scale), dtype=bool))
        gx, gy = x0 + scale + i * cw, y0 + scale
        sub = img[gy : gy + big.shape[0], gx : gx + big.shape[1]]
        sub[big[: sub.shape[0], : sub.shape[1]]] = color


def annotate(
    image: Any,
    points: Iterable[Any] | None = None,
    grid: Any = False,
    color: Sequence[int] | None = None,
    radius: int = 6,
    scale: int = 2,
) -> np.ndarray:
    """Return a copy of ``image`` (Frame or array) with drawing aids.

    ``points``: iterable of ``(u, v)`` or ``(u, v, "label")`` pixel coords; each
    gets a circle + cross and its label.  ``grid``: ``True`` (every 80 px) or an
    int spacing; draws lines labelled with pixel coordinates so you can read
    positions off the image.  The result can be passed to ``show()``.
    """
    img = _to_rgb_uint8(image).copy()
    H, W = img.shape[:2]
    if grid:
        step = 80 if grid is True else int(grid)
        step = max(step, 10)
        for gx in range(step, W, step):
            img[:, gx] = (img[:, gx].astype(int) // 2 + 127).astype(np.uint8)
            _draw_text(img, gx + 2, 2, str(gx), (255, 255, 255), scale=max(1, scale - 1))
        for gy in range(step, H, step):
            img[gy, :] = (img[gy, :].astype(int) // 2 + 127).astype(np.uint8)
            _draw_text(img, 2, gy + 2, str(gy), (255, 255, 255), scale=max(1, scale - 1))
    if points is not None:
        yy, xx = np.mgrid[0:H, 0:W]
        for i, p in enumerate(points):
            p = tuple(p)
            u, v = float(p[0]), float(p[1])
            label = str(p[2]) if len(p) > 2 else str(i)
            col = tuple(color) if color is not None else _PALETTE[i % len(_PALETTE)]
            if not (math.isfinite(u) and math.isfinite(v)):
                continue
            r2 = (xx - u) ** 2 + (yy - v) ** 2
            ring = (r2 <= radius**2) & (r2 >= (radius - 2) ** 2)
            img[ring] = col
            ui, vi = int(round(u)), int(round(v))
            if 0 <= vi < H:
                img[vi, max(0, ui - radius - 3) : min(W, ui + radius + 4)] = col
            if 0 <= ui < W:
                img[max(0, vi - radius - 3) : min(H, vi + radius + 4), ui] = col
            if label:
                _draw_text(img, ui + radius + 2, vi - radius - 2, label, col, scale=scale)
    return img
