"""Monocular depth estimators: one RGB image in, one depth map out."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

DepthKind = Literal["metric", "relative_inverse"]


@dataclass(frozen=True)
class EstimatorSpec:
    """A Hub checkpoint the estimator can load, pinned to one revision.

    ``kind`` is ``metric`` (metres along the optical axis) or ``relative_inverse``
    (an affine-invariant inverse depth: larger is nearer, unknown scale and shift).
    """

    name: str
    repo: str
    revision: str
    kind: DepthKind
    licence: str
    weights_mb: int
    params_m: float


ESTIMATORS: tuple[EstimatorSpec, ...] = (
    EstimatorSpec(
        name="da2-metric-indoor-small",
        repo="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        revision="8078d68a9c75a972131914f6afd0c1723be0da7f",
        kind="metric",
        licence="apache-2.0 (Depth-Anything-V2-Small and its fine-tunes, upstream README)",
        weights_mb=99,
        params_m=24.8,
    ),
    EstimatorSpec(
        name="da2-small",
        repo="depth-anything/Depth-Anything-V2-Small-hf",
        revision="5426e4f0f36572d16453bbda7a8389317b1bef99",
        kind="relative_inverse",
        licence="apache-2.0",
        weights_mb=99,
        params_m=24.8,
    ),
)
DEFAULT_ESTIMATOR = "da2-metric-indoor-small"


def get_estimator_spec(name: str) -> EstimatorSpec:
    """Spec by name; an unknown name lists the catalogue."""
    for spec in ESTIMATORS:
        if spec.name == name:
            return spec
    raise ValueError(f"Expected estimator in {[s.name for s in ESTIMATORS]}, got {name!r}")


class DepthEstimator(Protocol):
    """Anything that turns an RGB image into a depth map of the same size."""

    spec: EstimatorSpec

    def estimate(self, rgb: np.ndarray) -> np.ndarray: ...


class HfDepthEstimator:
    """A transformers depth model on CPU or one GPU, run in this process.

    Needs ``torch``, ``torchvision`` and ``transformers`` (the Halo image has all
    three; the CPU uv environment installs them with the ``depth`` extra). The output
    is resized back to the input size with bilinear interpolation. Inference is float32
    under ``torch.inference_mode``; the same image gives a bit-identical map on repeat
    calls with the same device and thread count.
    """

    def __init__(
        self,
        spec: EstimatorSpec,
        *,
        device: str = "cpu",
        threads: int | None = None,
        input_short_side_px: int = 518,
    ):
        import torch  # noqa: PLC0415  # optional dependency, absent in the CPU uv env
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # noqa: PLC0415

        self.spec = spec
        self.device = device
        self._torch = torch
        if threads is not None:
            torch.set_num_threads(int(threads))
        t0 = time.perf_counter()
        # Pinned: the PIL backend resizes differently (up to 0.018 in normalised pixel
        # values), and the accuracy study ran on torchvision, which the Halo image ships.
        self._processor = AutoImageProcessor.from_pretrained(
            spec.repo,
            revision=spec.revision,
            size={"height": input_short_side_px, "width": input_short_side_px},
            backend="torchvision",
        )
        self._model = AutoModelForDepthEstimation.from_pretrained(
            spec.repo, revision=spec.revision, dtype=torch.float32
        )
        self._model.to(device).eval()
        self.load_s = time.perf_counter() - t0
        self.input_short_side_px = int(input_short_side_px)
        self._lock = threading.Lock()

    def estimate(self, rgb: np.ndarray) -> np.ndarray:
        """Depth map (H, W) float32 for one (H, W, 3) uint8 image; units per ``spec.kind``."""
        return self.estimate_batch([rgb])[0]

    def estimate_batch(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """One forward pass over images of one size."""
        torch = self._torch
        for im in images:
            if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8:
                raise ValueError(f"Expected (H, W, 3) uint8 RGB, got {im.shape} {im.dtype}")
        h, w = images[0].shape[:2]
        if any(im.shape[:2] != (h, w) for im in images):
            raise ValueError(f"Expected images of one size, got {[im.shape for im in images]}")
        inputs = self._processor(images=list(images), return_tensors="pt").to(self.device)
        with self._lock, torch.inference_mode():
            pred = self._model(**inputs).predicted_depth
            pred = torch.nn.functional.interpolate(
                pred[:, None], size=(h, w), mode="bilinear", align_corners=False
            )[:, 0]
        return [np.ascontiguousarray(p, dtype=np.float32) for p in pred.float().cpu().numpy()]

    def record(self) -> dict[str, Any]:
        return {
            "name": self.spec.name,
            "repo": self.spec.repo,
            "revision": self.spec.revision,
            "kind": self.spec.kind,
            "device": self.device,
            "processor": type(self._processor).__name__,
            "input_short_side_px": self.input_short_side_px,
        }


_cache: dict[tuple[str, str, int | None], HfDepthEstimator] = {}
_cache_lock = threading.Lock()


def load_estimator(
    name: str = DEFAULT_ESTIMATOR, *, device: str | None = None, threads: int | None = None
) -> HfDepthEstimator:
    """One estimator per (name, device, threads) per process, shared by every episode in it.

    ``device`` defaults to ``ABC_DEPTH_DEVICE`` or ``cpu``; ``threads`` to
    ``ABC_DEPTH_THREADS`` or torch's default.
    """
    device = device or os.environ.get("ABC_DEPTH_DEVICE", "cpu")
    if threads is None and os.environ.get("ABC_DEPTH_THREADS"):
        threads = int(os.environ["ABC_DEPTH_THREADS"])
    key = (name, device, threads)
    with _cache_lock:
        if key not in _cache:
            _cache[key] = HfDepthEstimator(get_estimator_spec(name), device=device, threads=threads)
        return _cache[key]
