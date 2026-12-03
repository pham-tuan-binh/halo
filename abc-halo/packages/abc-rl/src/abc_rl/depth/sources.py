"""Depth sources of the ``minimal_depth`` profile: simulator, degraded simulator, estimator."""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from .estimator import DEFAULT_ESTIMATOR, DepthEstimator, load_estimator

DepthSource = Literal["sim", "sim_noisy", "estimated"]
DEPTH_SOURCES: tuple[str, ...] = ("sim", "sim_noisy", "estimated")


class SimDepth:
    """The simulator's depth buffer as it is."""

    needs_simulator_depth = True

    def depth(self, camera: str, rgb: np.ndarray, sim_depth: np.ndarray | None) -> np.ndarray:
        if sim_depth is None:
            raise ValueError(f"Expected a simulator depth image for camera {camera!r}, got None")
        return np.array(sim_depth, dtype=np.float32)

    def record(self) -> dict[str, Any]:
        return {"source": "sim"}


@dataclass(frozen=True)
class CameraTerms:
    """Scale terms of one camera kind: how far off the estimate's level and relief are.

    ``level`` is the ratio of the estimated to the true median distance of an image;
    ``log level = episode term + image term``, the episode term drawn once per episode
    and camera. ``relief`` multiplies depth differences around the median (below 1:
    the estimate is flatter than the scene).
    """

    log_level_mean: float
    log_level_episode_std: float
    log_level_image_std: float
    log_relief_mean: float
    log_relief_std: float


@dataclass(frozen=True)
class NoiseModel:
    """Degradation that turns simulator depth into what the estimator's output looks like.

    Applied in order to the depth ``d`` (metres) of one image:

    1. edges: a grey closing over ``thin_px`` removes near structures narrower than
       that (gripper fingers vanish into what is behind them), then a Gaussian blur of
       ``edge_blur_px`` smears depth across object boundaries;
    1b. local contrast: ``d = low + local_gain * (d - low)`` with ``low`` a Gaussian
       low-pass of ``local_sigma_px``: objects stand out of the surface around them by
       ``local_gain`` times their true height (the estimator exaggerates them while
       flattening the scene as a whole);
    2. warp: ``d *= 1 + w`` with ``w`` a smooth field, bicubic from a 4 x 3 grid of
       normal draws of standard deviation ``warp_std``;
    3. level and relief: with ``m`` the median of ``d``,
       ``d = level * (m + relief * (d - m))`` (``CameraTerms`` of the camera kind);
    4. noise: multiplicative Gaussian of ``noise_std``, blurred over ``noise_blur_px``.

    The defaults are fitted to the estimator by ``baseline-sample/depth/fit_noise.py``.
    """

    top: CameraTerms
    wrist: CameraTerms
    thin_px: int
    edge_blur_px: float
    local_gain: float
    local_sigma_px: float
    warp_std: float
    noise_std: float
    noise_blur_px: float

    def terms(self, camera: str) -> CameraTerms:
        return self.top if camera == "top" else self.wrist


#: Fitted to Depth-Anything-V2-Metric-Indoor-Small on the study scenes
#: (``baseline-sample/depth/README.md``, ``results/noise_fit.json``).
DEFAULT_NOISE = NoiseModel(
    top=CameraTerms(
        log_level_mean=1.029,
        log_level_episode_std=0.161,
        log_level_image_std=0.153,
        log_relief_mean=-0.394,
        log_relief_std=0.789,
    ),
    wrist=CameraTerms(
        log_level_mean=1.822,
        log_level_episode_std=0.177,
        log_level_image_std=0.554,
        log_relief_mean=-0.424,
        log_relief_std=0.66,
    ),
    thin_px=1,
    edge_blur_px=0.0,
    local_gain=4.0,
    local_sigma_px=20.0,
    warp_std=0.054,
    noise_std=0.03,
    noise_blur_px=2.0,
)


def degrade_depth(
    depth_m: np.ndarray,
    model: NoiseModel,
    rng: np.random.Generator,
    *,
    camera: str,
    log_level_episode: float,
) -> np.ndarray:
    """One degraded copy of ``depth_m`` (see ``NoiseModel``); ``rng`` draws the per-image terms."""
    from scipy import ndimage  # noqa: PLC0415  # scipy is in the image and the CPU env

    terms = model.terms(camera)
    d = np.asarray(depth_m, dtype=np.float64)
    h, w = d.shape
    if model.thin_px > 1:
        d = ndimage.grey_closing(d, size=(model.thin_px, model.thin_px))
    if model.edge_blur_px > 0:
        d = ndimage.gaussian_filter(d, model.edge_blur_px, mode="nearest")
    if model.local_gain != 1.0:
        low = ndimage.gaussian_filter(d, model.local_sigma_px, mode="nearest")
        d = low + model.local_gain * (d - low)
    if model.warp_std > 0:
        grid = rng.normal(0.0, model.warp_std, (3, 4))
        warp = ndimage.zoom(grid, (h / 3, w / 4), order=3, mode="nearest", grid_mode=True)
        d = d * (1.0 + warp[:h, :w])
    m = float(np.median(d))
    level = np.exp(log_level_episode + rng.normal(0.0, terms.log_level_image_std))
    relief = np.exp(rng.normal(terms.log_relief_mean, terms.log_relief_std))
    d = level * (m + relief * (d - m))
    if model.noise_std > 0:
        noise = rng.normal(0.0, 1.0, (h, w))
        if model.noise_blur_px > 0:
            noise = ndimage.gaussian_filter(noise, model.noise_blur_px, mode="wrap")
        # Unit per-pixel std after the blur, so ``noise_std`` is what each pixel gets.
        d = d * (1.0 + model.noise_std * noise / max(float(noise.std()), 1e-12))
    return np.maximum(d, 0.01).astype(np.float32)


class SimNoisyDepth:
    """Simulator depth degraded by ``NoiseModel``, seeded per episode.

    The k-th depth image of one camera in an episode always gets the same draw, so
    a replay with the same actions sees the same depth.
    """

    needs_simulator_depth = True

    def __init__(self, seed: int, model: NoiseModel = DEFAULT_NOISE):
        self.seed = int(seed)
        self.model = model
        self._episode_level: dict[str, float] = {}
        self._camera_rng: dict[str, np.random.Generator] = {}

    def depth(self, camera: str, rgb: np.ndarray, sim_depth: np.ndarray | None) -> np.ndarray:
        if sim_depth is None:
            raise ValueError(f"Expected a simulator depth image for camera {camera!r}, got None")
        if camera not in self._camera_rng:
            cam_seed = np.random.SeedSequence((self.seed, zlib.crc32(camera.encode())))
            self._camera_rng[camera] = np.random.default_rng(cam_seed)
            terms = self.model.terms(camera)
            self._episode_level[camera] = float(
                self._camera_rng[camera].normal(terms.log_level_mean, terms.log_level_episode_std)
            )
        return degrade_depth(
            sim_depth,
            self.model,
            self._camera_rng[camera],
            camera=camera,
            log_level_episode=self._episode_level[camera],
        )

    def record(self) -> dict[str, Any]:
        return {"source": "sim_noisy", "seed": self.seed, "noise_model": asdict(self.model)}


class EstimatedDepth:
    """A monocular depth model run on the RGB image; never sees simulator depth."""

    needs_simulator_depth = False

    def __init__(self, estimator: DepthEstimator):
        if estimator.spec.kind != "metric":
            raise ValueError(
                f"Expected a metric depth estimator (the SDK promises metres), got "
                f"{estimator.spec.name!r} of kind {estimator.spec.kind!r}"
            )
        self.estimator = estimator

    def depth(self, camera: str, rgb: np.ndarray, sim_depth: np.ndarray | None) -> np.ndarray:
        if sim_depth is not None:
            raise ValueError("Expected no simulator depth for the estimated source")
        return np.asarray(self.estimator.estimate(np.asarray(rgb, dtype=np.uint8)), np.float32)

    def record(self) -> dict[str, Any]:
        spec = self.estimator.spec
        rec = {"source": "estimated", "estimator": spec.name, "repo": spec.repo}
        rec["revision"] = spec.revision
        rec.update(getattr(self.estimator, "record", dict)())
        return rec


def depth_seed(task: str, seed: int) -> int:
    """Per-episode seed of the degraded source, independent of the perturbation draw."""
    ss = np.random.SeedSequence((int(seed), zlib.crc32(task.encode()), zlib.crc32(b"sim_noisy")))
    return int(ss.generate_state(1, np.uint64)[0])


def build_depth_provider(
    source: str, *, task: str, seed: int, estimator: str = DEFAULT_ESTIMATOR
) -> SimDepth | SimNoisyDepth | EstimatedDepth:
    """The provider for one episode; ``estimated`` loads (or reuses) the process's model."""
    if source == "sim":
        return SimDepth()
    if source == "sim_noisy":
        return SimNoisyDepth(depth_seed(task, seed))
    if source == "estimated":
        return EstimatedDepth(load_estimator(estimator))
    raise ValueError(f"Expected depth source in {list(DEPTH_SOURCES)}, got {source!r}")
