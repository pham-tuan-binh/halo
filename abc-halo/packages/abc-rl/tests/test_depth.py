"""Depth sources of the ``minimal_depth`` profile: sim, sim_noisy, estimated."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from abc_harness.contract import EpisodeLimits
from abc_rl.depth import estimator as est_mod
from abc_rl.depth.estimator import ESTIMATORS, get_estimator_spec
from abc_rl.depth.sources import (
    DEFAULT_NOISE,
    CameraTerms,
    EstimatedDepth,
    NoiseModel,
    SimDepth,
    SimNoisyDepth,
    build_depth_provider,
    degrade_depth,
)
from abc_rl.env import AbcCodeEnv, EnvConfig, needs_simulator_depth
from abc_rl.env_fake import KinematicFakeBackend, fake_backend_factory

_TABLE_M = 0.9


def _scene(h: int = 60, w: int = 80) -> np.ndarray:
    """A table at 0.9 m with a 20 px box 10 cm nearer and a 2 px rod 20 cm nearer."""
    d = np.full((h, w), _TABLE_M, dtype=np.float32)
    d[20:40, 10:30] = 0.8
    d[5:55, 60:62] = 0.7
    return d


class _MeanEstimator:
    """A metric 'estimator' that only reads the RGB image."""

    spec = get_estimator_spec("da2-metric-indoor-small")

    def __init__(self):
        self.seen: list[np.ndarray] = []

    def estimate(self, rgb):
        self.seen.append(rgb)
        return 0.5 + rgb.mean(axis=2).astype(np.float32) / 255.0


def test_catalogue_pins_revisions_and_the_default_is_metric():
    assert all(len(s.revision) == 40 for s in ESTIMATORS)
    assert est_mod.get_estimator_spec(est_mod.DEFAULT_ESTIMATOR).kind == "metric"
    with pytest.raises(ValueError, match="da2-small"):
        get_estimator_spec("midas")


def test_sim_source_returns_the_buffer_and_refuses_none():
    d = _scene()
    assert np.array_equal(SimDepth().depth("top", None, d), d)
    with pytest.raises(ValueError, match="simulator depth"):
        SimDepth().depth("top", None, None)


def test_sim_noisy_is_reproducible_per_seed_and_differs_between_seeds():
    d = _scene()
    a = [SimNoisyDepth(3).depth("top", None, d) for _ in range(2)]
    b = SimNoisyDepth(4).depth("top", None, d)
    assert np.array_equal(a[0], a[1])
    assert not np.array_equal(a[0], b)


def test_sim_noisy_draws_per_camera_independently_of_call_order():
    d = _scene()
    p, q = SimNoisyDepth(5), SimNoisyDepth(5)
    p.depth("left_wrist", None, d)
    top_after_wrist = p.depth("top", None, d)
    assert np.array_equal(top_after_wrist, q.depth("top", None, d))


def _quiet(**kw) -> NoiseModel:
    """A noise model with every term off unless given."""
    flat = CameraTerms(0.0, 0.0, 0.0, 0.0, 0.0)
    base = dict(
        top=flat,
        wrist=flat,
        thin_px=1,
        edge_blur_px=0.0,
        local_gain=1.0,
        local_sigma_px=20.0,
        warp_std=0.0,
        noise_std=0.0,
        noise_blur_px=0.0,
    )
    return NoiseModel(**{**base, **kw})


def test_sim_noisy_keeps_one_episode_level_per_camera():
    """Images of one camera share the episode level; per-image drift stays small."""
    model = _quiet(top=CameraTerms(0.0, 0.3, 0.01, 0.0, 0.0))
    d = _scene()
    firsts = []
    for seed in range(6):
        p = SimNoisyDepth(seed, model)
        m = [float(np.median(p.depth("top", None, d))) for _ in range(4)]
        firsts.append(m[0])
        assert max(m) / min(m) < 1.1
    assert max(firsts) / min(firsts) > 1.2


def test_degradation_removes_thin_near_structures_and_keeps_large_ones():
    out = degrade_depth(
        _scene(), _quiet(thin_px=5), np.random.default_rng(0), camera="top", log_level_episode=0.0
    )
    assert np.allclose(out[30, 61], _TABLE_M)  # the 2 px rod is gone
    assert np.allclose(out[30, 20], 0.8)  # the box stays


def test_degradation_level_scales_depth_and_relief_flattens_it():
    d = _scene()
    level = degrade_depth(
        d, _quiet(), np.random.default_rng(0), camera="top", log_level_episode=np.log(1.5)
    )
    assert np.allclose(level, d * 1.5, rtol=1e-5)
    flat = _quiet(top=CameraTerms(0.0, 0.0, 0.0, np.log(0.5), 0.0))
    out = degrade_depth(d, flat, np.random.default_rng(0), camera="top", log_level_episode=0.0)
    assert np.isclose(out[30, 20], _TABLE_M - 0.5 * 0.1, atol=1e-5)  # the box is half as high


def test_wrist_cameras_use_the_wrist_terms():
    model = _quiet(wrist=CameraTerms(np.log(2.0), 0.0, 0.0, 0.0, 0.0))
    d = _scene()
    assert np.allclose(SimNoisyDepth(0, model).depth("left_wrist", None, d), 2 * d, rtol=1e-5)
    assert np.allclose(SimNoisyDepth(0, model).depth("top", None, d), d, rtol=1e-5)


def test_default_noise_pushes_the_top_view_away_and_flattens_it_like_the_estimator():
    """The fitted top-camera terms: about 2.8x too far, the table area flatter."""
    t = DEFAULT_NOISE.top
    assert 2.0 < np.exp(t.log_level_mean) < 4.0 and np.exp(t.log_relief_mean) < 1.0


def test_local_gain_makes_objects_stand_out_of_their_surroundings():
    d = _scene(120, 160)
    out = degrade_depth(
        d, _quiet(local_gain=3.0), np.random.default_rng(0), camera="top", log_level_episode=0.0
    )
    true_step = _TABLE_M - 0.8
    seen_step = float(np.median(out[:5, :]) - out[30, 20])
    assert seen_step > 1.5 * true_step


def test_estimated_source_reads_only_rgb_and_refuses_simulator_depth():
    est = _MeanEstimator()
    src = EstimatedDepth(est)
    rgb = np.full((4, 5, 3), 51, dtype=np.uint8)
    assert not src.needs_simulator_depth
    assert np.allclose(src.depth("top", rgb, None), 0.7)
    with pytest.raises(ValueError, match="no simulator depth"):
        src.depth("top", rgb, _scene())
    rec = src.record()
    assert rec["source"] == "estimated" and rec["revision"] == est.spec.revision


def test_estimated_source_refuses_a_relative_model():
    class _Relative(_MeanEstimator):
        spec = get_estimator_spec("da2-small")

    with pytest.raises(ValueError, match="metric"):
        EstimatedDepth(_Relative())


def test_unknown_source_lists_the_valid_ones():
    with pytest.raises(ValueError, match="sim_noisy"):
        build_depth_provider("lidar", task="handover", seed=0)


# --------------------------------------------------------------------------- #
# through AbcCodeEnv on the kinematic fake backend
# --------------------------------------------------------------------------- #
class _DepthFake(KinematicFakeBackend):
    """The kinematic fake with a depth render; ``fill`` replaces the ground-truth buffer."""

    fill: float = 0.9
    depth_requests: list[bool] = []

    def render(self, camera, depth=False):
        type(self).depth_requests.append(bool(depth))
        frame = super().render(camera, depth)
        if not depth:
            return frame
        h, w = frame.rgb.shape[:2]
        return dataclasses.replace(frame, depth=np.full((h, w), self.fill, np.float32))


def _depth_factory(*, task, seed, config, limits, options=None):
    fake = fake_backend_factory(task=task, seed=seed, config=config, limits=limits, options=options)
    fake.__class__ = _DepthFake
    return fake


def _env(source: str) -> AbcCodeEnv:
    return AbcCodeEnv(
        EnvConfig(
            backend_factory=_depth_factory,
            sandbox="inprocess",
            image_size=(60, 80),
            video_size=(60, 80),
            record_video=False,
            sdk_profile="minimal_depth",
            depth_source=source,
        )
    )


@pytest.fixture
def fake_estimator(monkeypatch):
    est = _MeanEstimator()
    monkeypatch.setattr("abc_rl.depth.sources.load_estimator", lambda name: est)
    return est


def test_env_records_the_depth_source_in_scene_config(fake_estimator):
    for source, expected in (
        ("sim", "sim"),
        ("sim_noisy", "sim_noisy"),
        ("estimated", "estimated"),
    ):
        env = _env(source)
        _, info = env.reset("handover", 0, EpisodeLimits(max_turns=2, max_physics_steps=2000))
        env.close()
        assert info["scene_config"]["depth_source"]["source"] == expected


def test_env_without_a_provider_profile_records_no_depth_source():
    env = AbcCodeEnv(EnvConfig(backend="fake", sandbox="inprocess", sdk_profile="minimal"))
    _, info = env.reset("handover", 0, EpisodeLimits(max_turns=2, max_physics_steps=2000))
    env.close()
    assert info["scene_config"]["depth_source"] == {"source": "none"}


def test_estimated_source_in_the_env_is_unchanged_by_the_ground_truth_buffer(fake_estimator):
    outputs = []
    for fill in (0.4, 99.0):
        _DepthFake.fill = fill
        _DepthFake.depth_requests = []
        env = _env("estimated")
        env.reset("handover", 0, EpisodeLimits(max_turns=3, max_physics_steps=2000))
        obs, *_ = env.step("d = robot.look('top', depth=True).depth\nprint(float(d.sum()))")
        env.close()
        outputs.append(obs.feedback)
        assert not any(_DepthFake.depth_requests)
    assert outputs[0] == outputs[1]
    assert "99" not in outputs[1]


def test_sim_source_in_the_env_reads_the_buffer():
    _DepthFake.fill = 0.625
    env = _env("sim")
    env.reset("handover", 0, EpisodeLimits(max_turns=3, max_physics_steps=2000))
    obs, *_ = env.step("print(float(robot.look('top', depth=True).depth.max()))")
    env.close()
    assert "0.625" in obs.feedback


def test_needs_simulator_depth_only_for_sim_sources():
    assert needs_simulator_depth(EnvConfig(sdk_profile="minimal_depth", depth_source="sim"))
    assert needs_simulator_depth(EnvConfig(sdk_profile="minimal_depth", depth_source="sim_noisy"))
    assert not needs_simulator_depth(
        EnvConfig(sdk_profile="minimal_depth", depth_source="estimated")
    )
    assert not needs_simulator_depth(EnvConfig(sdk_profile="minimal", depth_source="sim"))
