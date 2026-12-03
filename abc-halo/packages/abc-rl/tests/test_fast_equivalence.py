"""Optimized backend paths give the same episodes as the reference paths (ABC-Sim, slow)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from abc_harness.contract import ArmTarget, Pose, Waypoint  # noqa: E402
from abc_rl import fast  # noqa: E402
from abc_rl.backend import AbcBackend, top_down_quat  # noqa: E402
from abc_rl.backend.cameras import CameraRig  # noqa: E402

pytestmark = pytest.mark.slow

INHAND = "inhand_transfer_item_to_other_side"
# spell_* randomizes qpos only, so a reset keeps the same MjModel object.
IN_PLACE = "spell_cat"
_BENCH = Path(__file__).resolve().parents[3] / "benchmarks" / "bench_sim.py"


@pytest.fixture(autouse=True)
def _profile():
    fast.configure("default")
    yield
    fast.pool.clear()
    fast.configure("default")


def _assert_same_image(got: np.ndarray, want: np.ndarray) -> None:
    """Equal pixels, up to the noise of hardware GL.

    Software GL (llvmpipe) renders bit-identically; a GPU driver may not: two
    mujoco.Renderer instances on one AMD iGPU differed in 269 of 307,200 pixels.
    """
    if np.array_equal(got, want):
        return
    diff = np.abs(got.astype(np.int16) - want.astype(np.int16))
    differing = float(diff.reshape(diff.shape[0], diff.shape[1], -1).any(axis=-1).mean())
    assert differing < 0.005 and float(diff.mean()) < 0.05, (differing, float(diff.mean()))


def _rss_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024.0
    raise RuntimeError("VmRSS not found")


def _record(task: str, seed: int) -> dict:
    """Scene, top camera, a short two-arm motion, and the native score, as hashes and values."""
    b = AbcBackend(task, seed)
    try:
        top = b.render("top").rgb
        q = top_down_quat(0.0)
        r = b.execute(
            [
                Waypoint(
                    left=ArmTarget(Pose((0.35, 0.2, 0.06), q), 0.0),
                    right=ArmTarget(Pose((0.35, -0.2, 0.06), q), 0.0),
                )
            ]
        )
        d = b.sim.data
        return {
            "reused": b.env_reused,
            "initial_state_hash": b.scene_config()["initial_state_hash"],
            "instruction": b.instruction,
            "status": r.status,
            "steps": r.physics_steps,
            "qpos": hashlib.sha256(np.asarray(d.qpos).tobytes()).hexdigest(),
            "qvel": hashlib.sha256(np.asarray(d.qvel).tobytes()).hexdigest(),
            "evaluate": b.evaluate(),
            "top_rgb": top,
            "top_rgb_after": b.render("top").rgb,
        }
    finally:
        b.close()


def _reference_rgb(model, data, camera, size_hw):
    r = mujoco.Renderer(model, height=size_hw[0], width=size_hw[1])
    try:
        r.update_scene(data, camera=camera)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(data, camera=camera)
        depth = r.render().copy()
    finally:
        r.close()
    return rgb, depth


@pytest.mark.parametrize("camera", ["top", "left_wrist"])
def test_shared_render_context_gives_the_pixels_of_mujoco_renderer(camera):
    b = AbcBackend(INHAND, 0, enable_depth=True)
    try:
        frame = b.render(camera, depth=True)
        m, d = b.sim.model, b.sim.data
        rgb, depth = _reference_rgb(m, d, {"top": "top", "left_wrist": "left"}[camera], (480, 640))
        _assert_same_image(frame.rgb, rgb)
        np.testing.assert_allclose(frame.depth, depth, rtol=0, atol=1e-6)
        small = CameraRig(m, (240, 320), b.world_from_W())
        try:
            f_small = small.render(d, "top", depth=True, time_s=0.0)
        finally:
            small.close()
        rgb_s, depth_s = _reference_rgb(m, d, "top", (240, 320))
        _assert_same_image(f_small.rgb, rgb_s)
        np.testing.assert_allclose(f_small.depth, depth_s, rtol=0, atol=1e-6)
        # The scene's offscreen settings are restored after the context is built.
        assert (m.vis.global_.offwidth, m.vis.global_.offheight) == (1920, 1080)
    finally:
        b.close()


@pytest.mark.parametrize(
    ("profile", "max_mean_abs"),
    [("render_lite", 2.0), ("render_no_shadows", 12.0)],  # measured 0.29 and 5.8 / 255 on seed 0
)
def test_render_profiles_change_rgb_little_and_never_depth_or_model(profile, max_mean_abs):
    fast.configure(profile)
    b = AbcBackend(INHAND, 0, enable_depth=True)
    try:
        frame = b.render("top", depth=True)
        m, d = b.sim.model, b.sim.data
        assert (m.vis.quality.shadowsize, m.vis.quality.offsamples) == (8192, 16)
        rgb, depth = _reference_rgb(m, d, "top", (480, 640))
        mean_abs = float(np.abs(frame.rgb.astype(int) - rgb.astype(int)).mean())
        assert 0.0 < mean_abs < max_mean_abs
        np.testing.assert_allclose(frame.depth, depth, rtol=0, atol=1e-6)
    finally:
        b.close()


@pytest.mark.parametrize("task", [INHAND, IN_PLACE])
def test_reused_simulator_gives_the_episode_of_a_fresh_one(task):
    fast.configure("isolated")
    fresh = {seed: _record(task, seed) for seed in (2, 5)}
    assert not any(r["reused"] for r in fresh.values())
    fast.configure("default")
    reused = [(seed, _record(task, seed)) for seed in (5, 2, 2, 5)]
    assert [r["reused"] for _, r in reused] == [False, True, True, True]
    images = ("top_rgb", "top_rgb_after")
    for seed, rec in reused:
        skip = ("reused", *images)
        assert {k: v for k, v in rec.items() if k not in skip} == {
            k: v for k, v in fresh[seed].items() if k not in skip
        }
        for key in images:
            _assert_same_image(rec[key], fresh[seed][key])


def test_model_edited_during_an_episode_is_not_carried_into_the_next():
    b = AbcBackend(IN_PLACE, 0)
    baseline = b.sim.model.geom_rgba.copy()
    b.sim.model.geom_rgba[:, :3] = 0.5  # a perturbation that the next reset would not undo
    b.close()
    b = AbcBackend(IN_PLACE, 0)
    try:
        assert not b.env_reused
        assert np.array_equal(b.sim.model.geom_rgba, baseline)
    finally:
        b.close()


def test_model_edit_on_a_model_swapping_task_still_allows_reuse():
    b = AbcBackend(INHAND, 0)
    b.sim.model.geom_rgba[:, :3] = 0.5
    b.close()
    b = AbcBackend(INHAND, 0)
    try:
        assert b.env_reused  # the reset compiled a new model, so the edit is gone
        assert not np.all(b.sim.model.geom_rgba[:, :3] == 0.5)
    finally:
        b.close()


def test_repeated_episodes_do_not_grow_resident_memory():
    rss = []
    for seed in range(8):
        b = AbcBackend(INHAND, seed % 2, enable_depth=True)
        b.render("top", depth=True)
        b.render_external(size=(360, 480))
        b.close()
        rss.append(_rss_mb())
    # Warm caches settle within two episodes; afterwards memory stays flat.
    assert max(rss[2:]) - rss[2] < 150, rss


def test_benchmark_worker_reports_every_measurement():
    cmd = [
        sys.executable,
        str(_BENCH),
        "_task",
        "--task",
        INHAND,
        "--cycles",
        "1",
        "--renders",
        "1",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    row = json.loads(p.stdout.strip().splitlines()[-1])
    for key in (
        "construct_first_s",
        "steps_per_s",
        "render_top_640_rgb_ms",
        "peak_mb",
        "rss_cycles_mb",
    ):
        assert row[key], key
    assert row["steps_per_s"] > 1000
