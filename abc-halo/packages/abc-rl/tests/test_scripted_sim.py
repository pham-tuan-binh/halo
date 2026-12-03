"""Scripted controllers on the real ABC-Sim backend (slow)."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import pytest  # noqa: E402
from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: E402
from abc_rl.runner import make_policy, run_episode  # noqa: E402

pytestmark = pytest.mark.slow


def _run(tmp_path, task: str, spec: str, seed: int):
    env = AbcCodeEnv(EnvConfig(sandbox="inprocess", record_video=False))
    try:
        return run_episode(
            env, make_policy(spec), task, seed, out_dir=tmp_path / spec.replace(":", "_")
        )
    finally:
        env.close()


def test_handover_seed5_completes_a_mid_air_transfer(tmp_path) -> None:
    s = _run(tmp_path, "handover", "scripted:handover", 5)
    assert s.terminal_reason == "success"
    assert s.handover_verdict == "completed"


def test_handover_drop_fails_with_a_distinguishable_verdict(tmp_path) -> None:
    ok = _run(tmp_path, "handover", "scripted:handover", 5)
    drop = _run(tmp_path, "handover", "scripted:handover_drop", 5)
    assert drop.terminal_reason != "success"
    assert drop.handover_verdict == "dropped_during_transfer"
    assert drop.native_reward < ok.native_reward


def test_bottle_place_puts_at_least_one_bottle_in_the_bin(tmp_path) -> None:
    s = _run(tmp_path, "bottle_placement", "scripted:bottle_place", 0)
    # Reward is the fraction of bottles in the bin (6 bottles on seed 0).
    assert s.native_reward >= 1 / 6 - 1e-6
