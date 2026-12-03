"""abc_rl.resets: generated states are deterministic, valid and restore through an episode
(ABC-Sim, slow)."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from abc_harness.contract import ArmTarget, Pose, Waypoint  # noqa: E402
from abc_harness.geometry import top_down  # noqa: E402
from abc_rl.backend.snapshot import SimSnapshot, SnapshotMismatch, restore_state  # noqa: E402
from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: E402
from abc_rl.resets.episode import ResetState  # noqa: E402
from abc_rl.resets.generate import Rejection, ResetGenerator  # noqa: E402

pytestmark = pytest.mark.slow

TASK, SEED, PRESET = "handover", 2, "mild"


@pytest.fixture(scope="module")
def states():
    with ResetGenerator(TASK, SEED, PRESET) as g:
        out = {t: g.generate(t, i) for t, i in (("near_goal", 1), ("stable_grasp", 0))}
    for state in out.values():
        assert isinstance(state, ResetState), state
    return out


def _env(preset=PRESET):
    return AbcCodeEnv(EnvConfig(sandbox="inprocess", perturbation=preset, record_video=False))


def test_generation_is_deterministic(states):
    with ResetGenerator(TASK, SEED, PRESET) as g:
        again = g.generate("near_goal", 1)
    assert isinstance(again, ResetState)
    assert again.state == states["near_goal"].state
    assert again.params == states["near_goal"].params


def test_kept_states_are_not_solved_and_a_noop_does_not_solve_them(states):
    for state in states.values():
        assert not state.noop_success
        assert state.native_reward < 1.0
    # stable_grasp keeps only states that a bare release does not finish
    assert not states["stable_grasp"].release_success


def test_episode_restores_the_state_under_its_perturbation(states):
    state = states["stable_grasp"]
    wp = Waypoint(left=ArmTarget(Pose((0.30, 0.0, 0.15), top_down(0.0)), None))
    with ResetGenerator(TASK, SEED, PRESET) as g:
        restore_state(g.backend, SimSnapshot.from_b64(state.state), episode_start=True)
        g.backend.execute([wp])
        expected = g.backend.sim.data.qpos.copy()
    with _env() as env:
        obs, info = env.reset(TASK, SEED, options={"reset": state.to_dict()})
        assert obs.instruction.endswith("Start: " + state.situation)
        assert info["scene_config"]["reset"]["type"] == "stable_grasp"
        assert "state" not in info["scene_config"]["reset"]
        assert info["reset_reward"] == pytest.approx(state.native_reward)
        assert env.budgets()["physics_steps_used"] == 0
        env.backend.execute([wp])
        assert np.array_equal(env.backend.sim.data.qpos, expected)


def test_done_at_once_scores_nothing(states):
    for state in states.values():
        with _env() as env:
            env.reset(TASK, SEED, options={"reset": state.to_dict()})
            _, _, terminated, _, info = env.step("done()")
            assert terminated
            assert not info["final"]["settled_success"]
            assert info["final"]["improvement"] == pytest.approx(0.0, abs=0.02)


def test_wrong_scene_is_refused(states):
    with _env("none") as env, pytest.raises(Exception, match="scene") as err:
        env.reset(TASK, SEED, options={"reset": states["near_goal"].to_dict()})
    assert isinstance(err.value.__cause__, SnapshotMismatch)
    with _env() as env, pytest.raises(Exception, match="seed"):
        env.reset(TASK, SEED + 1, options={"reset": states["near_goal"].to_dict()})


def test_unusable_scene_rejects_every_type():
    with ResetGenerator(TASK, 1, PRESET) as g:  # seed 1 launches its object at reset
        r = g.generate("reaching", 0)
    assert isinstance(r, Rejection)
    assert r.reasons == {"object_lost_at_reset": 1}
