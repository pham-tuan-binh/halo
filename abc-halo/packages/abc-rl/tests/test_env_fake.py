"""Episode semantics, limits and failure taxonomy on the kinematic fake backend."""

from __future__ import annotations

import json
import multiprocessing as mp
import threading

import numpy as np
import pytest
from abc_harness.contract import EpisodeLimits, Observation
from abc_rl.env import EVALUATOR_KEYS, AbcCodeEnv, EnvConfig, EpisodeOverError, InfrastructureError
from abc_rl.env_fake import KinematicFakeBackend, fake_backend_factory, fake_handover_cells
from abc_rl.runner import EpisodeSummary, aggregate, run_episode


def _config(**kw) -> EnvConfig:
    base = dict(backend="fake", sandbox="inprocess", image_size=(60, 80), video_size=(60, 80))
    base.update(kw)
    return EnvConfig(**base)


def _keys(x, out: set[str]) -> set[str]:
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(k)
            _keys(v, out)
    elif isinstance(x, list):
        for v in x:
            _keys(v, out)
    return out


def _assert_no_evaluator_leak(obs: Observation) -> None:
    d = obs.to_dict()
    leaked = _keys(d, set()) & set(
        EVALUATOR_KEYS + ("reward", "success", "task_eval", "diagnostics")
    )
    assert not leaked, leaked
    text = json.dumps(d)
    for word in (
        "ever_success",
        "task_reward",
        "verdict",
        "held_by",
        "crossed_to_other_side",
        "start_side",
    ):
        assert word not in text


def _scene(seed: int = 0) -> dict:
    with AbcCodeEnv(_config()) as env:
        _, info = env.reset("handover", seed)
        return info["scene_config"]


def test_reset_returns_instruction_images_state_and_sdk():
    with AbcCodeEnv(_config(auto_views=("top", "left_wrist"))) as env:
        obs, info = env.reset("handover", 0)
        assert "handover" in obs.instruction.lower()
        assert [im.camera for im in obs.images] == ["top", "left_wrist"]
        assert obs.images[0].array.shape == (60, 80, 3)
        assert obs.sdk_description
        assert obs.turn == 0 and obs.cell_status is None
        assert info["scene_config"]["seed"] == 0 and "versions" in info
        _assert_no_evaluator_leak(obs)


def test_observations_never_contain_evaluator_output():
    with AbcCodeEnv(_config()) as env:
        obs, _ = env.reset("handover", 0)
        _assert_no_evaluator_leak(obs)
        for code in fake_handover_cells(env.scene_config):
            obs, reward, term, trunc, info = env.step(code)
            _assert_no_evaluator_leak(obs)
            assert "native" in info and "diagnostics" in info
        assert term and info["terminal_reason"] == "success"


def test_successful_handover_terminates_with_success_and_completed_verdict():
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 1)
        for code in fake_handover_cells(env.scene_config):
            obs, reward, term, trunc, info = env.step(code)
        assert term and not trunc
        assert reward == 1.0 and info["task_success"] is True
        assert info["diagnostics"]["handover_verdict"] == "completed"
        assert info["final"]["ever_success"] and info["final"]["settled_success"]


def test_deployment_mode_runs_past_success_until_done():
    """end_on_success=False: the success check does not end the episode; done() does."""
    with AbcCodeEnv(_config(end_on_success=False)) as env:
        env.reset("handover", 1)
        cells = fake_handover_cells(env.scene_config)
        succeeded = False
        for code in cells:
            obs, reward, term, trunc, info = env.step(code)
            succeeded = succeeded or info["task_success"]
            if succeeded and not info["cell"]["done_requested"]:
                assert not term and not trunc and info["terminal_reason"] is None
                _assert_no_evaluator_leak(obs)
        assert succeeded
        if not term:
            obs, reward, term, trunc, info = env.step("done('finished')")
        assert term and info["terminal_reason"] == "agent_done"
        assert info["final"]["ever_success"]


def test_dropped_handover_has_dropped_verdict():
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 2)
        for code in fake_handover_cells(env.scene_config, drop=True):
            obs, reward, term, trunc, info = env.step(code)
        assert info["terminal_reason"] == "agent_done"
        assert info["diagnostics"]["handover_verdict"] == "dropped_during_transfer"


def test_invalid_code_consumes_turn_and_continues():
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 0)
        obs, _, term, trunc, info = env.step("this is not python")
        assert obs.cell_status == "error" and not term and not trunc
        assert obs.turn == 1 and obs.turns_remaining == env.limits.max_turns - 1
        assert "error" in obs.feedback
        obs, *_ = env.step("1/0")
        assert obs.cell_status == "error" and "ZeroDivisionError" in obs.feedback


def test_unreachable_motion_reports_and_continues():
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 0)
        obs, _, term, trunc, info = env.step("robot.move(left=(5.0, 0.0, 0.1))")
        assert obs.cell_status == "unreachable" and not term and not trunc
        assert info["cell_physics_steps"] == 0


def test_physics_steps_before_a_later_error_are_recorded():
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 0)
        obs, _, _, _, info = env.step("robot.move(left=(0.3, 0.2, 0.2), duration=1.0)\n1/0")
        assert obs.cell_status == "error"
        assert info["cell_physics_steps"] > 0
        assert info["budgets"]["physics_steps_used"] == info["cell_physics_steps"]
        assert (
            obs.physics_steps_remaining == env.limits.max_physics_steps - info["cell_physics_steps"]
        )


def test_cells_without_motion_add_no_duplicate_contact_samples():
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 0)
        n_reset = len(env.contact_timeline())
        env.step("x = 1")
        env.step("y = 2")
        assert len(env.contact_timeline()) == n_reset


def test_turn_budget_truncates():
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 0, limits=EpisodeLimits(max_turns=2))
        _, _, term, trunc, _ = env.step("x = 1")
        assert not term and not trunc
        _, _, term, trunc, info = env.step("x = 2")
        assert trunc and not term and info["terminal_reason"] == "turn_budget"


def test_physics_budget_truncates():
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 0, limits=EpisodeLimits(max_physics_steps=300))
        obs, _, term, trunc, info = env.step("robot.wait(2.0)")
        assert trunc and info["terminal_reason"] == "physics_budget"
        assert obs.cell_status == "budget_exhausted"
        assert 0 < info["budgets"]["physics_steps_used"] <= 300


def test_done_terminates_with_agent_done():
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 0)
        _, _, term, trunc, info = env.step("done('giving up')")
        assert term and info["terminal_reason"] == "agent_done"


def test_step_after_end_raises():
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 0)
        env.step("done()")
        with pytest.raises(EpisodeOverError):
            env.step("x = 1")
    with pytest.raises(EpisodeOverError):
        AbcCodeEnv(_config()).step("x = 1")


class _CrashingBackend(KinematicFakeBackend):
    def execute(self, waypoints):
        raise RuntimeError("simulator exploded")


def _crashing_factory(*, task, seed, config, limits, options=None):
    return _CrashingBackend(task=task.name, seed=seed, image_size=config.image_size)


def test_backend_crash_is_infrastructure_failure():
    with AbcCodeEnv(_config(backend_factory=_crashing_factory)) as env:
        env.reset("handover", 0)
        with pytest.raises(InfrastructureError):
            env.step("robot.wait(0.5)")
        assert env.terminal_reason == "infrastructure_failure"
        with pytest.raises(EpisodeOverError):
            env.step("x = 1")


class _Cells:
    def __init__(self, cells, crash_at=None):
        self.name, self.cells, self.crash_at = "cells", list(cells), crash_at

    def reset(self, obs):
        self.i = 0

    def act(self, obs):
        if self.crash_at is not None and self.i == self.crash_at:
            raise ConnectionError("provider down")
        self.i += 1
        return self.cells[self.i - 1] if self.i <= len(self.cells) else None


def test_policy_exception_is_excluded_from_success_rate(tmp_path):
    env = AbcCodeEnv(_config())
    s_infra = run_episode(env, _Cells(["x=1"], crash_at=1), "handover", 0, out_dir=tmp_path / "a")
    assert s_infra.infrastructure_failure and s_infra.terminal_reason == "infrastructure_failure"
    s_ok = run_episode(
        AbcCodeEnv(_config()), _Cells(["done()"]), "handover", 0, out_dir=tmp_path / "b"
    )
    agg = aggregate([s_infra, s_ok])
    assert (
        agg["n_infrastructure_failures"] == 1 and agg["n_valid"] == 1 and agg["success_rate"] == 0.0
    )


def test_policy_returning_none_ends_as_agent_done(tmp_path):
    s = run_episode(AbcCodeEnv(_config()), _Cells([]), "handover", 0, out_dir=tmp_path / "r")
    assert s.terminal_reason == "agent_done" and s.turns == 0


def test_env_overrides_from_policy_are_applied(tmp_path):
    p = _Cells(["done()"])
    p.env_overrides = {"auto_views": ("top", "right_wrist")}
    env = AbcCodeEnv(_config())
    run_episode(env, p, "handover", 0, out_dir=tmp_path / "o")
    assert env.config.auto_views == ("top", "right_wrist")


def _outcome(seed: int, cells: list[str]) -> dict:
    with AbcCodeEnv(_config()) as env:
        obs, _ = env.reset("handover", seed)
        first = obs.images[0].array.copy()
        rewards, statuses = [], []
        for c in cells:
            obs, r, term, trunc, info = env.step(c)
            rewards.append(r)
            statuses.append(obs.cell_status)
            if term or trunc:
                break
        return {
            "first": first,
            "rewards": rewards,
            "statuses": statuses,
            "state": obs.robot_state.to_dict(),
            "verdict": info["diagnostics"].get("handover_verdict"),
        }


def test_concurrent_copies_in_threads_are_identical_and_isolated():
    cells = fake_handover_cells(_scene(3))
    results: dict[int, dict] = {}

    def run(i: int) -> None:
        # Copy 3 runs different cells; it must not influence the others.
        results[i] = _outcome(
            3, cells if i != 3 else ["robot.move(left=(0.3, 0.4, 0.3))", "done()"]
        )

    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ref = results[0]
    for i in (1, 2):
        assert np.array_equal(results[i]["first"], ref["first"])
        assert results[i]["rewards"] == ref["rewards"] and results[i]["state"] == ref["state"]
    assert ref["verdict"] == "completed"
    assert np.array_equal(results[3]["first"], ref["first"])
    assert results[3]["verdict"] != "completed"


def _proc_outcome(args):
    seed, cells = args
    r = _outcome(seed, cells)
    return r["rewards"], r["state"], r["verdict"], r["first"].tobytes()


def test_concurrent_copies_in_processes_are_identical():
    cells = fake_handover_cells(_scene(4))
    with mp.get_context("spawn").Pool(2) as pool:
        a, b = pool.map(_proc_outcome, [(4, cells), (4, cells)])
    assert a == b


def test_subprocess_sandbox_episode_runs():
    with AbcCodeEnv(_config(sandbox="subprocess")) as env:
        env.reset("handover", 0)
        obs, *_ = env.step("print('hello', robot.state().left.gripper)")
        assert obs.cell_status == "ok" and "hello" in obs.feedback


def test_bottle_task_reports_grasp_diagnostics():
    with AbcCodeEnv(_config()) as env:
        _, info = env.reset("bottle_placement", 0, options={"bottle_count": 3})
        assert len(info["scene_config"]["objects"]) == 3
        _, _, _, _, info = env.step("done()")
        g = info["diagnostics"]["grasp"]
        assert g["n_objects"] == 3 and g["n_in_bin"] == 0


def test_fake_factory_matches_protocol():
    from abc_harness.contract import RobotBackend
    from abc_rl.tasks import get_task

    b = fake_backend_factory(
        task=get_task("handover"), seed=0, config=_config(), limits=EpisodeLimits()
    )
    assert isinstance(b, RobotBackend)


def test_object_lost_at_reset_is_excluded_from_rates():
    base = dict(task="handover", policy="p", run_dir="", terminal_reason="success")
    lost = EpisodeSummary(
        run_id="a", seed=1, success=True, native_reward=1.0, object_lost_at_reset=True, **base
    )
    ok = EpisodeSummary(run_id="b", seed=0, success=False, native_reward=0.0, **base)
    agg = aggregate([lost, ok])
    assert agg["n_object_lost_at_reset"] == 1 and agg["n_valid"] == 1
    assert agg["success_rate"] == 0.0 and agg["mean_native_reward"] == 0.0


def test_summary_reads_lost_flag_from_scene_config(tmp_path):
    class _LostBackend(KinematicFakeBackend):
        def scene_config(self):
            return {**super().scene_config(), "object_lost_at_reset": True}

    env = AbcCodeEnv(_config(backend_factory=lambda **kw: _LostBackend(seed=kw["seed"])))
    s = run_episode(env, _Cells(["done()"]), "handover", 0, out_dir=tmp_path / "lost")
    assert s.object_lost_at_reset and aggregate([s])["n_valid"] == 0


class _CrashOnSecondMotion(KinematicFakeBackend):
    def execute(self, waypoints):
        self.calls = getattr(self, "calls", 0) + 1
        if self.calls == 2:
            raise RuntimeError("simulator diverged")
        return super().execute(waypoints)


def test_crashed_cell_counts_its_executed_motion_in_the_summary(tmp_path):
    env = AbcCodeEnv(_config(backend_factory=lambda **kw: _CrashOnSecondMotion(seed=kw["seed"])))
    cell = "robot.wait(0.5)\nrobot.wait(0.5)"
    s = run_episode(env, _Cells([cell]), "handover", 0, out_dir=tmp_path / "crash")
    assert s.infrastructure_failure and s.turns == 1 and s.physics_steps > 0
    doc = json.loads((tmp_path / "crash" / "episode.json").read_text())
    assert doc["turns"][-1]["physics_steps"] == s.physics_steps
    assert doc["turns"][-1]["sim_t"][1] > 0.0
    assert all("held_by" in o for o in doc["diagnostics"]["objects"].values())


def test_minimal_profile_reaches_the_session_and_strips_view_calibration():
    with AbcCodeEnv(_config(sdk_profile="minimal")) as env:
        obs, _ = env.reset("handover", 0)
        assert "The cameras are uncalibrated" in obs.sdk_description
        assert all("intrinsics" not in im.meta for im in obs.images)
        obs, *_ = env.step("print(robot.look('top').rgb.shape)")
        assert obs.cell_status == "ok"
        obs, *_ = env.step("robot.look('top').intrinsics")
        assert obs.cell_status == "error" and "AttributeError" in obs.feedback
