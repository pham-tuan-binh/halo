"""Rung tasks in the simulator: no-op, determinism, blind baselines, references (slow)."""

from __future__ import annotations

import pytest
from abc_rl.env import AbcCodeEnv, EnvConfig
from abc_rl.rung_policies import BLIND_CELLS, BlindPolicy, ReferencePolicy
from abc_rl.rung_scene import InstalledRung, RungUnavailable, rung_backend_factory
from abc_rl.tasks import RUNG_LADDERS, get_task, rung_task_name

pytestmark = pytest.mark.slow


def _env(**overrides) -> AbcCodeEnv:
    config = dict(
        sdk_profile="minimal",
        record_video=False,
        sandbox="inprocess",
        auto_views=(),
        backend_factory=rung_backend_factory,
    )
    return AbcCodeEnv(EnvConfig(**{**config, **overrides}))


def _first_available(env: AbcCodeEnv, task: str, seeds=range(12)) -> int:
    for seed in seeds:
        try:
            env.reset(task=task, seed=seed)
            return seed
        except Exception as e:  # RungUnavailable surfaces as InfrastructureError at reset
            if "RungUnavailable" not in str(e) and "No reachable" not in str(e):
                raise
    pytest.skip(f"no available seed for {task}")


@pytest.mark.parametrize("scene", sorted(RUNG_LADDERS))
def test_noop_scores_zero_on_every_rung(scene):
    env = _env()
    try:
        for rung in RUNG_LADDERS[scene]:
            task = rung_task_name(scene, rung)
            _first_available(env, task)
            _, reward, _, _, info = env.step("done()")
            assert info["final"]["settled_reward"] == 0.0, (task, info["final"])
            assert info["final"]["improvement"] == 0.0 and not info["final"]["settled_success"]
    finally:
        env.close()


def test_same_task_seed_and_preset_give_the_same_targets_and_instruction():
    env = _env(perturbation="mild")
    try:
        records = []
        for _ in range(2):
            obs, _ = env.reset(task="grab_from_clutter.reach", seed=3)
            records.append((obs.instruction, env.backend.rung.record()["targets"]))
        assert records[0] == records[1]
    finally:
        env.close()


def test_targets_vary_with_the_seed():
    env = _env()
    try:
        targets = set()
        for seed in range(6):
            try:
                env.reset(task="bottle_throw.reach_above", seed=seed)
            except Exception:
                continue
            targets.add(str(env.backend.rung.record()["designators"]))
        assert len(targets) >= 3
    finally:
        env.close()


@pytest.mark.parametrize("scene", ["handover", "grab_from_clutter", "bottle_throw"])
def test_blind_policies_score_low_on_every_rung(scene):
    """Mean objective of each blind policy stays under 0.2 on every rung (seeds 0-5)."""
    base = get_task(scene)
    env = AbcCodeEnv(EnvConfig(sdk_profile="minimal", record_video=False, sandbox="inprocess"))
    totals: dict[tuple[str, str], list[float]] = {}
    try:
        for seed in range(6):
            if seed in base.excluded_seeds:
                continue
            for kind in BLIND_CELLS:
                obs, _ = env.reset(task=scene, seed=seed)
                scorers = {}
                for rung in RUNG_LADDERS[scene]:
                    try:
                        spec = get_task(rung_task_name(scene, rung))
                        scorers[rung] = InstalledRung(spec, env.backend, seed)
                    except RungUnavailable:
                        continue
                    scorers[rung].evaluate()
                policy = BlindPolicy(kind)
                policy.reset(obs)
                while not env.episode_over:
                    code = policy.act(obs)
                    if code is None:
                        env.end_episode()
                        break
                    obs, *_ = env.step(code)
                for rung, scorer in scorers.items():
                    totals.setdefault((kind, rung), []).append(scorer.evaluate()["reward"])
    finally:
        env.close()
    means = {k: sum(v) / len(v) for k, v in totals.items()}
    assert max(means.values()) < 0.2, sorted(means.items(), key=lambda kv: -kv[1])[:3]


def test_full_reference_reaches_the_handover_object():
    env = _env(sdk_profile="full", enable_depth=True, sandbox="subprocess")
    policy = ReferencePolicy(profile="full")
    try:
        obs, _ = env.reset(task="handover.reach_above", seed=0)
        policy.reset(obs)
        info = {}
        while not env.episode_over:
            code = policy.act(obs)
            if code is None:
                break
            obs, _, _, _, info = env.step(code)
        assert info["final"]["settled_success"], info["final"]
    finally:
        env.close()


def test_minimal_reference_hovers_over_a_bottle_from_rgb_alone():
    env = _env(sandbox="subprocess")
    policy = ReferencePolicy(profile="minimal")
    try:
        obs, _ = env.reset(task="bottle_throw.reach_above", seed=0)
        policy.reset(obs)
        info = {}
        while not env.episode_over:
            code = policy.act(obs)
            if code is None:
                break
            obs, _, _, _, info = env.step(code)
        assert info["final"]["settled_success"], info["final"]
        assert info["final"]["turns"] == 3
    finally:
        env.close()
