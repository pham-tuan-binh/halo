"""AbcCodeEnvironment through Halo's environment interface (registry, reset, step, grade, release)."""

from __future__ import annotations

import base64
import io
import re

import pytest

pytest.importorskip("halo.environments.registry", reason="Halo is not importable in this venv")

from abc_halo.environment import (  # noqa: E402
    CONTEXT_FIELDS,
    ENVIRONMENT_TYPE,
    AbcCodeEnvironment,
    build_abc_code_environment,
)
from abc_harness.contract import Observation  # noqa: E402
from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402
from halo.environments.episodes.episode_keys import (  # noqa: E402
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    EPISODE_SLICES_KEY,
)
from halo.environments.registry import build_environment, register_environment  # noqa: E402

FAKE = {"backend": "fake", "sandbox": "inprocess", "image_size": [60, 80]}


def _env(max_turns: int | None = None, **kwargs) -> AbcCodeEnvironment:
    register_environment(ENVIRONMENT_TYPE, build_abc_code_environment, override=True)
    config = EnvironmentConfig(
        environment_type=ENVIRONMENT_TYPE,
        max_turns=max_turns,
        environment_kwargs={**FAKE, **kwargs},
    )
    return build_environment(ENVIRONMENT_TYPE, config.to_env_config())


def _row(task: str = "handover", seed: int = 0, **extra) -> dict:
    return {
        "prompt": f"{task} task",
        "task": task,
        "seed": seed,
        "perturbation": "none",
        "sdk_profile": "minimal",
        **extra,
    }


def _context(row: dict) -> dict:
    return {k: row[k] for k in CONTEXT_FIELDS if k in row}


def _reset(env: AbcCodeEnvironment, row: dict | None = None):
    row = row or _row()
    ids, steps = env.reset([row["prompt"]], [_context(row)])
    return ids[0], steps[0]


def _reply(code: str) -> str:
    return f"Plan: run one cell.\n```python\n{code}\n```"


def _step(env, eid, text, **ctx):
    return env.step([eid], [text], [ctx])[0]


def test_registry_builds_the_environment(isolated_registry):
    env = _env()
    assert (
        isinstance(env, AbcCodeEnvironment)
        and env.max_turns == AbcCodeEnvironment.DEFAULT_MAX_TURNS
    )


def test_unknown_environment_option_is_refused(isolated_registry):
    with pytest.raises(TypeError, match="unexpected environment option"):
        _env(camera_jitter=1)


def test_reset_from_a_dataset_row_opens_with_system_and_task_turns(isolated_registry):
    env = _env()
    eid, step = _reset(env)
    system, user = step.observation
    assert system["role"] == "system" and "The cameras are uncalibrated" in system["content"]
    assert "pixel_to_world" not in system["content"]
    assert user["role"] == "user" and user["content"].startswith("# Task\nBimanual handover")
    assert "Turns remaining: 12" in user["content"]
    assert step.trajectory.info[EPISODE_SLICES_KEY] == {
        "task": "handover",
        "family": "handover",
        "rung": "full",
    }
    env.cleanup([eid])


def test_reset_without_task_and_seed_names_the_context_fields(isolated_registry):
    env = _env()
    with pytest.raises(ValueError, match="context_fields"):
        env.reset(["x"], [{"task": "handover"}])
    assert not env._abc_episodes


def test_reset_failure_releases_the_episode(isolated_registry):
    env = _env()
    with pytest.raises(ValueError, match="Expected task in"):
        _reset(env, _row(task="juggle"))
    assert not env._abc_episodes


def test_a_python_block_runs_as_one_cell_and_returns_feedback(isolated_registry):
    env = _env()
    eid, _ = _reset(env)
    step = _step(env, eid, _reply("print('hello', robot.look('top').rgb.shape)"))
    assert not step.done
    roles = [m["role"] for m in step.observation]
    assert roles == ["system", "user", "assistant", "user"]
    feedback = step.observation[-1]["content"]
    assert "Cell 1 status: ok" in feedback and "hello (60, 80, 3)" in feedback
    assert "# Robot state" in feedback and "Turns remaining: 11" in feedback
    env.cleanup([eid])


def test_minimal_profile_hides_calibration_from_cells(isolated_registry):
    env = _env()
    eid, _ = _reset(env)
    feedback = _step(env, eid, _reply("robot.look('top').intrinsics")).observation[-1]["content"]
    assert "status: error" in feedback and "AttributeError" in feedback
    env.cleanup([eid])


def test_reply_without_code_costs_a_turn_and_says_why(isolated_registry):
    env = _env()
    eid, _ = _reset(env)
    step = _step(env, eid, "I will think about it.")
    assert not step.done and "no ```python block" in step.observation[-1]["content"]
    assert step.trajectory.num_turns == 1
    env.cleanup([eid])


def test_cut_and_empty_turns_are_nudged_not_executed(isolated_registry):
    env = _env()
    eid, _ = _reset(env)
    step = _step(env, eid, "```python\nrobot.move(left=(0.3,", finish_reason="length")
    assert "cut off" in step.observation[-1]["content"]
    step = _step(env, eid, "   ")
    assert "empty" in step.observation[-1]["content"]
    assert env._abc_episodes[step.trajectory.info["abc_episode"]].cell_statuses["ok"] == 0
    env.cleanup([eid])


def test_done_on_a_noop_grades_zero_and_logs_outcome_metrics(isolated_registry):
    env = _env()
    eid, _ = _reset(env)
    step = _step(env, eid, _reply("done('nothing')"))
    trajectory = step.trajectory
    assert step.done and not trajectory.episode_invalid
    assert trajectory.total_reward == pytest.approx(0.0)
    metrics = env.rollout_metrics(trajectory)
    assert metrics["outcome/success"] == 0.0 and metrics["outcome/improvement"] == 0.0
    assert metrics["episode/cells"] == 1.0 and metrics["episode/cells_ok"] == 1.0
    assert metrics["episode/invalid"] == 0.0 and "outcome/handover_completed" in metrics
    env.cleanup([eid])


def test_scripted_fake_handover_grades_one(isolated_registry):
    from abc_rl.env_fake import fake_handover_cells

    env = _env()
    eid, _ = _reset(env, _row(seed=4))
    episode = env._abc_episodes[env._trajectories[eid].info["abc_episode"]]
    step = None
    for cell in fake_handover_cells(episode.env.scene_config):
        step = _step(env, eid, _reply(cell))
        if step.done:
            break
    assert step.done and step.trajectory.total_reward == pytest.approx(1.0)
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/success"] == 1.0 and metrics["outcome/solve_rate"] == 1.0
    env.cleanup([eid])


def test_simulator_crash_marks_the_episode_invalid_not_zero(isolated_registry, monkeypatch):
    from abc_rl.env import AbcCodeEnv, InfrastructureError

    env = _env()
    eid, _ = _reset(env)

    def crash(self, code):
        raise InfrastructureError("MuJoCo exploded")

    monkeypatch.setattr(AbcCodeEnv, "step", crash)
    step = _step(env, eid, _reply("robot.wait(0.1)"))
    trajectory = step.trajectory
    assert step.done and trajectory.info[EPISODE_INVALID_KEY] is True
    assert "MuJoCo exploded" in trajectory.info[EPISODE_INVALID_REASON_KEY]
    assert env.rollout_metrics(trajectory)["episode/invalid"] == 1.0
    env.cleanup([eid])
    assert not env._abc_episodes


def test_cleanup_closes_the_simulator_and_sandbox(isolated_registry):
    env = _env(sandbox="subprocess")
    eid, _ = _reset(env)
    episode = env._abc_episodes[env._trajectories[eid].info["abc_episode"]]
    session = episode.env._session
    assert session is not None and not session._closed
    env.cleanup([eid])
    assert session._closed and episode.env.backend is None
    assert not env._abc_episodes and episode.executor._shutdown


def test_turn_budget_settles_and_grades_the_episode(isolated_registry):
    env = _env(max_turns=2)
    eid, _ = _reset(env)
    _step(env, eid, _reply("robot.wait(0.1)"))
    step = _step(env, eid, _reply("robot.wait(0.1)"))
    assert step.done and step.truncated and not step.trajectory.episode_invalid
    assert env.rollout_metrics(step.trajectory)["episode/cells"] == 2.0
    env.cleanup([eid])


@pytest.mark.parametrize("task", ["handover", "bottle_placement"])
def test_each_episode_is_sliced_by_task(isolated_registry, task):
    env = _env()
    eid, step = _reset(env, _row(task=task))
    assert step.trajectory.info[EPISODE_SLICES_KEY]["task"] == task
    env.cleanup([eid])


def _png_size(url: str) -> tuple[int, int]:
    from PIL import Image

    assert url.startswith("data:image/png;base64,")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size


def test_text_mode_observations_are_plain_strings(isolated_registry):
    env = _env(observation="text")
    eid, step = _reset(env)
    assert isinstance(step.observation[-1]["content"], str)
    step = _step(env, eid, _reply("show(robot.look('top'))"))
    assert isinstance(step.observation[-1]["content"], str)
    env.cleanup([eid])


def test_image_mode_attaches_sized_png_parts(isolated_registry):
    env = _env(observation="image")
    eid, step = _reset(env)
    content = step.observation[-1]["content"]
    images = [p for p in content if p["type"] == "image_url"]
    assert content[0]["type"] == "text" and len(images) == 1
    assert _png_size(images[0]["image_url"]["url"]) == (80, 60)
    step = _step(env, eid, _reply("show(robot.look('left_wrist'), 'wrist')"))
    parts = step.observation[-1]["content"]
    assert [p["text"] for p in parts if p["type"] == "text"][
        1
    ] == "[image: camera left_wrist, wrist]"
    env.cleanup([eid])


def test_image_mode_replaces_a_sliver_image_with_a_note(isolated_registry):
    env = _env(observation="image")
    eid, _ = _reset(env)
    step = _step(env, eid, _reply("show(robot.look('top').rgb[:3], 'rows')"))
    parts = step.observation[-1]["content"]
    texts = [p["text"] for p in parts if p["type"] == "text"]
    assert (
        "[image: camera image, rows: not shown, 80x3 px; show() images at least 32 px on each side]"
        in texts
    )
    assert [_png_size(p["image_url"]["url"]) for p in parts if p["type"] == "image_url"] == [
        (80, 60)
    ]
    env.cleanup([eid])


def test_image_history_keeps_only_the_latest_frames(isolated_registry):
    env = _env(observation="image", image_history_turns=1)
    assert env.rewrites_history_in_view
    eid, _ = _reset(env)
    step = _step(env, eid, _reply("robot.wait(0.1)"))
    users = [m for m in step.observation if m["role"] == "user"]
    first, last = users[0]["content"], users[-1]["content"]
    assert not any(p["type"] == "image_url" for p in first)
    assert "(image omitted from older turns)" in [p.get("text") for p in first]
    assert any(p["type"] == "image_url" for p in last)
    env.cleanup([eid])


# --------------------------------------------------------------------------- simulator
def _observation(text: str, sdk: str) -> Observation:
    """What ``ScriptedPolicy`` reads, recovered from the environment's user turn."""
    status = re.search(r"Cell \d+ status: (\w+)", text)
    turns = re.search(r"Turns remaining: (\d+)", text)
    steps = re.search(r"Motion budget remaining: (\d+)", text)
    return Observation(
        instruction="",
        turn=0,
        feedback=text,
        images=[],
        robot_state=None,
        turns_remaining=int(turns.group(1)),
        physics_steps_remaining=int(steps.group(1)),
        sdk_description=sdk,
        cell_status=status.group(1) if status else None,
    )


@pytest.mark.slow
def test_scripted_handover_seed5_grades_one_through_halo(isolated_registry):
    from abc_rl.policies.scripted.handover import HandoverPolicy

    env = _env(backend="abc", sandbox="subprocess", image_size=[480, 640], enable_depth=True)
    row = _row(seed=5, sdk_profile="full")
    eid, step = _reset(env, row)
    sdk = step.observation[0]["content"]
    policy = HandoverPolicy()
    policy.reset(_observation(step.observation[-1]["content"], sdk))
    while not step.done:
        code = policy.act(_observation(step.observation[-1]["content"], sdk))
        step = _step(env, eid, _reply(code if code is not None else "done()"))
    metrics = env.rollout_metrics(step.trajectory)
    env.cleanup([eid])
    assert step.trajectory.total_reward == pytest.approx(1.0)
    assert metrics["outcome/success"] == 1.0 and metrics["outcome/handover_completed"] == 1.0


# --------------------------------------------------------------------------- contract v3
_TURN_TEXT = re.compile(
    r"turns? remaining|turns \d+/\d+|last turn|turns run out|turns are few|five cells|"
    r"turns remain|turn budget",
    re.IGNORECASE,
)


def _texts(messages) -> str:
    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            out.append(content)
        else:
            out += [p.get("text", "") for p in content if p["type"] == "text"]
    return "\n".join(out)


def test_contract_v3_never_tells_the_model_a_turn_count_and_still_caps_turns(isolated_registry):
    env = _env(
        max_turns=3,
        observation="image",
        image_history_turns="all",
        show_turn_budget=False,
    )
    assert not env.rewrites_history_in_view
    eid, step = _reset(env, _row(sdk_profile="minimal_v2_unaided"))
    seen = [step.observation]
    for _ in range(3):
        step = _step(env, eid, _reply("robot.wait(0.1)"))
        seen.append(step.observation)
    assert step.done and step.truncated  # the cap is enforced silently
    text = "\n".join(_texts(obs) for obs in seen)
    assert not _TURN_TEXT.search(text), _TURN_TEXT.search(text).group(0)
    assert "Motion budget remaining" in text and "physics steps" in text
    assert step.trajectory.info["abc"]["prompt_version"] == "abc-halo-v2-unaided-noturns"
    env.cleanup([eid])


def test_contract_v3_keeps_every_turns_images(isolated_registry):
    env = _env(observation="image", image_history_turns="all", show_turn_budget=False)
    eid, _ = _reset(env, _row(sdk_profile="minimal_v2_unaided"))
    for _ in range(3):
        step = _step(env, eid, _reply("robot.wait(0.1)"))
    users = [m for m in step.observation if m["role"] == "user"]
    assert len(users) == 4
    assert all(any(p["type"] == "image_url" for p in u["content"]) for u in users)
    assert "(image omitted from older turns)" not in _texts(step.observation)
    env.cleanup([eid])


def test_contract_v2_still_shows_the_turn_budget(isolated_registry):
    env = _env(max_turns=3, observation="image")
    eid, step = _reset(env, _row(sdk_profile="minimal_v2_unaided"))
    assert "Turns remaining: 3" in _texts(step.observation)
    step = _step(env, eid, _reply("robot.wait(0.1)"))
    assert "budget: turns 1/3 used" in _texts(step.observation)
    env.cleanup([eid])


def test_image_history_accepts_only_a_positive_count_or_all(isolated_registry):
    for bad in (0, "some"):
        with pytest.raises(ValueError, match="image_history_turns"):
            _env(observation="image", image_history_turns=bad)
