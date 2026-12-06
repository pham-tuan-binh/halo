"""The ``minimal_v2`` system prompt: frozen text, its version recorded with every episode."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("halo.environments.registry", reason="Halo is not importable in this venv")

from abc_halo import prompts  # noqa: E402
from abc_halo.environment import (  # noqa: E402
    CONTEXT_FIELDS,
    ENVIRONMENT_TYPE,
    build_abc_code_environment,
)
from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402
from halo.environments.registry import build_environment, register_environment  # noqa: E402

_GOLDEN = Path(__file__).parent / "golden" / "system_prompt_minimal_v2.txt"
_GOLDEN_UNAIDED = Path(__file__).parent / "golden" / "system_prompt_minimal_v2_unaided.txt"
_SDK = "<sdk reference>"


def test_minimal_v2_system_prompt_is_frozen():
    text = prompts.system_prompt(_SDK, profile="minimal_v2", observation="image", max_images=3)
    assert text == _GOLDEN.read_text()
    assert prompts.prompt_version("minimal_v2") == "abc-halo-v2"


def test_minimal_v2_unaided_system_prompt_is_frozen_and_names_no_aid():
    text = prompts.system_prompt(
        _SDK, profile="minimal_v2_unaided", observation="image", max_images=3
    )
    assert text == _GOLDEN_UNAIDED.read_text()
    assert "marker_position" not in text and "by eye" in text
    assert prompts.prompt_version("minimal_v2_unaided") == "abc-halo-v2-unaided"


def test_other_profiles_keep_the_v1_prompt():
    for profile in ("minimal", "minimal_depth", "full"):
        text = prompts.system_prompt(_SDK, profile=profile, observation="image", max_images=2)
        assert "image coordinates (x, y)" not in text
        assert prompts.prompt_version(profile) == prompts.PROMPT_VERSION


def test_reset_records_the_prompt_version_of_the_row_profile(isolated_registry):
    register_environment(ENVIRONMENT_TYPE, build_abc_code_environment, override=True)
    config = EnvironmentConfig(
        environment_type=ENVIRONMENT_TYPE,
        environment_kwargs={"backend": "fake", "sandbox": "inprocess", "image_size": [60, 80]},
    )
    env = build_environment(ENVIRONMENT_TYPE, config.to_env_config())
    row = {"task": "handover", "seed": 0, "perturbation": "none", "sdk_profile": "minimal_v2"}
    ids, steps = env.reset(["handover task"], [{k: row[k] for k in CONTEXT_FIELDS if k in row}])
    try:
        trajectory = steps[0].trajectory
        assert trajectory.info["abc"]["prompt_version"] == "abc-halo-v2"
        assert trajectory.info["abc"]["sdk_profile"] == "minimal_v2"
        system = [m for m in trajectory.messages if m.role == "system"]
        assert system and "robot.reachable" in system[0].content
    finally:
        env.close()


@pytest.mark.parametrize("profile", ["minimal_v2", "minimal_v2_unaided"])
def test_hidden_turn_budget_removes_only_the_turn_sentences(profile):
    shown = prompts.system_prompt(_SDK, profile=profile, observation="image", max_images=3)
    hidden = prompts.system_prompt(
        _SDK, profile=profile, observation="image", max_images=3, show_turn_budget=False
    )
    assert "turns run out" in shown and "five cells" in shown
    assert "turns run out" not in hidden and "five cells" not in hidden
    assert "while turns remain" not in hidden and "Do not stop early." in hidden
    assert len(shown) - len(hidden) < 200
    assert prompts.prompt_version(profile, show_turn_budget=False).endswith("-noturns")


def test_hide_turns_keeps_the_motion_budget():
    fb = "ok\nbudget: turns 4/7 used (3 left); physics steps 10/100 used (90 left)"
    assert prompts.hide_turns(fb) == "ok\nbudget: physics steps 10/100 used (90 left)"
    assert prompts.budget_text(None, 90, 0.002).startswith("Motion budget remaining: 90")


def test_hidden_turn_budget_needs_a_v2_profile():
    with pytest.raises(ValueError, match="v2 profile"):
        prompts.system_prompt(
            _SDK, profile="minimal", observation="image", max_images=2, show_turn_budget=False
        )


def test_minimal_v3_unaided_system_prompt_is_frozen_and_adds_only_the_kinematics_step():
    v2 = prompts.system_prompt(
        _SDK, profile="minimal_v2_unaided", observation="image", max_images=3
    )
    v3 = prompts.system_prompt(
        _SDK, profile="minimal_v3_unaided", observation="image", max_images=3
    )
    assert (
        v3
        == (Path(__file__).parent / "golden" / "system_prompt_minimal_v3_unaided.txt").read_text()
    )
    assert prompts.prompt_version("minimal_v3_unaided") == "abc-halo-v3-unaided"
    assert "robot.ik" in v3 and "marker_position" not in v3
    step = next(line for line in v3.splitlines() if line.startswith("4. Plan with"))
    renumbered = (
        v3.replace(step + "\n", "").replace("5. Watch", "4. Watch").replace("6. Check", "5. Check")
    )
    assert renumbered == v2
    hidden = prompts.system_prompt(
        _SDK,
        profile="minimal_v3_unaided",
        observation="image",
        max_images=3,
        show_turn_budget=False,
    )
    assert "turns run out" not in hidden and "robot.ik" in hidden
