"""Task catalogue: tiers, instructions, aliases; every task resets, steps and scores a no-op as 0."""

from __future__ import annotations

import multiprocessing as mp
import re

import pytest
from abc_rl.env import normalized_improvement
from abc_rl.tasks import EXCLUDED, TASKS, get_task, tasks_in


def test_core_set_is_the_survey_recommendation():
    assert {t.abc_task for t in tasks_in("core")} == {
        "put_plastic_bottles_in_bin",
        "throw_plastic_bottles_in_bin",
        "inhand_transfer_item_to_other_side",
        "grab_specific_object_from_clutter",
        "put_relative",
        *(f"spell_{w}" for w in ("cat", "dog", "fish", "abc", "yam")),
    }


def test_held_out_families_never_appear_in_training_tiers():
    heldout = {t.family for t in tasks_in("heldout")} - {"spell"}
    assert heldout == {"lego_sorting", "dish_rack"}
    assert not heldout & {t.family for t in tasks_in("core", "stretch")}
    held_words = {t.name for t in tasks_in("heldout") if t.family == "spell"}
    assert held_words == {"spell_bair", "spell_xdof", "spell_agi"}


def test_lookup_accepts_abc_names_and_explains_exclusions():
    assert get_task("inhand_transfer_item_to_other_side").name == "handover"
    with pytest.raises(ValueError, match="no-op succeeds"):
        get_task("ball_tray_balancing")
    with pytest.raises(ValueError, match="Expected task in"):
        get_task("juggle")
    assert not {e.abc_task for e in EXCLUDED} & {t.abc_task for t in TASKS.values()}


@pytest.mark.parametrize("name", sorted(TASKS))
def test_instructions_carry_no_coordinates(name):
    text = get_task(name).instruction
    assert not re.search(r"\d+\.\d+", text), "decimal numbers read as coordinates"
    assert "done()" in text


def test_sampled_prompts_are_filled_in():
    spec = get_task("grab_from_clutter")
    text = spec.render_instruction("grab the yogurt and place it in the box")
    assert "Task: grab the yogurt and place it in the box." in text and "{" not in text
    with pytest.raises(ValueError, match="needs the scene's prompt"):
        spec.render_instruction("")
    assert get_task("handover").render_instruction(None) == get_task("handover").instruction


@pytest.mark.parametrize(
    ("final", "reset", "expected"),
    [
        (1.0, 0.6, 1.0),
        (0.8, 0.6, 0.5),
        (0.6, 0.6, 0.0),
        (0.3, 0.6, 0.0),
        (0.5, 0.0, 0.5),
        (1.0, 1.0, 0.0),
    ],
)
def test_improvement_is_clipped_share_of_headroom(final, reset, expected):
    assert normalized_improvement(final, reset) == pytest.approx(expected)


# --------------------------------------------------------------------------- simulator
def _noop_episode(task: str) -> dict:
    from abc_rl.env import AbcCodeEnv, EnvConfig

    config = EnvConfig(
        sandbox="inprocess", image_size=(120, 160), auto_views=(), record_video=False
    )
    with AbcCodeEnv(config) as env:
        obs, info = env.reset(task, 0)
        obs, reward, terminated, truncated, step_info = env.step("robot.wait(0.5)\nprint('ok')")
        assert obs.cell_status == "ok" and not (terminated or truncated), obs.feedback
        _, _, terminated, _, end_info = env.step("done()")
        return {
            "instruction": obs.instruction,
            "reset_reward": info["reset_reward"],
            "terminated": terminated,
            "final": end_info["final"],
        }


def _in_child(task: str) -> dict:
    # One scene per process: peak memory goes back to the OS between scenes.
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        return pool.apply(_noop_episode, (task,))


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(TASKS))
def test_every_task_resets_steps_and_scores_a_noop_as_zero(name):
    out = _in_child(name)
    assert out["terminated"] and "{abc_prompt}" not in out["instruction"]
    assert out["final"]["improvement"] <= 0.05, out["final"]


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="AbcBackend calls make_env(task=spec.env_task); 'blocks' resolves to no spell evaluator "
    "(fix requested from the backend owner on the Board)",
)
@pytest.mark.parametrize("name", ["spell_cat", "spell_fish"])
def test_spell_reset_baseline_is_measured(name):
    # Every letter block lies face up at reset, so the native spell evaluator pays 0.57-0.6.
    assert _in_child(name)["reset_reward"] > 0.5
