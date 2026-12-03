"""Perturbations: deterministic from (task, seed, preset), each term takes effect, none is a no-op."""

from __future__ import annotations

import numpy as np
import pytest
from abc_rl.env import AbcCodeEnv, EnvConfig
from abc_rl.perturb import (
    PRESETS,
    PerturbationConfig,
    _surface_hue,
    perturb_image,
    perturbation_rng,
    resolve_perturbation,
)


def _image() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)


def test_presets_resolve_by_name_and_unknown_lists_them():
    assert resolve_perturbation("strong") is PRESETS["strong"]
    assert resolve_perturbation(None).is_identity
    with pytest.raises(ValueError, match="heldout.*mild.*none.*strong"):
        resolve_perturbation("wild")


def test_overrides_build_on_a_preset_and_unknown_keys_raise():
    config = resolve_perturbation({"preset": "mild", "top_camera_pos_m": 0.02})
    assert config.top_camera_pos_m == 0.02 and config.light_tint == PRESETS["mild"].light_tint
    assert config.name == "mild+custom"
    with pytest.raises(ValueError, match="unknown"):
        resolve_perturbation({"preset": "mild", "camera_jitter": 1})


def test_heldout_camera_band_is_wider_than_training():
    strong, heldout = PRESETS["strong"], PRESETS["heldout"]
    assert heldout.top_camera_pos_m == pytest.approx(1.5 * strong.top_camera_pos_m)
    assert heldout.top_camera_rot_deg == pytest.approx(1.5 * strong.top_camera_rot_deg)


def test_rng_is_a_function_of_task_seed_and_preset():
    draw = lambda *k: perturbation_rng(*k).random(4).tolist()  # noqa: E731
    assert draw("handover", 5, "strong") == draw("handover", 5, "strong")
    assert draw("handover", 5, "strong") != draw("handover", 6, "strong")
    assert draw("handover", 5, "strong") != draw("put_relative", 5, "strong")
    assert draw("handover", 5, "strong") != draw("handover", 5, "mild")


def test_image_perturbation_is_deterministic_and_changes_the_image():
    config = PRESETS["strong"]
    a = perturb_image(_image(), np.random.default_rng(1), config)
    b = perturb_image(_image(), np.random.default_rng(1), config)
    assert a.dtype == np.uint8 and a.shape == _image().shape
    assert np.array_equal(a, b)
    assert np.abs(a.astype(int) - _image()).mean() > 1.0


def test_identity_image_perturbation_leaves_pixels_alone():
    out = perturb_image(_image(), np.random.default_rng(1), PerturbationConfig(name="x"))
    assert np.array_equal(out, _image())


def test_surface_hues_avoid_task_colours_when_asked():
    rng = np.random.default_rng(0)
    hues = [_surface_hue(rng, True) for _ in range(500)]
    for task_hue in (0, 30, 60, 120, 240, 280):
        assert min(abs((h - task_hue + 180) % 360 - 180) for h in hues) > 25


def test_fake_backend_refuses_a_non_identity_preset():
    config = EnvConfig(backend="fake", sandbox="inprocess", perturbation="mild")
    with AbcCodeEnv(config) as env, pytest.raises(Exception, match="ABC-Sim backend"):
        env.reset("handover", 0)


# --------------------------------------------------------------------------- simulator
def _sim_config(perturbation) -> EnvConfig:
    return EnvConfig(
        perturbation=perturbation,
        sandbox="inprocess",
        image_size=(120, 160),
        auto_views=(),
        record_video=False,
        diagnostics=False,
    )


def _model_fields(env: AbcCodeEnv) -> dict[str, np.ndarray]:
    m = env.backend.sim.model
    return {
        "cam_pos": m.cam_pos.copy(),
        "cam_quat": m.cam_quat.copy(),
        "cam_fovy": m.cam_fovy.copy(),
        "light_diffuse": m.light_diffuse.copy(),
        "geom_rgba": m.geom_rgba.copy(),
        "geom_friction": m.geom_friction.copy(),
        "body_mass": m.body_mass.copy(),
    }


def _episode(perturbation, task="handover", seed=5):
    with AbcCodeEnv(_sim_config(perturbation)) as env:
        _, info = env.reset(task, seed)
        fields = _model_fields(env)
        state = env.backend.get_state()
        fields["home_joints"] = np.array([*state.left.joints, *state.right.joints])
        rgb = env.backend.render("top").rgb.copy()
        record = info["scene_config"]["perturbation"]
    return fields, rgb, record


@pytest.mark.slow
def test_strong_preset_changes_every_model_term_and_the_image():
    base_fields, base_rgb, base_record = _episode("none")
    fields, rgb, record = _episode("strong")
    assert base_record is None and record["preset"] == "strong"
    for name, value in fields.items():
        assert not np.array_equal(value, base_fields[name]), name
    assert np.abs(rgb.astype(int) - base_rgb).mean() > 5.0


@pytest.mark.slow
def test_same_task_seed_and_preset_reproduce_the_episode():
    fields_a, rgb_a, record_a = _episode("strong")
    fields_b, rgb_b, record_b = _episode("strong")
    assert record_a == record_b
    assert np.array_equal(rgb_a, rgb_b)
    for name in fields_a:
        assert np.array_equal(fields_a[name], fields_b[name]), name


@pytest.mark.slow
def test_restore_writes_back_every_model_value():
    with AbcCodeEnv(_sim_config("none")) as env:
        env.reset("handover", 5)
        before = _model_fields(env)
    with AbcCodeEnv(_sim_config("strong")) as env:
        env.reset("handover", 5)
        env._perturbation.restore()
        after = _model_fields(env)
        assert "render" not in vars(env.backend)
    for name in before:
        assert np.array_equal(before[name], after[name]), name
    # (the home pose is backend state, not a model edit: restore leaves it to the next reset)


@pytest.mark.slow
def test_none_preset_keeps_the_scripted_handover_successful():
    from abc_rl.runner import make_policy, run_episode

    config = EnvConfig(perturbation="none", sandbox="inprocess", record_video=False)
    with AbcCodeEnv(config) as env:
        summary = run_episode(env, make_policy("scripted:handover"), task="handover", seed=5)
    assert summary.terminal_reason == "success"
