"""The browser's kinematic twin: same qpos layout, same geom and camera poses as the model it came from."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest
from abc_space.scene import build_twin, export_scene, visible_geoms

XML = """
<mujoco>
  <asset>
    <mesh name="tet" vertex="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1"/>
    <material name="red" rgba="1 0 0 1"/>
  </asset>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body name="arm" pos="0 0 0.5">
      <joint type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02 0.1" pos="0.1 0 0" euler="0 90 0" material="red"/>
      <body name="hand" pos="0.2 0 0" quat="0.9 0.1 0.2 0.3">
        <joint type="slide" axis="1 0 0"/>
        <geom type="mesh" mesh="tet" pos="0.01 0.02 0" />
        <geom type="box" size="0.01 0.01 0.01" group="3"/>
        <camera name="left" pos="0 0 0.05" euler="10 20 30" fovy="58"/>
      </body>
    </body>
    <body name="obj" pos="0.3 0.2 0.1">
      <freejoint/>
      <geom type="box" size="0.02 0.03 0.04" rgba="0 1 0 0.5"/>
    </body>
    <camera name="top" pos="0 0 2" euler="0 0 90"/>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(XML)


def test_twin_places_geoms_and_cameras_like_the_model(model: mujoco.MjModel) -> None:
    twin = build_twin(model)
    assert twin.nq == model.nq and twin.ngeom == model.ngeom and twin.ncam == model.ncam
    d, dt = mujoco.MjData(model), mujoco.MjData(twin)
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = model.qpos0 + 0.3 * rng.standard_normal(model.nq)
        d.qpos[:] = q
        dt.qpos[:] = q
        mujoco.mj_forward(model, d)
        mujoco.mj_forward(twin, dt)
        np.testing.assert_allclose(dt.geom_xpos, d.geom_xpos, atol=1e-12)
        np.testing.assert_allclose(dt.geom_xmat, d.geom_xmat, atol=1e-12)
        np.testing.assert_allclose(dt.cam_xpos, d.cam_xpos, atol=1e-12)
        np.testing.assert_allclose(dt.cam_xmat, d.cam_xmat, atol=1e-12)


def test_twin_has_no_collisions(model: mujoco.MjModel) -> None:
    twin = build_twin(model)
    assert not twin.geom_contype.any() and not twin.geom_conaffinity.any()


def test_hidden_group_is_not_drawn(model: mujoco.MjModel) -> None:
    hidden = [g for g in range(model.ngeom) if model.geom_group[g] == 3]
    assert hidden and not set(hidden) & set(visible_geoms(model))


def test_export_writes_scene_and_shares_assets(model: mujoco.MjModel, tmp_path) -> None:
    first = export_scene(model, tmp_path / "a", tmp_path / "assets")
    export_scene(model, tmp_path / "b", tmp_path / "assets")
    spec = json.loads((tmp_path / "a/scene.json").read_text())
    assert spec["nq"] == model.nq
    assert {c["name"] for c in spec["cameras"]} == {"top", "left"}
    assert [g["type"] for g in spec["geoms"]] == ["plane", "capsule", "mesh", "box"]
    assert len(list((tmp_path / "assets").iterdir())) == 1  # the one mesh, written once
    twin = mujoco.MjModel.from_binary_path(str(tmp_path / "a/twin.mjb"))
    assert twin.nq == model.nq and first["bytes"] > 0
