"""AbcBackend.set_home_joints: offset home configurations for perturbed episodes (ABC-Sim, slow)."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from abc_rl.backend import AbcBackend  # noqa: E402

pytestmark = pytest.mark.slow

TASK = "inhand_transfer_item_to_other_side"


@pytest.fixture
def backend():
    b = AbcBackend(TASK, 0)
    yield b
    b.close()


def test_offset_becomes_the_home_and_commanded_pose(backend):
    offset = np.array([0.05, -0.04, 0.03, 0.0, 0.02, -0.05])
    home_before = backend._home["left"].copy()
    backend.set_home_joints({"left": offset})
    q = np.array(backend.get_state().left.joints)
    assert np.allclose(q, home_before + offset, atol=0.01)
    assert np.allclose(backend._home["left"], home_before + offset)
    assert np.allclose(backend._home["right"], backend.sim.get_init_q()[7:13])
    assert backend.get_state().time_s == 0.0
    assert backend.physics_steps == 0


def test_offset_into_the_table_is_refused_and_changes_nothing(backend):
    kin, home = backend.kin, backend._home["left"]
    table_z = backend.w_origin_world[2]
    below = None
    for j2 in np.linspace(-1.5, 1.5, 13):
        for j3 in np.linspace(-1.5, 1.5, 13):
            off = np.array([0.0, j2, j3, 0.0, 0.0, 0.0])
            p, _ = kin.fk("left", np.clip(home + off, kin.lo["left"], kin.hi["left"]))
            if p[2] < table_z - 0.02:
                below = off
                break
        if below is not None:
            break
    assert below is not None
    qpos = backend.sim.data.qpos.copy()
    with pytest.raises(ValueError, match="keep the arms clear"):
        backend.set_home_joints({"left": below})
    assert np.array_equal(backend.sim.data.qpos, qpos)


def test_offset_after_motion_is_refused(backend):
    backend.settle(0.0)
    backend.execute([backend.home_waypoint()])
    with pytest.raises(RuntimeError, match="straight after reset"):
        backend.set_home_joints({"left": np.zeros(6)})
