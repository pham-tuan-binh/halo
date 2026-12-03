"""abc_rl.backend.snapshot: restore replays the same trajectory (ABC-Sim, slow)."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from abc_harness.contract import ArmTarget, Pose, Waypoint  # noqa: E402
from abc_harness.geometry import top_down  # noqa: E402
from abc_rl.backend import AbcBackend  # noqa: E402
from abc_rl.backend.snapshot import (  # noqa: E402
    SimSnapshot,
    SnapshotMismatch,
    capture_state,
    restore_state,
)

pytestmark = pytest.mark.slow

TASK = "inhand_transfer_item_to_other_side"


def _wp(x, y, z, grip, arm="left"):
    return Waypoint(**{arm: ArmTarget(Pose((x, y, z), top_down(0.0)), grip)})


def _run(backend):
    """qpos after each of three motions, the evaluator output and the step count."""
    out = []
    for wp in (_wp(0.25, 0.10, 0.05, 0.0), _wp(0.35, 0.25, 0.15, 1.0), _wp(0.30, 0.0, 0.10, 0.5)):
        backend.execute([wp])
        out.append(backend.sim.data.qpos.copy())
    return np.stack(out), backend.evaluate(), backend.physics_steps


@pytest.fixture
def backend():
    b = AbcBackend(TASK, 0)
    yield b
    b.close()


def test_restore_replays_bit_identical_trajectory_and_evaluator(backend):
    backend.execute([_wp(0.30, 0.20, 0.12, 1.0)])
    snap = SimSnapshot.from_b64(capture_state(backend).to_b64())
    first = _run(backend)
    restore_state(backend, snap)
    second = _run(backend)
    assert np.array_equal(first[0], second[0])
    assert first[1] == second[1]
    assert first[2] == second[2]


def test_restore_carries_evaluator_latches(backend):
    evaluator = backend.sim._task_evaluator
    evaluator._ever_success[:] = True
    snap = capture_state(backend)
    evaluator._ever_success[:] = False
    restore_state(backend, snap)
    assert bool(evaluator._ever_success[0])
    restore_state(backend, snap, episode_start=True)
    assert not bool(evaluator._ever_success[0])
    assert backend.physics_steps == 0
    assert backend.time_s == 0.0


def test_restore_onto_a_pooled_simulator_of_the_same_scene():
    a = AbcBackend(TASK, 2)
    a.execute([_wp(0.30, 0.20, 0.12, 0.3)])
    snap = capture_state(a)
    first = _run(a)
    a.close()  # back to the pool
    b = AbcBackend(TASK, 2)
    try:
        assert b.env_reused
        restore_state(b, snap)
        second = _run(b)
    finally:
        b.close()
    assert np.array_equal(first[0], second[0])
    assert first[1] == second[1]


def test_restore_onto_another_scene_raises(backend):
    snap = capture_state(backend)
    other = AbcBackend(TASK, 3)
    try:
        with pytest.raises(SnapshotMismatch):
            restore_state(other, snap)
    finally:
        other.close()
    backend.sim.model.body_mass[-1] *= 1.5  # a perturbation-like physics edit
    try:
        with pytest.raises(SnapshotMismatch, match="scene"):
            restore_state(backend, snap)
    finally:
        backend.sim.model.body_mass[-1] /= 1.5


def test_settled_reset_is_compared_with_a_tolerance(backend):
    snap = capture_state(backend)
    backend._initial_qpos = backend._initial_qpos + 1e-9  # another CPU's last ulps
    restore_state(backend, snap)
    backend._initial_qpos = backend._initial_qpos + 0.05  # a different scene
    with pytest.raises(SnapshotMismatch, match="settled reset"):
        restore_state(backend, snap)
