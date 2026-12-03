"""Tests for abc_rl.fast: profiles, the simulator pool and the model fingerprint (no ABC-Sim)."""

from __future__ import annotations

import threading

import mujoco
import pytest
from abc_rl import fast
from abc_rl.fast.pool import EnvPool, IdleEnv, model_fingerprint

_XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 1"/>
    <body pos="0 0 0.1"><freejoint/><geom name="box" type="box" size="0.05 0.05 0.05"/></body>
    <camera name="top" pos="0 0 1"/>
  </worldbody>
</mujoco>
"""


class _Env:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_fingerprint_is_stable_across_compiles():
    assert model_fingerprint(mujoco.MjModel.from_xml_string(_XML)) == model_fingerprint(
        mujoco.MjModel.from_xml_string(_XML)
    )


@pytest.mark.parametrize(
    "edit",
    [
        lambda m: m.geom_rgba.__setitem__((0, 0), 0.25),
        lambda m: m.cam_pos.__setitem__((0, 2), 1.1),
        lambda m: m.light_diffuse.__setitem__((0, 1), 0.3),
        lambda m: m.geom_friction.__setitem__((0, 0), 0.5),
        lambda m: setattr(m.opt, "timestep", 0.001),
        lambda m: setattr(m.vis.quality, "shadowsize", 1024),
    ],
)
def test_fingerprint_notices_model_edits(edit):
    m = mujoco.MjModel.from_xml_string(_XML)
    before = model_fingerprint(m)
    edit(m)
    assert model_fingerprint(m) != before


def test_pool_returns_the_most_recent_env_for_its_key_only():
    pool = EnvPool(capacity=3)
    a, b, c = _Env(), _Env(), _Env()
    pool.give("x", IdleEnv(a, False))
    pool.give("y", IdleEnv(b, True))
    pool.give("x", IdleEnv(c, False))
    assert pool.take("x").env is c
    taken = pool.take("y")
    assert taken.env is b and taken.dirty
    assert pool.take("y") is None
    assert pool.take("x").env is a


def test_pool_closes_evicted_envs_and_never_holds_more_than_capacity():
    pool = EnvPool(capacity=1)
    a, b, canvas = _Env(), _Env(), _Env()
    pool.give("x", IdleEnv(a, False, canvas))
    pool.give("x", IdleEnv(b, False))
    assert a.closed and canvas.closed and not b.closed and len(pool) == 1
    pool.clear()
    assert b.closed and len(pool) == 0


def test_pool_with_zero_capacity_closes_immediately():
    pool = EnvPool(capacity=0)
    a = _Env()
    pool.give("x", IdleEnv(a, False))
    assert a.closed and pool.take("x") is None


def test_pool_hands_each_env_to_one_taker_under_threads():
    pool = EnvPool(capacity=64)
    envs = [_Env() for _ in range(64)]
    for e in envs:
        pool.give("x", IdleEnv(e, False))
    taken, lock = [], threading.Lock()

    def worker():
        while (t := pool.take("x")) is not None:
            with lock:
                taken.append(t.env)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(map(id, taken)) == sorted(map(id, envs))


def test_configure_rejects_unknown_profile_and_resizes_pool():
    try:
        with pytest.raises(ValueError, match="Expected profile in"):
            fast.configure("turbo")
        assert fast.configure("isolated").reuse_env is False
        assert fast.pool.capacity == 0
        assert fast.configure("default", pool_size=3).pool_size == 3
        assert fast.pool.capacity == 3
    finally:
        fast.configure("default")
