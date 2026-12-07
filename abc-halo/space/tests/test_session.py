"""Live sessions on the real simulator: the pool's limits, the sandbox's refusals, the wall-clock cap."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from conftest import needs_simulator

pytestmark = needs_simulator
TASK = "spell.reach"


def _pool(tmp_path: Path, **limits):
    from abc_space.replay import DEFAULT_CONTRACT  # noqa: PLC0415
    from abc_space.session import Limits, SessionPool  # noqa: PLC0415

    return SessionPool(Limits(**{"min_cell_interval_s": 0.0, **limits}), DEFAULT_CONTRACT, tmp_path)


def _spec(seed: int = 7):
    from abc_space.session import StartSpec  # noqa: PLC0415

    return StartSpec(task=TASK, seed=seed)


def test_pool_refuses_a_session_past_the_maximum(tmp_path: Path) -> None:
    from abc_space.session import SessionLimit  # noqa: PLC0415

    pool = _pool(tmp_path, max_sessions=1)
    first = pool.create(_spec())
    try:
        with pytest.raises(SessionLimit, match="slots are in use"):
            pool.create(_spec(8))
        pool.close(first.id)
        pool.close(pool.create(_spec(9)).id)  # the slot is free again
    finally:
        pool.close(first.id)


def test_pool_refuses_a_scene_over_the_memory_budget(tmp_path: Path) -> None:
    from abc_space.session import SessionLimit  # noqa: PLC0415

    pool = _pool(tmp_path, memory_budget_gb=0.5)
    with pytest.raises(SessionLimit, match="needs about"):
        pool.create(_spec())
    assert pool.status()["sessions"] == 0


def test_idle_sessions_are_reaped(tmp_path: Path) -> None:
    pool = _pool(tmp_path, idle_timeout_s=0.2)
    session = pool.create(_spec())
    time.sleep(0.4)
    assert pool.reap() == [session.id]
    with pytest.raises(KeyError):
        pool.get(session.id)


@pytest.mark.parametrize(
    ("code", "refusal"),
    [
        ("import socket", "import of 'socket' is not allowed"),
        ("print(open('/etc/passwd').read())", "open"),
        ("eval('1 + 1')", "eval"),
        ("__import__('os').system('id')", "__import__"),
    ],
)
def test_sandbox_refuses_forbidden_calls(tmp_path: Path, code: str, refusal: str) -> None:
    pool = _pool(tmp_path)
    session = pool.create(_spec())
    try:
        delta = pool.run(session.id, "cell", code)
        (turn,) = delta["turns"]
        assert turn["status"] == "error"
        assert refusal in turn["feedback"]
        assert "root:" not in turn["feedback"]
    finally:
        pool.close(session.id)


def test_a_cell_past_the_wall_clock_cap_ends_the_session(tmp_path: Path) -> None:
    from abc_space.session import SessionLimit  # noqa: PLC0415

    pool = _pool(tmp_path, cell_wall_s=2.0)
    session = pool.create(_spec())
    t0 = time.monotonic()
    with pytest.raises(SessionLimit, match="longer than 2 s"):
        pool.run(session.id, "cell", "while True:\n    pass")
    assert time.monotonic() - t0 < 10
    assert pool.status()["sessions"] == 0


def test_cells_too_close_together_are_refused(tmp_path: Path) -> None:
    from abc_space.session import SessionLimit  # noqa: PLC0415

    pool = _pool(tmp_path, min_cell_interval_s=30.0)
    session = pool.create(_spec())
    try:
        pool.run(session.id, "cell", "print(1)")
        with pytest.raises(SessionLimit, match="one cell at a time"):
            pool.run(session.id, "cell", "print(2)")
    finally:
        pool.close(session.id)
