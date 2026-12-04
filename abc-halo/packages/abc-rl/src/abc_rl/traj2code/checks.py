"""The teacher's demonstration checks applied to these episodes, which start from reset records.

``leak_scan``, ``causal_check`` and ``diversity`` are the teacher's
(``abc_rl.teacher.checks``). The causal replay resets its environment with
``(task, seed)`` only; ``StartingEnv`` adds the episode's own ``options`` (its
start state) to every reset, so the replay starts where the recording did.
"""

from __future__ import annotations

from typing import Any

from ..teacher import checks as teacher_checks


class StartingEnv:
    """An ``AbcCodeEnv`` whose every ``reset`` restores ``options`` (a recorded start)."""

    def __init__(self, env: Any, options: dict[str, Any]) -> None:
        self.env = env
        self.options = options

    def reset(self, **kwargs: Any) -> Any:
        return self.env.reset(**kwargs, options=self.options)

    def step(self, code: str) -> Any:
        return self.env.step(code)


def causal_check(env: Any, episode: dict[str, Any], *, seed: int = 0) -> dict[str, Any]:
    """``teacher.checks.causal_check`` replayed from the episode's own start state."""
    return teacher_checks.causal_check(
        StartingEnv(env, episode.get("options") or {}), episode, seed=seed
    )


def privileged(episode: dict[str, Any]) -> dict[str, float]:
    """Values no cell may contain (recorded by the demonstrator on its first turn)."""
    turns = episode.get("turns") or []
    if not turns:
        return {}
    rec = ((turns[0].get("policy_output") or {}).get("teacher") or {}).get("episode") or {}
    return {k: float(v) for k, v in (rec.get("privileged") or {}).items()}


def leak_scan(episode: dict[str, Any]) -> list[str]:
    return teacher_checks.leak_scan(episode, privileged(episode))
