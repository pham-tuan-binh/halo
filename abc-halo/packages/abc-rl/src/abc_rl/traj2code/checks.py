"""The teacher's demonstration checks applied to these episodes, which start from reset records.

``leak_scan``, ``causal_check`` and ``diversity`` are the teacher's
(``abc_rl.teacher.checks``). The causal replay resets its environment with
``(task, seed)`` only; ``StartingEnv`` adds the episode's own ``options`` (its
start state) to every reset, so the replay starts where the recording did.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Any

import numpy as np

from ..teacher import checks as teacher_checks

_NUM = re.compile(r"-?\d+(\.\d+)?")
_ROBOT_CALL = re.compile(r"\brobot\.(\w+)")
#: The robot calls a ``traj-v2`` cell may make (``demo2.ATOMIC``; ``show``/``done`` are free).
ATOMIC_ROBOT = frozenset({"look", "state", "move", "gripper"})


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


def atomic_violations(episode: dict[str, Any]) -> list[str]:
    """Calls outside the five-call basis in an episode's cells: robot methods other than
    look/state/move/gripper, a gripper keyword inside ``robot.move``, and ``marker_position``
    in an unaided episode."""
    unaided = "unaided" in str(
        (episode.get("env_config") or {}).get("sdk_profile") or episode.get("policy") or ""
    )
    out = []
    for t in episode.get("turns") or []:
        cell = t.get("input_cell") or ""
        out += [f"robot.{m}" for m in _ROBOT_CALL.findall(cell) if m not in ATOMIC_ROBOT]
        for call in re.findall(r"robot\.move\((.*)", cell):
            if "gripper" in call:
                out.append("gripper inside robot.move")
        if unaided and "marker_position" in cell:
            out.append("marker_position (unaided)")
    return sorted(set(out))


def atomic_counts(episode: dict[str, Any]) -> dict[str, int]:
    """Robot calls written in the cells (helper bodies counted once, where defined)."""
    counts: dict[str, int] = defaultdict(int)
    for t in episode.get("turns") or []:
        for m in _ROBOT_CALL.findall(t.get("input_cell") or ""):
            counts[f"robot.{m}"] += 1
        counts["done"] += len(re.findall(r"\bdone\(", t.get("input_cell") or ""))
    return dict(counts)


def _replies(episode: dict[str, Any]) -> str:
    return "\n".join(
        (t.get("policy_output") or {}).get("raw_text") or t["input_cell"] for t in episode["turns"]
    )


def _grams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = re.findall(r"\w+|[^\w\s]", _NUM.sub("N", text))
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def overlap_by_source(
    episodes: list[dict[str, Any]], sources: list[str], *, pairs: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Mean 5-gram Jaccard (numbers normalised) of whole replies between two demonstrations of
    the same source recording, and between demonstrations of different recordings."""
    grams = [_grams(_replies(ep)) for ep in episodes]
    by_src: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(sources):
        by_src[s].append(i)
    rng = random.Random(seed)
    within, across = [], []
    multi = [v for v in by_src.values() if len(v) > 1]
    for _ in range(pairs if multi else 0):
        a, b = rng.sample(rng.choice(multi), 2)
        within.append(len(grams[a] & grams[b]) / max(1, len(grams[a] | grams[b])))
    for _ in range(pairs if len(by_src) > 1 else 0):
        a, b = rng.sample(range(len(episodes)), 2)
        if sources[a] != sources[b]:
            across.append(len(grams[a] & grams[b]) / max(1, len(grams[a] | grams[b])))
    mean = lambda x: round(float(np.mean(x)), 3) if x else None  # noqa: E731
    return {
        "same_source_5gram_jaccard": mean(within),
        "different_source_5gram_jaccard": mean(across),
        "sources_with_several_demos": len(multi),
    }
