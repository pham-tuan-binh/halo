"""Checks on teacher demonstrations: no privileged value leaks, readings are causally used, diversity.

``leak_scan`` reads every cell and plan of an episode. A number in a cell is
either one of the teacher's declared readings (its span is recorded), a constant
on the 5 mm grid the teacher draws its choices from, a small integer, or a
leak; any non-reading number within 1 mm of a privileged value (target
coordinates, object tops, camera position and focal length) that is off the
grid is reported. Plan numbers given in cm are checked the same way.

``causal_check`` replays an episode in the simulator with the readings of one
turn replaced by other plausible readings (shifted 15-30 px, a height off by a
third) and reports whether any later motion changed: a reading that changes
nothing was decoration, not evidence.

``diversity`` counts distinct cell skeletons (numbers normalised; then also
identifiers) per phase and the mean 5-gram Jaccard overlap between episodes.
"""

from __future__ import annotations

import ast
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_GRID = 200.0  # 5 mm
_LEAK_TOL = 1e-3
_SDK_WORDS = frozenset(
    "robot move gripper look state show done Pose top_down quat_from_axes math np pi "
    "UnreachableError print round tuple float int abs range len sorted enumerate getattr "
    "array asarray lstsq linalg solve hypot c_ ones dtype rcond T pose position rgb "
    "gripper_width_m append for in if else try except as return def import not and or "
    "None True False approach closing raise".split()
)


def _numbers(cell: str) -> list[tuple[float, int, int]]:
    """(value, start, end) of every numeric literal in a cell (character offsets)."""
    tree = ast.parse(cell)
    lines = cell.splitlines(keepends=True)
    starts = list(itertools.accumulate([0] + [len(s) for s in lines]))
    out = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int | float)
            and not isinstance(node.value, bool)
        ):
            start = starts[node.lineno - 1] + node.col_offset
            end = starts[node.end_lineno - 1] + node.end_col_offset
            out.append((float(node.value), start, end))
    return out


def _on_grid(v: float) -> bool:
    return abs(v * _GRID - round(v * _GRID)) < 1e-6


def leak_scan(episode: dict[str, Any], privileged: dict[str, float]) -> list[str]:
    """Problems found in an episode's cells and plans; empty when clean."""
    problems = []
    values = np.asarray(list(privileged.values()), dtype=float)
    names = list(privileged)
    for turn in episode.get("turns") or []:
        cell = turn["input_cell"]
        out = turn.get("policy_output") or {}
        spans = [tuple(r["span"]) for r in (out.get("teacher") or {}).get("readings") or []]
        for v, start, end in _numbers(cell):
            if any(s <= start and end <= e for s, e in spans):
                continue
            if _on_grid(v) or (v.is_integer() and abs(v) <= 1000):
                continue
            close = np.abs(values - v) < _LEAK_TOL
            if close.any():
                problems.append(
                    f"turn {turn['turn']}: cell constant {v} matches {names[int(np.argmax(close))]}"
                )
        plan = (out.get("raw_text") or "").split("```")[0]
        derived = np.asarray((out.get("teacher") or {}).get("derived") or [], dtype=float)
        for m in re.finditer(r"(-?\d+\.\d+)\s*cm", plan):
            v = float(m.group(1)) / 100.0
            if derived.size and (np.abs(derived - v) < 0.0006).any():
                continue  # computed from the teacher's own readings, shown rounded
            close = np.abs(values - v) < _LEAK_TOL / 2
            if close.any() and not _on_grid(v):
                problems.append(
                    f"turn {turn['turn']}: plan value {m.group(0)} matches {names[int(np.argmax(close))]}"
                )
    return problems


def readings_cover_cells(episode: dict[str, Any]) -> list[str]:
    """Every recorded reading span holds its literal in the cell that was executed."""
    problems = []
    for turn in episode.get("turns") or []:
        cell = turn["input_cell"]
        for r in ((turn.get("policy_output") or {}).get("teacher") or {}).get("readings") or []:
            s, e = r["span"]
            if cell[s:e] != r["literal"]:
                problems.append(
                    f"turn {turn['turn']}: reading {r['name']} span holds {cell[s:e]!r}"
                )
    return problems


def perturb_cell(cell: str, readings: list[dict[str, Any]], rng: random.Random) -> str:
    """The cell with every reading replaced by another plausible reading."""
    out, pos = [], 0
    for r in sorted(readings, key=lambda r: r["span"][0]):
        s, e = r["span"]
        out.append(cell[pos:s])
        if r["kind"] == "height":
            v = float(r["value"][0]) * rng.choice([0.67, 1.33])
            out.append(f"{v:.3f}")
        elif r["kind"] == "angle":
            out.append(f"{int(round(r['value'][0] + rng.choice([-1, 1]) * rng.uniform(25, 45)))}")
        else:
            du, dv = (rng.choice([-1, 1]) * rng.uniform(15, 30) for _ in range(2))
            out.append(f"({int(round(r['value'][0] + du))}, {int(round(r['value'][1] + dv))})")
        pos = e
    out.append(cell[pos:])
    return "".join(out)


def replay_positions(env: Any, episode: dict[str, Any], cells: list[str]) -> list[np.ndarray]:
    """Both tool points after each cell when ``cells`` run on a fresh reset of the episode."""
    from abc_harness.contract import EpisodeLimits  # noqa: PLC0415

    from abc_rl.tasks import get_task  # noqa: PLC0415

    spec = get_task(episode["task"])
    lim = episode.get("limits") or {}
    limits = EpisodeLimits(
        max_turns=int(lim.get("max_turns") or 12),
        max_physics_steps=int(
            lim.get("max_physics_steps") or spec.default_limits.max_physics_steps
        ),
        session=spec.default_limits.session,
    )
    # An episode that began at a restored state (teacher-v4) replays from that state.
    options = (
        {"reset": (episode.get("options") or {}).get("reset")}
        if (episode.get("options") or {}).get("reset")
        else None
    )
    obs, _ = env.reset(
        task=episode["task"], seed=int(episode["seed"]), limits=limits, options=options
    )
    out = []
    for cell in cells:
        obs, _, term, trunc, _ = env.step(cell)
        st = obs.robot_state
        out.append(np.r_[st.left.pose.position, st.right.pose.position])
        if term or trunc:
            break
    return out


def causal_check(
    env: Any, episode: dict[str, Any], *, seed: int = 0, tol_m: float = 0.005
) -> dict[str, Any]:
    """Per reading-bearing turn: does replacing its readings change any motion from that turn on?"""
    rng = random.Random(seed)
    cells = [t["input_cell"] for t in episode["turns"]]
    recorded = [
        np.r_[
            t["observation_after"]["robot_state"]["left"]["pose"]["position"],
            t["observation_after"]["robot_state"]["right"]["pose"]["position"],
        ]
        for t in episode["turns"]
    ]
    same = replay_positions(env, episode, cells)
    determinism = max(float(np.abs(a - b).max()) for a, b in zip(same, recorded, strict=False))
    turns = {}
    for k, t in enumerate(episode["turns"]):
        readings = ((t.get("policy_output") or {}).get("teacher") or {}).get("readings") or []
        if not readings:
            continue
        changed = cells[:k] + [perturb_cell(cells[k], readings, rng)] + cells[k + 1 :]
        moved = replay_positions(env, episode, changed)
        diffs = [float(np.abs(a - b).max()) for a, b in zip(moved[k:], same[k:], strict=False)]
        diffs += [1.0] * (len(moved) != len(same))  # a different episode length is a change
        turns[t["turn"]] = round(max(diffs, default=0.0), 4)
    return {
        "determinism_m": round(determinism, 6),
        "max_change_m_by_turn": turns,
        "causal": all(v > tol_m for v in turns.values()) and determinism < 1e-3,
    }


# ---------------------------------------------------------------------- diversity
_NUM = re.compile(r"-?\d+(\.\d+)?")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def skeleton(cell: str, *, identifiers: bool = False) -> str:
    """The cell with numbers (and, optionally, non-SDK identifiers) normalised."""
    text = _NUM.sub("N", cell)
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "S", text)
    if identifiers:
        text = _IDENT.sub(lambda m: m.group(0) if m.group(0) in _SDK_WORDS else "ID", text)
    return "\n".join(
        line.rstrip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )


def _grams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = re.findall(r"\w+|[^\w\s]", _NUM.sub("N", text))
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def diversity(
    episodes: list[dict[str, Any]], *, pairs: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Distinct skeletons per phase and the mean 5-gram overlap between episodes."""
    by_phase: dict[str, list[str]] = defaultdict(list)
    texts = []
    for ep in episodes:
        replies = []
        for t in ep["turns"]:
            out = t.get("policy_output") or {}
            phase = (out.get("teacher") or {}).get("phase", "?")
            by_phase[phase].append(t["input_cell"])
            replies.append(out.get("raw_text") or t["input_cell"])
        texts.append("\n".join(replies))
    phases = {}
    for phase, cells in sorted(by_phase.items()):
        phases[phase] = {
            "cells": len(cells),
            "skeletons": len({skeleton(c) for c in cells}),
            "skeletons_ignoring_names": len({skeleton(c, identifiers=True) for c in cells}),
            "most_common_share": round(
                Counter(skeleton(c) for c in cells).most_common(1)[0][1] / len(cells), 3
            ),
        }
    rng = random.Random(seed)
    grams = [_grams(t) for t in texts]
    overlaps = []
    for _ in range(min(pairs, len(texts) * (len(texts) - 1) // 2)):
        a, b = rng.sample(range(len(texts)), 2)
        union = grams[a] | grams[b]
        overlaps.append(len(grams[a] & grams[b]) / max(1, len(union)))
    plan_starts = Counter(
        (t.get("policy_output") or {}).get("raw_text", "")[:40]
        for ep in episodes
        for t in ep["turns"]
    )
    return {
        "episodes": len(episodes),
        "by_phase": phases,
        "episode_5gram_jaccard_mean": round(float(np.mean(overlaps)), 3) if overlaps else None,
        "episode_5gram_jaccard_p90": round(float(np.quantile(overlaps, 0.9)), 3)
        if overlaps
        else None,
        "distinct_plan_openings": len(plan_starts),
    }


def load_episode(run_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(run_dir) / "episode.json").read_text())
