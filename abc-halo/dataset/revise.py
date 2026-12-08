"""Step 8a, revise the recorded plans: the four wording fixes of ``dataset/scans.py`` applied to plan text that
was recorded before the teacher's templates had them, so rows can be rebuilt from played episodes with no replay.

Each revision gives exactly what the fixed teacher writes for the same turn (the same helpers from
``abc_rl.teacher.plans``; the teacher's random draws are unchanged), and an episode played with the fixed teacher
passes through unchanged. Revised docs go to ``OUT/revised/<id>/episode.json`` with ``images`` linked to the played
ones; ``OUT/episodes`` stays as played.
"""

from __future__ import annotations

import collections
import json
import os
import re
from pathlib import Path
from typing import Any

from abc_rl.teacher.plans import (
    FRESH_OPENER,
    GOAL_PREPOSITIONS,
    SECOND_OPENER,
    goal_name,
    wrist_after_empty,
)

from .scans import VERIFY_RULES, WRIST_BETWEEN, empty_gaps

_CAUGHT = "I trust this image over my earlier reading. "
#: The carry check's two plan openers that name the goal (``Phrases.subtract``).
_GOAL_OPENERS = (
    re.compile(r"(In this image )(.+?)( is at (?:\(|x=|image coordinates))"),
    re.compile(r"(Fresh look: )(.+?)( at (?:\(|x=|image coordinates))"),
)


def _region(short: str) -> str:
    """The region phrase back from the goal words the old carry check used (``over the `` and ``the `` cut)."""
    return short if short.startswith(GOAL_PREPOSITIONS) else f"over the {short}"


def revise_plan(plan: str, phase: str, empty_gap: bool) -> tuple[str, list[str]]:
    """One turn's plan with the fixes that apply to it, and their names."""
    done = []
    m = WRIST_BETWEEN.search(plan)
    if empty_gap and m:
        plan = plan[: m.start()] + wrist_after_empty(m.group(1)) + plan[m.end() :]
        done.append("between, then empty")
    if phase == "verify":
        if _CAUGHT + FRESH_OPENER in plan:
            plan = plan.replace(_CAUGHT + FRESH_OPENER, _CAUGHT + SECOND_OPENER, 1)
            done.append("'Fresh look:' twice")
        stripped = VERIFY_RULES.sub("", plan)
        if stripped != plan:
            plan = stripped
            done.append("stop rule twice")
    if phase == "carry_check":
        for pat in _GOAL_OPENERS:
            g = pat.search(plan)
            if g and not g.group(2).startswith("the "):
                new = goal_name(_region(g.group(2)))
                plan = plan[: g.start(2)] + new + plan[g.end(2) :]
                done.append("goal as a noun")
    return plan, done


def revise_doc(doc: dict[str, Any]) -> tuple[dict[str, Any], collections.Counter]:
    """The episode with every turn's plan revised (the cell after it untouched), and the fixes made."""
    made: collections.Counter = collections.Counter()
    turns = []
    for t, empty in zip(doc.get("turns") or [], empty_gaps(doc), strict=True):
        po = t.get("policy_output") or {}
        raw = po.get("raw_text") or ""
        plan, sep, rest = raw.partition("\n\n```python\n")
        phase = (po.get("teacher") or {}).get("phase") or ""
        new, done = revise_plan(plan, phase, empty)
        made.update(done)
        if done:
            t = {**t, "policy_output": {**po, "raw_text": new + sep + rest}}
        turns.append(t)
    return {**doc, "turns": turns}, made


def revise_episodes(ids: list[str], out: Path) -> collections.Counter:
    """Write ``out/revised/<id>`` for every played episode id; the fixes made, and how many episodes changed."""
    made: collections.Counter = collections.Counter()
    for eid in ids:
        src = out / "episodes" / eid
        if not (src / "episode.json").exists():
            continue
        doc, done = revise_doc(json.loads((src / "episode.json").read_text()))
        dst = out / "revised" / eid
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "episode.json").write_text(json.dumps(doc))
        if not (dst / "images").exists() and (src / "images").exists():
            os.symlink((src / "images").resolve(), dst / "images")
        made.update(done)
        made["episodes changed"] += bool(done)
    return made
