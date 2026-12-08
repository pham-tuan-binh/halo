"""Wording scans: four template defects a reader would flag, counted over plan texts.

- ``between, then empty``: the after-close wrist call says the object "is between the fingers" while the finger
  gap reads empty (the teacher's observation for an episode, the stated gap for a row);
- ``stop rule twice``: a check plan that states its stop rule ("I stop: call done() ...") and then a second rule;
- ``goal as a noun``: a carry check whose subject is a bare region ("In this image to the left of the mug (...)
  is at", "Fresh look: in the bin at");
- ``'Fresh look:' twice``: a plan that opens with "Fresh look:" and opens its next sentence the same way.
"""

from __future__ import annotations

import collections
import json
import re
from typing import Any

#: The teacher's empty-gap threshold (``abc_rl.teacher.policy._EMPTY_GAP_M``), in mm.
EMPTY_GAP_MM = 4.0
WRIST_BETWEEN = re.compile(r"In the wrist image (.+?) is between the fingers\.")
STATED_GAP = re.compile(r"(?:closed to|Gap) ([0-9.]+) mm")
STOP_RULE = "I stop: call done()"
#: The three phrasings of the verify turn's extra rule (``Phrases.verify_rule``), at the end of a plan.
VERIFY_RULES = re.compile(
    r" (?:If the measured error is under [0-9.]+ cm, .+? and call done\(\); otherwise I correct and look again\."
    r"|Under [0-9.]+ cm means .+?: done\(\) with the measured error\. Over it: one more correction\."
    r"|The cell decides from these two readings: under [0-9.]+ cm I call done\(\) stating the error, else I step by it\.)$"
)
GOAL_SUBJECT = re.compile(r"(?:In this image|Fresh look:) (?!the )[a-z]")
DOUBLE_OPENER = re.compile(r"Fresh look:.*Fresh look:")
SCANS = ("between, then empty", "stop rule twice", "goal as a noun", "'Fresh look:' twice")


def plan_of(reply: str) -> str:
    """The plan part of a reply (the text before its python block)."""
    return reply.partition("```")[0].rstrip()


def plan_problems(plan: str, empty_gap: bool = False) -> list[str]:
    """The scans one plan fails; ``empty_gap``: the teacher's observation for this turn read an empty gap."""
    bad = []
    m = WRIST_BETWEEN.search(plan)
    if m:
        g = STATED_GAP.search(plan, m.end())
        if empty_gap or (g and float(g.group(1)) <= EMPTY_GAP_MM):
            bad.append(SCANS[0])
    if STOP_RULE in plan and VERIFY_RULES.search(plan):
        bad.append(SCANS[1])
    if GOAL_SUBJECT.search(plan):
        bad.append(SCANS[2])
    if DOUBLE_OPENER.search(plan):
        bad.append(SCANS[3])
    return bad


def empty_gaps(doc: dict[str, Any]) -> list[bool]:
    """Per turn: whether the observation the teacher planned it from showed the acting arm's gap empty."""
    turns = doc.get("turns") or []
    episode = (
        next(
            (
                ((t.get("policy_output") or {}).get("teacher") or {}).get("episode")
                for t in turns
                if ((t.get("policy_output") or {}).get("teacher") or {}).get("episode")
            ),
            None,
        )
        or {}
    )
    arm = episode.get("arm")
    if not turns:
        return []
    out = [False]
    for t in turns[:-1]:
        state = ((t.get("observation_after") or {}).get("robot_state") or {}).get(arm) or {}
        w = state.get("gripper_width_m")
        out.append(w is not None and float(w) * 1000 <= EMPTY_GAP_MM)
    return out


def episode_problems(doc: dict[str, Any]) -> list[str]:
    """Every scan an episode's plans fail (one entry per failing turn and scan)."""
    turns = doc.get("turns") or []
    return [
        p
        for t, empty in zip(turns, empty_gaps(doc), strict=True)
        for p in plan_problems(plan_of((t.get("policy_output") or {}).get("raw_text") or ""), empty)
    ]


def row_problems(row: dict[str, Any]) -> set[str]:
    """The scans a rendered row's assistant turns fail (the gap as the plan states it)."""
    bad: set[str] = set()
    for m in json.loads(row["messages"]):
        if m["role"] != "assistant":
            continue
        c = m["content"]
        text = c if isinstance(c, str) else "".join(p.get("text", "") for p in c)
        bad.update(plan_problems(plan_of(text)))
    return bad


def count_rows(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Action rows failing each scan (perception and wrist-question rows carry no plans)."""
    c = collections.Counter({s: 0 for s in SCANS})
    for r in rows:
        if r.get("row_kind") != "perception":
            c.update(row_problems(r))
    return dict(c)
