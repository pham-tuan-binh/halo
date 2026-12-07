"""Step 7, keep the good ones: which played episodes may become training rows, and why the others may not.

Episode rules (in order, the first failed one is the recorded reason): the episode ran; it ended in a settled
success or an honest give-up after a real attempt; no pickup approach took more than ``max_checks_per_approach``
check turns; no recovery re-read an object that had moved more than ``max_object_move_before_reread_m``; every
executed cell passes the content scan. Then honest give-ups are capped at ``give_up_share`` of the successes of
their rung x family. The token limit and the image cap apply to rendered rows (``rows.py``).
"""

from __future__ import annotations

import collections
import json
import math
import random
import re
from pathlib import Path
from typing import Any

#: A give-up that follows a real attempt: the object slipped, or it rests off the goal after a release.
REAL_ATTEMPT = ("slipped", "rests ", "no longer in", "closed to", "outside ", "nothing is held")
#: Phases that end one pickup approach: the wrist verdict before closing, a close, a lift.
APPROACH_ENDS = ("wrist_grasp", "grasp", "lifted")
_ASSERT = re.compile(r"^\s*assert\b", re.M)
_CLAIM = re.compile(r"done\(f?['\"](Holding|Placed|Touching)")


def settled_success(rec: dict[str, Any]) -> bool:
    s = rec.get("summary") or {}
    v = s.get("settled_success")
    return bool(s.get("success") if v is None else v)


def outcome(rec: dict[str, Any]) -> str:
    """``success``, ``honest_give_up``, ``wrong_claim``, ``no_stop`` or ``not_played``."""
    s = rec.get("summary") or {}
    if not s or s.get("infrastructure_failure") or rec.get("error") or rec.get("skipped"):
        return "not_played"
    claimed = rec.get("done_message")
    if claimed is None:
        return "no_stop"
    failed_claim = claimed.startswith("Not completed")
    if settled_success(rec):
        return "success" if not failed_claim else "wrong_claim"
    return "honest_give_up" if failed_claim else "wrong_claim"


def checks_per_approach(phases: list[str]) -> int:
    """Most check turns within one pickup approach; transport checks (carry_check) count on their own."""
    most = run = carry = 0
    for p in phases:
        if p in APPROACH_ENDS:
            run = 0
        elif p == "check":
            run += 1
            most = max(most, run)
        elif p == "carry_check":
            carry += 1
            most = max(most, carry)
    return most


def content_problems(cells: list[str]) -> list[str]:
    """What an executed cell must never be: an assert, a check without a correcting branch, a held /
    placed / touching claim without a live check (finger gap or measured error) in the same cell."""
    bad = []
    for code in cells:
        if _ASSERT.search(code):
            bad.append("assert")
        if "close enough" in code and "else:" not in code:
            bad.append("check without a correcting branch")
        if _CLAIM.search(code) and "gripper_width_m" not in code and "err" not in code:
            bad.append("claim without a live check")
    return bad


def episode_cells(out: Path, episode: str) -> list[str]:
    doc = json.loads((out / "episodes" / episode / "episode.json").read_text())
    return [t.get("input_cell") or "" for t in doc.get("turns") or []]


def select_episodes(
    records: list[dict[str, Any]], cfg: dict[str, Any], out: Path
) -> list[dict[str, Any]]:
    """One verdict per record: ``{"id", "keep", "reason", "outcome"}``."""
    sel = cfg["selection"]
    verdicts, successes, give_ups = [], collections.Counter(), collections.defaultdict(list)
    seen: set[tuple[str, int]] = set()
    for rec in sorted(records, key=lambda r: r.get("start_index_draw", 0)):
        kind = outcome(rec)
        reason = None
        pair = (rec["task"], int(rec["seed"]))
        if kind not in ("success", "honest_give_up"):
            reason = kind
        elif pair in seen:
            reason = "task and seed already used by an earlier spec"
        elif kind == "honest_give_up" and not any(k in rec["done_message"] for k in REAL_ATTEMPT):
            reason = "give-up without a real attempt"
        elif checks_per_approach(rec.get("phases") or []) > int(sel["max_checks_per_approach"]):
            reason = "too many checks in one approach"
        elif any(
            s > float(sel["max_object_move_before_reread_m"])
            for s in rec.get("reread_shifts") or []
        ):
            reason = "object moved before the re-read"
        else:
            problems = content_problems(episode_cells(out, rec["id"]))
            reason = f"content: {problems[0]}" if problems else None
        if kind != "not_played":
            seen.add(pair)
        v = {"id": rec["id"], "keep": reason is None, "reason": reason, "outcome": kind}
        verdicts.append(v)
        if v["keep"] and kind == "success":
            successes[(rec["rung"], rec["family"])] += 1
        elif v["keep"]:
            give_ups[(rec["rung"], rec["family"])].append(v)
    rng = random.Random(int(cfg["generator_seed"]))
    for cell, vs in sorted(give_ups.items()):
        cap = math.floor(float(sel["give_up_share"]) * successes[cell])
        rng.shuffle(vs)
        for v in vs[cap:]:
            v.update(keep=False, reason="give-ups over the share")
    return verdicts
