"""Step 8, prefix rows: the correct reaction to a miss, from episodes whose later grasp failed physically.

A negative pre-close wrist call and the decision after it (rise, read the target afresh in the top view, re-approach)
are right whether or not the later grasp holds; so is reopening and looking again after an empty close. A prefix
row is such an episode cut after that decision, trained through it and nothing after. Only episodes that are not
already full rows qualify, one prefix each, and only when the prefix itself is clean:

- ``negative_prefix``: the first pre-close wrist call that is not "lined up", then the next turn re-reads the
  target in the top view; the object moved at most ``max_object_move_m`` before that re-read;
- ``empty_close_prefix``: the first close whose finger gap reads empty, then the next turn reopens and looks again;
- every reading stated in the prefix equals its truth (no misjudged first reading), every cell ran without error
  and passes the content scan, and no ``done()`` is in the prefix.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from .select import content_problems, misstated_rereads, privileged_numbers

_GAP = re.compile(r"finger gap \(mm\): ([0-9.]+)")


def _teacher(turn: dict[str, Any]) -> dict[str, Any]:
    return (turn.get("policy_output") or {}).get("teacher") or {}


def cut_point(
    doc: dict[str, Any],
    rec: dict[str, Any],
    max_object_move_m: float,
    allow_stale_first_reading: bool = False,
) -> tuple[str, int] | None:
    """(kind, number of turns kept) for the first miss of an episode when the reaction to it is clean."""
    turns = doc.get("turns") or []
    seen = 0
    for i, t in enumerate(turns[:-1]):
        wrist = _teacher(t).get("wrist") or []
        new, seen = wrist[seen:], len(wrist)
        nxt = turns[i + 1]
        gap = _GAP.search((t.get("cell") or {}).get("stdout") or "")
        if any(w["moment"] == "pre_close" and w["state"] != "between" for w in new):
            # Turn i calls the view negative and rises; turn i + 1 reads the target afresh and re-approaches.
            rereads = any(r.get("name") == "target" for r in _teacher(nxt).get("readings") or [])
            shifts = rec.get("reread_shifts") or []
            ok = rereads and (not shifts or shifts[0] <= max_object_move_m)
            return (
                ("negative_prefix", i + 2)
                if ok and _clean(turns[: i + 2], allow_stale_first_reading)
                else None
            )
        if (
            "robot.gripper(**{ARM: 0.0})" in (t.get("input_cell") or "")
            and gap
            and float(gap.group(1)) <= 5
        ):
            code = nxt.get("input_cell") or ""
            ok = "robot.gripper(**{ARM: 1.0})" in code and "_wrist" in code
            return (
                ("empty_close_prefix", i + 2)
                if ok and _clean(turns[: i + 2], allow_stale_first_reading)
                else None
            )
    return None


def _clean(turns: list[dict[str, Any]], allow_stale_first_reading: bool = False) -> bool:
    for k, t in enumerate(turns):
        if (t.get("cell") or {}).get("status") not in (None, "ok"):
            return False
        if "done(" in (t.get("input_cell") or ""):
            return False
        for r in _teacher(t).get("readings") or []:
            if allow_stale_first_reading and k == 0 and r.get("name") == "target":
                continue  # the deliberate misjudged first look, as the full rows also carry
            # image readings are whole grid units; heights are stated in metres to 1 mm
            tol = 0.002 if r.get("kind") == "height" else 0.5
            value, truth = list(r.get("value") or []), list(r.get("truth") or [])
            if len(value) != len(truth) or any(
                abs(float(a) - float(b)) > tol for a, b in zip(value, truth, strict=True)
            ):
                return False
    doc = {"turns": turns}
    return not (
        content_problems([t.get("input_cell") or "" for t in turns])
        or privileged_numbers(doc)
        or misstated_rereads(doc)
    )


def make_prefix_dirs(
    records: list[dict[str, Any]],
    kept: set[str],
    out: Path,
    max_object_move_m: float,
    allow_stale_first_reading: bool = False,
    source: str = "episodes",
) -> list[dict[str, Any]]:
    """Write ``out/prefixes/<id>/episode.json`` (the episode in ``out/<source>`` cut at its prefix; images
    linked) for every qualifying episode; return ``{"id", "kind", "turns", "family", "rung", "task", "seed"}``
    per prefix."""
    found = []
    for rec in records:
        if rec["id"] in kept:
            continue
        src = out / source / rec["id"]
        if not (src / "episode.json").exists():
            continue
        doc = json.loads((src / "episode.json").read_text())
        cut = cut_point(doc, rec, max_object_move_m, allow_stale_first_reading)
        if cut is None:
            continue
        kind, n = cut
        dst = out / "prefixes" / rec["id"]
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "episode.json").write_text(json.dumps({**doc, "turns": doc["turns"][:n]}))
        if not (dst / "images").exists():
            os.symlink((src / "images").resolve(), dst / "images")
        # the teacher's wrist list is cumulative: the last kept turn's holds every decision of the prefix
        pre = [
            w
            for w in _teacher(doc["turns"][n - 1]).get("wrist") or []
            if w["moment"] == "pre_close"
        ]
        found.append(
            {
                "id": rec["id"],
                "kind": kind,
                "turns": n,
                "family": rec["family"],
                "rung": rec["rung"],
                "task": rec["task"],
                "seed": rec["seed"],
                "decisions": len(pre),
                "negatives": sum(w["state"] != "between" for w in pre),
            }
        )
    return found


def pick_prefixes(
    found: list[dict[str, Any]],
    decisions: int,
    negatives: int,
    target: float,
    empty_per_negative: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Prefixes to add so that negative pre-close calls reach ``target`` of the decisions in the action rows:
    negative prefixes first (full tasks first, then families in turn), then empty-close prefixes up to
    ``empty_per_negative`` per negative one, then more negative prefixes if the share fell below the target."""
    import random

    rng = random.Random(seed)
    neg = [p for p in found if p["kind"] == "negative_prefix"]
    emp = [p for p in found if p["kind"] == "empty_close_prefix"]
    rng.shuffle(neg)
    rng.shuffle(emp)
    neg.sort(key=lambda p: p["rung"] != "full")  # stable: full tasks first, shuffled within

    def by_family(ps: list[dict]) -> list[dict]:
        fams: dict[str, list[dict]] = {}
        for p in ps:
            fams.setdefault(p["family"], []).append(p)
        order, k = [], 0
        while any(fams.values()):
            for f in sorted(fams):
                if fams[f]:
                    order.append(fams[f].pop(0))
            k += 1
        return order

    full = [p for p in neg if p["rung"] == "full"]
    queue = full + by_family([p for p in neg if p["rung"] != "full"])
    picked: list[dict] = []
    d, n = decisions, negatives

    def add_negatives() -> None:
        nonlocal d, n
        while queue and n < target * d:
            p = queue.pop(0)
            picked.append(p)
            d, n = d + p["decisions"], n + p["negatives"]

    add_negatives()
    n_neg = sum(p["kind"] == "negative_prefix" for p in picked)
    for p in by_family(emp)[: round(empty_per_negative * n_neg)]:
        picked.append(p)
        d, n = d + p["decisions"], n + p["negatives"]
    add_negatives()
    return picked
