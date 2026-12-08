"""The report: what the run produced and every count a reviewer asks for, as ``data/report.json``."""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any

from .select import outcome, settled_success


def wrist_counts(row: dict[str, Any]) -> tuple[int, int, bool]:
    """Pre-close wrist verdicts stated in a row (lined up, not lined up), and whether it shows a wrist frame."""
    pos = neg = 0
    frame = False
    for m in json.loads(row["messages"]):
        c = m["content"]
        if m["role"] == "assistant" and isinstance(c, str):
            plan = c.split("```")[0]
            pos += (
                "centred between the two open fingertips" in plan
                or "centred between the fingertips. I" in plan
            )
            neg += (
                "closing now would miss" in plan
                or plan.startswith("Not lined up")
                or "closing now could miss" in plan
            )
        elif isinstance(c, list):
            frame |= any("_wrist" in p.get("text", "") for p in c if p.get("type") == "text")
    return pos, neg, frame


def rereads_after_turn_2(out: Path, episode: str) -> bool:
    """Did the teacher read the pickup target again after turn 2?"""
    doc = json.loads((out / "episodes" / episode / "episode.json").read_text())
    for t in doc.get("turns") or []:
        readings = ((t.get("policy_output") or {}).get("teacher") or {}).get("readings") or []
        if t.get("turn", 0) > 2 and any(r.get("name") == "target" for r in readings):
            return True
    return False


_GAP = re.compile(r"finger gap \(mm\): ([0-9.]+)")
_REOPEN = "robot.gripper(**{ARM: 1.0})"


def closes(out: Path, episode: str) -> list[dict[str, Any]]:
    """Every close of an episode: was the wrist call before it positive, did it come back empty, and does
    the next cell reopen and look again (or lift and claim)."""
    doc = json.loads((out / "episodes" / episode / "episode.json").read_text())
    turns = doc.get("turns") or []
    found, prev = [], 0
    for i, t in enumerate(turns):
        wrist = ((t.get("policy_output") or {}).get("teacher") or {}).get("wrist") or []
        new, prev = wrist[prev:], len(wrist)
        m = _GAP.search((t.get("cell") or {}).get("stdout") or "")
        if "robot.gripper(**{ARM: 0.0})" not in (t.get("input_cell") or "") or not m:
            continue
        nxt = turns[i + 1].get("input_cell") or "" if i + 1 < len(turns) else ""
        found.append(
            {
                "after_positive_call": any(
                    w["moment"] == "pre_close" and w["state"] == "between" for w in new
                ),
                "empty": float(m.group(1)) <= 5.0,
                "next_reopens_and_looks": _REOPEN in nxt and "_wrist" in nxt,
                "next_claims": "done(" in nxt and "Not completed" not in nxt,
            }
        )
    return found


def _cause(why: str) -> str:
    """A failure message without its numbers and object names, for counting."""
    return re.sub(r"\{.*\}", "{...}", re.sub(r"[0-9.]+", "N", why))[:100]


def _quantiles(xs: list[int]) -> dict[str, int]:
    xs = sorted(xs)
    q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))] if xs else 0  # noqa: E731
    return {"total": sum(xs), "median": q(0.5), "p95": q(0.95), "max": xs[-1] if xs else 0}


def _count_neg(qs: list[dict]) -> dict[str, list[int]]:
    c: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for q in qs:
        c[q["family"]][0] += 1
        c[q["family"]][1] += bool(q["negative"])
    return c


def _neg_by(rows: list[dict], by_id: dict[str, dict]) -> dict[str, dict[str, int]]:
    """Pre-close wrist verdicts stated in the action rows, by family / rung."""
    c: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        p, n, _ = wrist_counts(r)
        k = f"{r['family']}/{r['rung']}"
        c[k][0] += p + n
        c[k][1] += n
    return {
        k: {"decisions": d, "negative": n, "share": round(n / max(1, d), 3)}
        for k, (d, n) in sorted(c.items())
    }


def _neg_total(rows: list[dict]) -> dict[str, Any]:
    d = n = 0
    for r in rows:
        p, k, _ = wrist_counts(r)
        d, n = d + p + k, n + k
    return {"decisions": d, "negative": n, "share": round(n / max(1, d), 4)}


def _close_stats(out: Path, recs: list[dict]) -> dict[str, int]:
    cs = [
        c
        for r in recs
        if (out / "episodes" / r["id"] / "episode.json").exists()
        for c in closes(out, r["id"])
    ]
    empty = [c for c in cs if c["empty"]]
    return {
        "closes": len(cs),
        "closes_after_a_positive_wrist_call": sum(c["after_positive_call"] for c in cs),
        "empty_after_a_positive_wrist_call": sum(
            c["after_positive_call"] and c["empty"] for c in cs
        ),
        "empty": len(empty),
        "empty_then_reopen_and_look": sum(c["next_reopens_and_looks"] for c in empty),
        "empty_then_claim": sum(c["next_claims"] for c in empty),
    }


def write_report(
    out: Path,
    records: list[dict],
    verdicts: list[dict],
    rows: list[dict],
    perception: list[dict],
    wrist_q: list[dict],
    dropped: dict[str, int],
    split: dict[str, int],
    checks: dict[str, Any],
    before: dict[str, list[dict]] | None = None,
    budget: dict[str, Any] | None = None,
    revisions: dict[str, int] | None = None,
    scans: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    by_id = {r["id"]: r for r in records}
    pos = neg = frames = 0
    negpass: list[dict] = []
    for row in rows:
        p, n, f = wrist_counts(row)
        pos, neg, frames = pos + p, neg + n, frames + f
        r = by_id[row["episode"]]
        if "wrist_not_lined_up" in (r.get("events") or []) and settled_success(r):
            negpass.append(r)
    played = [r for r in records if outcome(r) != "not_played"]
    fam = collections.defaultdict(lambda: [0, 0, 0])
    for r in played:
        fam[r["family"]][0] += 1
        fam[r["family"]][1] += settled_success(r)
    for row in rows:
        fam[row["family"]][2] += 1
    kind = {r["id"]: r.get("start_kind_name") for r in records}
    rep = {
        "episodes": {
            "drawn": len(records),
            "played": len(played),
            "start_not_made": sum(1 for r in records if r.get("skipped")),
            "errors": sum(1 for r in records if r.get("error")),
            "outcomes": collections.Counter(outcome(r) for r in records),
        },
        "scene_redraws": collections.Counter(
            _cause(a["cause"]) for r in records for a in r.get("seed_attempts") or []
        ),
        "specs_without_episode": collections.Counter(
            _cause(r["seed_attempts"][-1]["cause"])
            if r.get("seed_attempts") and outcome(r) == "not_played"
            else outcome(r)
            for r in records
            if outcome(r) == "not_played"
        ),
        "selection_left_out": collections.Counter(v["reason"] for v in verdicts if not v["keep"]),
        "rows_left_out": dropped,
        "rows": {"action": len(rows), "perception": len(perception), **split},
        "rows_by_family_rung_start": collections.Counter(
            f"{r['family']}/{r['rung']}/{kind.get(r['episode'])}" for r in rows
        ),
        "give_up_share": round(
            sum(1 for r in rows if not settled_success(by_id[r["episode"]])) / max(1, len(rows)), 4
        ),
        "wrist": {
            "rows_with_wrist_frame": frames,
            "share_of_action_rows": round(frames / max(1, len(rows)), 4),
            "pre_close_lined_up": pos,
            "pre_close_not_lined_up": neg,
            "negative_share": round(neg / max(1, pos + neg), 4),
            "negative_then_pass_rows": len(negpass),
            "negative_then_pass_distinct_task_seeds": len(
                {(r["task"], r["seed"]) for r in negpass}
            ),
            "negative_then_pass_full_tasks": sum(r["rung"] == "full" for r in negpass),
        },
        "negative_share_by_family_rung": _neg_by(rows, by_id),
        "wrist_questions": {
            "rows": len(wrist_q),
            "negative_share": round(sum(q["negative"] for q in wrist_q) / max(1, len(wrist_q)), 4),
            "by_family": {
                f: {"rows": n, "negative": k} for f, (n, k) in sorted(_count_neg(wrist_q).items())
            },
            "answers": collections.Counter(q["label"] for q in wrist_q),
        },
        "closes_teacher_all_played": _close_stats(out, played),
        "closes_in_kept_rows": _close_stats(out, [by_id[r["episode"]] for r in rows]),
        "rereads_after_turn_2": sum(
            rereads_after_turn_2(out, r["episode"])
            for r in rows
            if r["rung"] in ("grasp_lift", "carry_to", "full")
        ),
        "tokens": {
            "action": _quantiles([r["tokens_exact"] for r in rows]),
            "perception": _quantiles([r["tokens_exact"] for r in perception]),
        },
        "teacher_by_family": {
            f: {
                "played": a,
                "settled_success": b,
                "rate": round(b / max(1, a), 3),
                "rows": c,
                "rows_per_episode": round(c / max(1, a), 3),
            }
            for f, (a, b, c) in sorted(fam.items())
        },
        "episode_seconds": round(sum(float(r.get("wall_s") or 0) for r in records)),
        "checks": checks,
    }
    if before is not None:
        episode_rows = [r for r in before["action"] if r.get("row_kind") == "episode"]
        prefixes = [r for r in before["action"] if r.get("row_kind", "").endswith("_prefix")]
        rep["prefix_rows"] = {
            "by_kind": collections.Counter(r["row_kind"] for r in prefixes),
            "by_family_rung_kind": collections.Counter(
                f"{r['family']}/{r['rung']}/{r['row_kind']}" for r in prefixes
            ),
            "in_full_tasks": sum(r["rung"] == "full" for r in prefixes),
            "kept_after_budget": collections.Counter(
                r["row_kind"] for r in rows if r.get("row_kind", "").endswith("_prefix")
            ),
        }
        rep["negative_share_before_prefixes"] = _neg_total(episode_rows)
        rep["negative_share_with_prefixes"] = _neg_total(before["action"])
        rep["negative_share_with_prefixes_by_family_rung"] = _neg_by(before["action"], by_id)
        rep["negative_share_final_set"] = _neg_total(rows)
        rep["before_budget"] = {
            "rows": len(before["action"]) + len(before["perception"]) + len(before["wrist"]),
            "tokens": sum(
                r["tokens_exact"] for k in ("action", "perception", "wrist") for r in before[k]
            ),
        }
    if budget is not None:
        rep["budget"] = {
            **budget,
            "tokens_final": sum(r["tokens_exact"] for r in rows + perception + wrist_q),
        }
    if revisions is not None:
        rep["plan_revisions"] = revisions  # dataset/revise.py: fixes made to recorded plans
    if scans is not None:
        rep["wording_scans"] = scans  # dataset/scans.py: action rows failing each scan
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data/report.json").write_text(json.dumps(rep, indent=1))
    return rep
