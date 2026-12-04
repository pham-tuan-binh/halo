#!/usr/bin/env python
"""Score the probe's replies: offset readings against truth per variant and model, the offset implied by two absolute
readings, and how answers move when the image is swapped.

    python abc-halo/baseline-sample/percept/score.py --replies <out>/replies.jsonl --states <out>/states --out <out>/probe.json

Offsets are on the 0-1000 grid of the image asked about (the full top view, or the wrist view for q-off-wrist; a crop
answered in its own coordinates is scaled back to the full view). Per variant and model: parse rate, Spearman of
|offset| and of each component, share pointing within 60 degrees of the truth, median error, and the same by true
distance (grid units) and by hover band; the implied offsets (target answer minus the acting arm's grasp-point
answer on the same image: q, q-hi, h); the swap tests (h-prev, h-donor against h-full; h-grip-prev against h-grip).
Standard library + numpy; prints the main table as Markdown.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_NUM = r"([+-]?\d+(?:\.\d+)?)"
_PAIR = re.compile(r"\(\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*\)|\bx\s*[=:]\s*" + _NUM + r"\s*,?\s*(?:and\s+)?y\s*[=:]\s*" + _NUM)
_VAR = re.compile(r"\b\w*(?:rel|REL|offset|OFFSET)\w*\s*=\s*\(\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*\)")
_EXPLICIT = re.compile(
    r"(?:i\.e\.|minus (?:the )?(?:gripper|grasp point)(?:'s grasp point| tip)?\s*(?:is|=)|offset\s*(?:is|of|=)|difference\s*is|=)\s*:?\s*\(\s*"
    + _NUM + r"\s*,\s*" + _NUM + r"\s*\)"
)
_UNITS = r"\s*(?:grid\s+|image\s+)?(?:units?|px|pixels?)?\s*"
_WORDS = re.compile(r"(\d+)" + _UNITS + r"(left|right)(?:\s+of)?\s*(?:,|and|,\s*and)\s*(\d+)" + _UNITS + r"(above|below|up|down)\b")
_BINS = ((0, 25), (25, 50), (50, 100), (100, 200), (200, 5000))


def _pairs(text: str) -> list[tuple[int, int, tuple[float, float]]]:
    out = []
    for m in _PAIR.finditer(text):
        g = m.groups()
        xy = (float(g[0]), float(g[1])) if g[0] is not None else (float(g[2]), float(g[3]))
        if max(abs(xy[0]), abs(xy[1])) < 2:
            continue  # a workspace position in metres, not image coordinates
        out.append((m.start(), m.end(), xy))
    return out


def _first_pair(text: str) -> tuple[float, float] | None:
    p = _pairs(text)
    return p[0][2] if p else None


def _plan(text: str) -> str:
    return text.split("```")[0]


def parse_target(text: str) -> tuple[float, float] | None:
    """The first pair of the plan whose clause does not name a gripper or arm."""
    plan = _plan(text)
    last = 0
    for start, end, xy in _pairs(plan):
        clause = re.split(r"[.;!?\n]\s", plan[last:start])[-1].lower()
        last = end
        if re.search(r"i\.e\.|minus|offset|units|difference", clause + plan[max(0, start - 20) : start]):
            continue  # an offset answered in place of the position
        if min(xy) >= 0 and not re.search(r"gripper|grasp|\barm\b|\bleft\b|\bright\b", clause):
            return xy
    return None


def parse_grippers(text: str, arm: str) -> tuple[float, float] | None:
    """The named arm's grasp point in a plan. A pair belongs to an arm named right after it ("(653, 628) (right
    arm)", "x=697, y=562 (right)"), else to the last arm named since the previous pair ("the right gripper at
    x=701, y=443"); with no arm named anywhere, the one pair said to be a gripper's."""
    plan = _plan(text)
    last = 0
    for start, end, xy in _pairs(plan):
        after = re.match(r"\s*\((left|right)\b", plan[end : end + 20], re.I)
        before = re.findall(r"\b(left|right)\b", plan[last:start], re.I)
        last = end
        label = after.group(1).lower() if after else (before[-1].lower() if before else None)
        if label == arm and min(xy) >= 0:
            return xy
    other = "right" if arm == "left" else "left"
    if not re.search(rf"\b{other}\b", plan, re.I):
        return next((xy for xy, label in _labelled_pairs(plan) if label == "gripper"), None)
    return None


def _labelled_pairs(plan: str) -> list[tuple[tuple[float, float], str]]:
    """Every non-negative pair of a plan, labelled "gripper" or "other": by the words right after it when they
    start with "for"/"as" ("(646, 608) for the right gripper"), else by its clause before it."""
    pairs = _pairs(plan)
    out = []
    last = 0
    for k, (start, end, xy) in enumerate(pairs):
        before = re.split(r"[.;!?\n]\s", plan[last:start])[-1].lower()
        nxt = pairs[k + 1][0] if k + 1 < len(pairs) else len(plan)
        after = re.split(r"[.;!?\n]", plan[end:nxt])[0].lower()
        last = end
        if min(xy) < 0 or re.search(r"i\.e\.|minus|offset|difference", before + plan[max(0, start - 20) : start]):
            continue
        ctx = after if re.match(r"\s*(?:for|as)\b", after) else before
        out.append((xy, "gripper" if re.search(r"gripper|grasp point", ctx) else "other"))
    return out


def parse_cell_absolutes(text: str) -> tuple[tuple | None, tuple | None]:
    """(gripper, target) absolute readings in a plan: the first pair labelled gripper and the first other one."""
    grip = tgt = None
    for xy, label in _labelled_pairs(_plan(text)):
        if label == "gripper":
            grip = grip or xy
        elif tgt is None:
            tgt = xy
    return grip, tgt


def parse_offset(text: str) -> tuple[tuple[float, float] | None, str | None]:
    """A stated offset (code variable, an explicit "i.e. (dx, dy)", a leading pair, words), else two absolutes
    subtracted; returns (offset, how it was read)."""
    m = _VAR.search(text)
    if m:
        return (float(m.group(1)), float(m.group(2))), "stated"
    plan = _plan(text)
    m = _EXPLICIT.search(plan)
    if m:
        return (float(m.group(1)), float(m.group(2))), "stated"
    lead = _pairs(plan.lstrip()[:40])
    if lead and lead[0][0] == 0:
        return lead[0][2], "stated"
    w = _WORDS.search(plan)
    if w:
        dx = float(w.group(1)) * (1 if w.group(2) == "right" else -1)
        dy = float(w.group(3)) * (1 if w.group(4) in ("down", "below") else -1)
        return (dx, dy), "stated"
    g, t = parse_cell_absolutes(text)
    if g and t:
        return (t[0] - g[0], t[1] - g[1]), "absolutes"
    return None, None


def _rank(v: np.ndarray) -> np.ndarray:
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    return r


def _sp(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return round(float(np.corrcoef(_rank(a), _rank(b))[0, 1]), 3)


def stats(pairs: list[tuple[Any, Any]], n_asked: int | None = None) -> dict[str, Any]:
    if not pairs:
        return {"n": 0, "asked": n_asked}
    est = np.array([p[0] for p in pairs], float)
    tru = np.array([p[1] for p in pairs], float)
    ne, nt = np.hypot(est[:, 0], est[:, 1]), np.hypot(tru[:, 0], tru[:, 1])
    cos = (est * tru).sum(1) / np.maximum(ne * nt, 1e-9)
    err = np.hypot(*(est - tru).T)
    out = {
        "n": len(pairs),
        "asked": n_asked,
        "spearman_dist": _sp(nt, ne),
        "spearman_dx": _sp(tru[:, 0], est[:, 0]),
        "spearman_dy": _sp(tru[:, 1], est[:, 1]),
        "right_direction": round(float((cos > 0.5).mean()), 3),
        "err_median": round(float(np.median(err)), 1),
        "est_dist_median": round(float(np.median(ne)), 1),
        "true_dist_median": round(float(np.median(nt)), 1),
    }
    out["by_true_dist"] = {}
    for lo, hi in _BINS:
        m = (nt >= lo) & (nt < hi)
        if m.sum():
            out["by_true_dist"][f"{lo}-{hi}"] = {
                "n": int(m.sum()),
                "err_median": round(float(np.median(err[m])), 1),
                "est_dist_median": round(float(np.median(ne[m])), 1),
                "right_direction": round(float((cos[m] > 0.5).mean()), 3),
                "spearman_dist": _sp(nt[m], ne[m]),
            }
    return out


def _truth_offset(r: dict[str, Any]) -> list[float]:
    t = r["truth"]
    if r["variant"] == "q-off-wrist":
        return [t["wrist_target"][0] - t["wrist_gripper"][0], t["wrist_target"][1] - t["wrist_gripper"][1]]
    return t["offset"]


def _estimate(r: dict[str, Any]) -> tuple[list[float] | None, str | None]:
    o, kind = parse_offset(r["reply"])
    if o is not None and r.get("crop_units") == "crop":
        o = (o[0] * (r["crop"][2] - r["crop"][0]) / 1000.0, o[1] * (r["crop"][3] - r["crop"][1]) / 1000.0)
    return (list(o) if o is not None else None), kind


def prev_truths(states: Path) -> dict[str, dict[str, Any]]:
    """Per scene: the truth of the previous observation's top image (the one h-prev shows)."""
    out = {}
    for d in (states / "scenes").iterdir():
        f = d / "trace" / "episode.json"
        if not f.exists():
            continue
        ep = json.loads(f.read_text())
        turns = ep.get("turns") or []
        truths = []
        for t in turns:
            truths += ((t.get("policy_output") or {}).get("teacher") or {}).get("image_truth") or []
        if len(truths) >= 1:
            out[d.name] = truths[-1]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--replies", required=True, type=Path)
    p.add_argument("--states", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    replies = [json.loads(line) for line in args.replies.read_text().splitlines()]
    by_key: dict[tuple, dict[str, dict]] = defaultdict(dict)  # (model, scene, state) -> variant -> reply
    for r in replies:
        by_key[(r["model"], r["scene"], r["state"])][r["variant"]] = r
    models = sorted({r["model"] for r in replies})
    variants = sorted({r["variant"] for r in replies if r["ask"] in ("offset", "cell")})
    result: dict[str, Any] = {"models": models, "offset": {}, "implied": {}, "swap": {}, "by_hover": {}, "visibility": {}}
    for model in models:
        res, imp, hov, vis = {}, {}, {}, {}
        rows = [r for r in replies if r["model"] == model]
        for v in variants:
            rs = [r for r in rows if r["variant"] == v]
            pairs, kinds = [], defaultdict(int)
            for r in rs:
                est, kind = _estimate(r)
                if est is not None:
                    pairs.append((est, _truth_offset(r)))
                    kinds[kind] += 1
            res[v] = {**stats(pairs, len(rs)), "parsed_as": dict(kinds)}
            # H3 on the same replies: the stated offset vs the subtraction of the absolutes stated beside it
            st_pairs, ab_pairs = [], []
            for r in rs:
                o, kind = parse_offset(r["reply"])
                g, t = parse_cell_absolutes(r["reply"])
                if kind == "stated" and g and t and r["variant"] != "q-off-wrist" and not r.get("crop"):
                    st_pairs.append((list(o), _truth_offset(r)))
                    ab_pairs.append(([t[0] - g[0], t[1] - g[1]], _truth_offset(r)))
            if len(st_pairs) >= 20:
                res[v]["same_reply_stated"] = {k: x for k, x in stats(st_pairs).items() if k != "by_true_dist"}
                res[v]["same_reply_subtracted"] = {k: x for k, x in stats(ab_pairs).items() if k != "by_true_dist"}
        for name, (tv, gv) in {"q": ("q-tgt", "q-grip"), "q-hi": ("q-tgt-hi", "q-grip-hi"), "h": ("h-tgt", "h-grip")}.items():
            pairs, grip_err, tgt_err = [], [], []
            for (m, _s, _st), vs in by_key.items():
                if m != model or tv not in vs or gv not in vs:
                    continue
                r = vs[tv]
                t = parse_target(vs[tv]["reply"])
                g = parse_grippers(vs[gv]["reply"], r["arm"])
                if t:
                    tgt_err.append(math.dist(t, r["truth"]["target"]))
                if g:
                    grip_err.append(math.dist(g, r["truth"]["gripper"]))
                if t and g:
                    pairs.append(([t[0] - g[0], t[1] - g[1]], r["truth"]["offset"]))
            imp[name] = {
                **stats(pairs),
                "target_err_median": round(float(np.median(tgt_err)), 1) if tgt_err else None,
                "gripper_err_median": round(float(np.median(grip_err)), 1) if grip_err else None,
            }
        for band in ("hover2.5", "hover5", "hover10", "carry"):
            hov[band] = {}
            for v in ("q-off", "q-off-hi", "q-off-crop-s", "h-full"):
                pairs = []
                for r in rows:
                    if r["variant"] == v and r["hover"] == band:
                        est, _ = _estimate(r)
                        if est is not None:
                            pairs.append((est, _truth_offset(r)))
                s = stats(pairs)
                hov[band][v] = {k: s.get(k) for k in ("n", "spearman_dist", "right_direction", "err_median")}
        for label, cond in (("visible<0.5", lambda r: (r["visible_share"] or 0) < 0.5), ("visible>=0.5", lambda r: (r["visible_share"] or 0) >= 0.5)):
            vis[label] = {}
            for v in ("q-off", "q-off-wrist", "h-full"):
                pairs = []
                for r in rows:
                    if r["variant"] == v and cond(r):
                        est, _ = _estimate(r)
                        if est is not None:
                            pairs.append((est, _truth_offset(r)))
                s = stats(pairs)
                vis[label][v] = {k: s.get(k) for k in ("n", "spearman_dist", "right_direction", "err_median")}
        # swap tests: does the answer move when only the image changes?
        sw = {}
        for v, base in (("h-prev", "h-full"), ("h-donor", "h-full"), ("h-grip-prev", "h-grip"), ("h-redact", "h-full")):
            deltas, same, toward = [], 0, []
            n = 0
            for (m, _s, _st), vs in by_key.items():
                if m != model or v not in vs or base not in vs:
                    continue
                if v.startswith("h-grip"):
                    a = parse_grippers(vs[base]["reply"], vs[base]["arm"])
                    b = parse_grippers(vs[v]["reply"], vs[v]["arm"])
                else:
                    a, _ = _estimate(vs[base])
                    b, _ = _estimate(vs[v])
                if a is None or b is None:
                    continue
                n += 1
                d = math.dist(a, b)
                deltas.append(d)
                same += d < 1e-9
                if v == "h-donor":
                    dt = vs[v].get("donor_truth", {}).get("offset")
                    own = vs[v]["truth"]["offset"]
                    if dt:
                        toward.append(math.dist(b, dt) < math.dist(b, own))
            sw[f"{v}_vs_{base}"] = {
                "n": n,
                "answer_change_median": round(float(np.median(deltas)), 1) if deltas else None,
                "identical_share": round(same / n, 3) if n else None,
                **({"closer_to_donor_truth": round(float(np.mean(toward)), 3)} if toward else {}),
            }
        # true change of the image between the swapped and own image (gripper truth moves)
        result["offset"][model], result["implied"][model] = res, imp
        result["by_hover"][model], result["visibility"][model], result["swap"][model] = hov, vis, sw
    if args.states:
        pt = prev_truths(args.states)
        moves = []
        for r in replies:
            if r["variant"] == "h-grip" and r["model"] == models[0] and r["scene"] in pt:
                g0 = pt[r["scene"]]["tools"][r["arm"]]
                moves.append(math.dist(g0, r["truth"]["gripper"]))
        result["swap_reference"] = {
            "true_gripper_shift_prev_vs_own_median": round(float(np.median(moves)), 1) if moves else None
        }
    occl = defaultdict(list)
    for r in replies:
        if r["model"] == models[0] and r["variant"] == "q-off":
            occl[r["hover"]].append((r["visible_share"], r["top_centre_visible"], r["dist_cm"]))
    result["occlusion"] = {
        band: {
            "states": len(v),
            "visible_share_median": round(float(np.median([x[0] for x in v if x[0] is not None])), 3),
            "top_centre_visible": round(float(np.mean([x[1] for x in v])), 3),
            "under_half_visible": round(float(np.mean([(x[0] or 0) < 0.5 for x in v])), 3),
            "under_half_visible_within_5cm": round(float(np.mean([(x[0] or 0) < 0.5 for x in v if x[2] < 5])), 3)
            if any(x[2] < 5 for x in v)
            else None,
        }
        for band, v in occl.items()
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    lines = ["| variant | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for v in variants:
        cells = []
        for m in models:
            s = result["offset"][m][v]
            cells.append(
                f"{s.get('spearman_dist')} / {s.get('right_direction')} / {s.get('err_median')} ({s['n']}/{s.get('asked')})"
            )
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    for name in ("q", "q-hi", "h"):
        cells = []
        for m in models:
            s = result["implied"][m][name]
            cells.append(f"{s.get('spearman_dist')} / {s.get('right_direction')} / {s.get('err_median')} ({s['n']})")
        lines.append(f"| implied {name} (tgt - grip) | " + " | ".join(cells) + " |")
    print("\n".join(lines))
    print("score_done", flush=True)


if __name__ == "__main__":
    main()
