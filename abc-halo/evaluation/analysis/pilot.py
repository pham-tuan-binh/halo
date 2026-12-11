#!/usr/bin/env python
"""Before/after table of the GRPO pilot from ``rollouts.py`` eval runs on the same eval rows.

    python abc-halo/experiments/grpo-pilot/analyze.py <out>/eval/base <out>/eval/step20 <out>/eval/step60 \\
        --json abc-halo/experiments/grpo-pilot/eval.json

Per run and rung (and pooled): pass rate, mean objective, non-zero share, final distance of the
best grasp point to the target (mean and median, cm), valid-cell rate, each with a 95 % bootstrap
interval that resamples eval rows (an eval row's samples stay together). Against the first run
(the base), a paired bootstrap of the difference over the shared rows.

Shortcut check (a blind parking pose scores 0.13-0.14 on these rungs, signal README): for the arm
that ends closest to the target, the spread of its final xy over episodes, the least-squares fit of
its final xy on the target's xy (slope and R^2: a policy that goes where the target is has slope ~1,
a parking policy ~0), and the share of episodes with an arm within 5 cm (xy) of the best fixed pose
(0.40, +-0.30).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

PARK_XY = ((0.40, 0.30), (0.40, -0.30))
BOOT = 2000


def _episodes(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "episodes.jsonl").read_text().splitlines() if x.strip()]


def _per_episode(e: dict) -> dict:
    rm = e.get("rung_metrics") or {}
    cells = e.get("cells") or {}
    out = {
        "row": e["group"],
        "rung": e["task"].rsplit(".", 1)[-1],
        "family": e["task"].split(".", 1)[0],
        "pass": float(bool(e["success"])),
        "objective": float(e["objective"] or 0.0),
        "ok_cells": cells.get("ok", 0),
        "cells": sum(cells.values()),
        "dist_cm": None,
        "tool": None,
        "target": None,
        "parked": None,
    }
    if rm.get("tool_distance_m") and rm.get("tools_m") and rm.get("target_box_m"):
        out["dist_cm"] = 100 * rm["tool_distance_m"]["any"]
        lo, hi = (np.array(v) for v in rm["target_box_m"]["any"])
        target = (lo + hi) / 2
        tools = {a: np.array(p) for a, p in rm["tools_m"].items()}
        arm = min(tools, key=lambda a: np.linalg.norm(tools[a][:2] - target[:2]))
        out["tool"], out["target"] = tools[arm][:2].tolist(), target[:2].tolist()
        out["parked"] = float(
            any(np.linalg.norm(t[:2] - np.array(p)) < 0.05 for t in tools.values() for p in PARK_XY)
        )
    return out


def _stats(eps: list[dict]) -> dict:
    d = [e["dist_cm"] for e in eps if e["dist_cm"] is not None]
    return {
        "pass": np.mean([e["pass"] for e in eps]),
        "objective": np.mean([e["objective"] for e in eps]),
        "nonzero": np.mean([e["objective"] > 0 for e in eps]),
        "dist_mean_cm": np.mean(d) if d else float("nan"),
        "dist_median_cm": float(np.median(d)) if d else float("nan"),
        "valid_cell_rate": sum(e["ok_cells"] for e in eps) / max(1, sum(e["cells"] for e in eps)),
    }


def _by_row(eps: list[dict]) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = defaultdict(list)
    for e in eps:
        rows[e["row"]].append(e)
    return rows


def _boot(rows: dict[str, list[dict]], keys: list[str], rng: random.Random) -> dict[str, list[float]]:
    """Percentile intervals of _stats over row resamples."""
    draws = defaultdict(list)
    for _ in range(BOOT):
        sample = [e for k in rng.choices(keys, k=len(keys)) for e in rows[k]]
        for name, v in _stats(sample).items():
            draws[name].append(v)
    return {n: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for n, v in draws.items()}


def _paired(base: dict, run: dict, keys: list[str], rng: random.Random) -> dict:
    diffs = defaultdict(list)
    for _ in range(BOOT):
        pick = rng.choices(keys, k=len(keys))
        a = _stats([e for k in pick for e in base[k]])
        b = _stats([e for k in pick for e in run[k]])
        for n in a:
            diffs[n].append(b[n] - a[n])
    a = _stats([e for k in keys for e in base[k]])
    b = _stats([e for k in keys for e in run[k]])
    return {
        n: {
            "delta": float(b[n] - a[n]),
            "ci": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))],
        }
        for n, v in diffs.items()
    }


def _shortcut(eps: list[dict]) -> dict:
    pts = [(e["tool"], e["target"]) for e in eps if e["tool"] is not None]
    if len(pts) < 3:
        return {}
    tool = np.array([p[0] for p in pts])
    target = np.array([p[1] for p in pts])
    fit = {}
    for i, axis in enumerate("xy"):
        x, y = target[:, i], tool[:, i]
        slope, icept = np.polyfit(x, y, 1)
        r2 = 1 - np.sum((y - (slope * x + icept)) ** 2) / max(1e-12, np.sum((y - y.mean()) ** 2))
        fit[axis] = {"slope": float(slope), "r2": float(r2)}
    return {
        "n": len(pts),
        "final_xy_std_cm": (100 * tool.std(axis=0)).round(1).tolist(),
        "target_xy_std_cm": (100 * target.std(axis=0)).round(1).tolist(),
        "fit_final_on_target": fit,
        "parked_share": float(np.mean([e["parked"] for e in eps if e["parked"] is not None])),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", type=Path, help="eval run dirs; the first is the reference")
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    rng = random.Random(0)
    data = {r.name: [_per_episode(e) for e in _episodes(r) if not e.get("invalid")] for r in args.runs}
    invalid = {r.name: sum(bool(e.get("invalid")) for e in _episodes(r)) for r in args.runs}
    ref = args.runs[0].name
    table = []
    for rung in ("reach_above", "reach", "all"):
        for name, eps in data.items():
            sel = [e for e in eps if rung == "all" or e["rung"] == rung]
            if not sel:
                continue
            rows = _by_row(sel)
            keys = sorted(rows)
            entry = {
                "run": name,
                "rung": rung,
                "episodes": len(sel),
                "rows": len(keys),
                "invalid": invalid[name],
                **{k: float(v) for k, v in _stats(sel).items()},
                "ci": _boot(rows, keys, rng),
                "shortcut": _shortcut(sel),
            }
            if name != ref:
                base_rows = _by_row([e for e in data[ref] if rung == "all" or e["rung"] == rung])
                shared = sorted(set(keys) & set(base_rows))
                entry["vs_" + ref] = _paired(base_rows, rows, shared, rng)
            table.append(entry)

    def ci(e: dict, k: str, scale: float = 1.0, fmt: str = "{:.3f}") -> str:
        lo, hi = e["ci"][k]
        return f"{fmt.format(e[k] * scale)} [{fmt.format(lo * scale)}, {fmt.format(hi * scale)}]"

    print(
        "| run | rung | episodes | pass | mean objective | non-zero | final dist mean cm | "
        "median cm | valid-cell | Δobjective vs ref [95 %] | Δpass vs ref [95 %] |"
    )
    print("|---" * 11 + "|")
    for e in table:
        d = e.get("vs_" + ref)
        dobj = f"{d['objective']['delta']:+.3f} [{d['objective']['ci'][0]:+.3f}, {d['objective']['ci'][1]:+.3f}]" if d else "-"
        dpass = f"{d['pass']['delta']:+.3f} [{d['pass']['ci'][0]:+.3f}, {d['pass']['ci'][1]:+.3f}]" if d else "-"
        print(
            f"| {e['run']} | {e['rung']} | {e['episodes']} | {ci(e, 'pass')} | {ci(e, 'objective')} | "
            f"{ci(e, 'nonzero', fmt='{:.2f}')} | {ci(e, 'dist_mean_cm', fmt='{:.1f}')} | "
            f"{e['dist_median_cm']:.1f} | {e['valid_cell_rate']:.2f} | {dobj} | {dpass} |"
        )
    print("\n| run | rung | final xy std cm | target xy std cm | slope x / y | R^2 x / y | parked share |")
    print("|---" * 7 + "|")
    for e in table:
        s = e["shortcut"]
        if not s:
            continue
        f = s["fit_final_on_target"]
        print(
            f"| {e['run']} | {e['rung']} | {s['final_xy_std_cm']} | {s['target_xy_std_cm']} | "
            f"{f['x']['slope']:.2f} / {f['y']['slope']:.2f} | {f['x']['r2']:.2f} / {f['y']['r2']:.2f} | "
            f"{s['parked_share']:.2f} |"
        )
    if args.json:
        args.json.write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
