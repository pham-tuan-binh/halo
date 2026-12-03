#!/usr/bin/env python
"""Variants table of the signal study: one row per (run, rung) from ``rollouts.py`` records.

    python baseline-sample/signal/summarize.py baseline-sample/signal/results/v0 baseline-sample/signal/results/v2f7

Columns: valid episodes, passes, non-zero objectives, groups (of 8) with reward variance,
mean objective, valid-cell rate (ok cells over all cells), row tokens per episode (last
prompt + last completion, the trainer's row length: median and max), completion tokens
per episode, turns, wall seconds per episode (median), and the final grasp-point distance
to the target segment (median, cm) when the run recorded rung metrics.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path


def _rows(run: Path) -> list[dict]:
    return [
        json.loads(line)
        for f in sorted(glob.glob(str(run / "episodes*.jsonl")))
        for line in open(f)
        if line.strip()
    ]


def summarize(run: Path) -> list[dict]:
    out = []
    by_rung: dict[str, list[dict]] = defaultdict(list)
    for e in _rows(run):
        by_rung[e["task"].rsplit(".", 1)[-1]].append(e)
    for rung in ("reach_above", "reach"):
        eps = [e for e in by_rung.get(rung, []) if not e.get("invalid")]
        if not eps:
            continue
        groups: dict[str, list[float]] = defaultdict(list)
        for e in eps:
            groups[e["group"]].append(float(e["objective"] or 0.0))
        cells = defaultdict(int)
        for e in eps:
            for k, v in (e.get("cells") or {}).items():
                cells[k] += v
        rows = [
            u[-1]["prompt_tokens"] + u[-1]["completion_tokens"]
            for u in (e["usage"] for e in eps)
            if u
        ]
        dist = [e["rung_metrics"]["tool_distance_m"]["any"] for e in eps if e.get("rung_metrics")]
        out.append(
            {
                "run": run.name,
                "rung": rung,
                "valid": len(eps),
                "invalid": len(by_rung[rung]) - len(eps),
                "passes": sum(bool(e["success"]) for e in eps),
                "nonzero": sum(float(e["objective"] or 0.0) > 0 for e in eps),
                "groups_with_variance": sum(
                    len(v) > 1 and max(v) > min(v) for v in groups.values()
                ),
                "groups": len(groups),
                "mean_objective": statistics.mean(float(e["objective"] or 0.0) for e in eps),
                "valid_cell_rate": cells["ok"] / max(1, sum(cells.values())),
                "row_tokens_median": statistics.median(rows) if rows else None,
                "row_tokens_max": max(rows) if rows else None,
                "completion_tokens": statistics.median(
                    sum(t["completion_tokens"] for t in e["usage"]) for e in eps
                ),
                "turns": statistics.mean(e["turns"] for e in eps),
                "wall_s": statistics.median(e["wall_s"] for e in eps),
                "final_distance_cm": 100 * statistics.median(dist) if dist else None,
            }
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    table = [row for run in args.runs for row in summarize(run)]
    print(
        "| run | rung | valid | passes | non-zero | groups with variance | mean objective | "
        "valid-cell rate | row tokens median / max | completion tokens | turns | wall s | "
        "final distance cm |"
    )
    print("|---" * 13 + "|")
    for r in table:
        dist = "-" if r["final_distance_cm"] is None else f"{r['final_distance_cm']:.1f}"
        print(
            f"| {r['run']} | {r['rung']} | {r['valid']} | {r['passes']}/{r['valid']} | "
            f"{r['nonzero']} | {r['groups_with_variance']}/{r['groups']} | "
            f"{r['mean_objective']:.3f} | {r['valid_cell_rate']:.2f} | "
            f"{r['row_tokens_median']:.0f} / {r['row_tokens_max']} | {r['completion_tokens']:.0f} | "
            f"{r['turns']:.1f} | {r['wall_s']:.0f} | {dist} |"
        )
    if args.json:
        args.json.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
