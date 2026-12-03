#!/usr/bin/env python
"""Rung reference success with and without depth, per condition, on the same seeds.

    python baseline-sample/depth/summarize_rungs.py --rows baseline-sample/depth/results/rungs.jsonl

Counts are over seeds a script can ground (``resolvable``: positional designators or a
lone label) and that every listed condition ran. Prints one markdown table per rung
(scene x preset cells as ``successes/seeds``) and a paired summary against
``minimal``: seeds that only one condition solves.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

_SCENES = ("bottle_throw", "handover", "grab_from_clutter", "put_relative", "spell_cat")


def _condition(row: dict) -> str:
    return row["policy"] + (f":{row['depth_source']}" if row.get("depth_source") else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.rows.read_text().splitlines()]
    by_key: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if r["resolvable"]:
            key = (r["rung"], r["perturbation"], r["scene"], r["seed"])
            by_key[key][_condition(r)] = r
    conditions = sorted({_condition(r) for r in rows}, key=lambda c: (c != "minimal", c))
    complete = {k: v for k, v in by_key.items() if all(c in v for c in conditions)}
    for rung in ("reach_above", "reach"):
        print(f"\n`{rung}`\n")
        print("| Condition | Preset | " + " | ".join(_SCENES) + " | all | mean objective |")
        print("|" + " --- |" * (len(_SCENES) + 4))
        for preset in ("mild", "strong"):
            for cond in conditions:
                cells, total, n_all, objective = [], 0, 0, 0.0
                for scene in _SCENES:
                    hits = [
                        v[cond]
                        for (rg, pr, sc, _), v in complete.items()
                        if (rg, pr, sc) == (rung, preset, scene)
                    ]
                    succ = sum(bool(h["success"]) for h in hits)
                    cells.append(f"{succ}/{len(hits)}")
                    total += succ
                    n_all += len(hits)
                    objective += sum(float(h["objective"] or 0.0) for h in hits)
                mean = objective / n_all if n_all else 0.0
                print(
                    f"| {cond} | {preset} | "
                    + " | ".join(cells)
                    + f" | {total}/{n_all} | {mean:.3f} |"
                )
    print("\nPaired against minimal (same rung, preset, scene, seed):\n")
    for cond in conditions:
        if cond == "minimal":
            continue
        only_cond = sum(
            bool(v[cond]["success"]) and not v["minimal"]["success"] for v in complete.values()
        )
        only_min = sum(
            bool(v["minimal"]["success"]) and not v[cond]["success"] for v in complete.values()
        )
        print(f"- {cond}: solves {only_cond} seeds minimal misses, misses {only_min} it solves")


if __name__ == "__main__":
    main()
