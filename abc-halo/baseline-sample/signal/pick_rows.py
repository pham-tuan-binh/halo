#!/usr/bin/env python
"""Pick a balanced set of rung groups from ``make_dataset.py`` rows: the first N rows per
family and rung (bottle_placement and bottle_throw count as one family), skipping rows that
another file already uses.

    python baseline-sample/signal/pick_rows.py rows/train-g202.jsonl --per-family 6 \\
        --exclude rows/iter20.jsonl --out rows/val60.jsonl

Expect ``--out`` with up to 2 x 5 x N rows (reach_above and reach, five families).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

_RUNGS = ("reach_above", "reach")


def _family(row: dict) -> str:
    return "bottles" if row["task"].startswith("bottle") else row["task"].split(".")[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("rows", type=Path)
    p.add_argument("--per-family", type=int, default=6)
    p.add_argument("--exclude", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    used = {
        (r["task"], r["seed"])
        for f in args.exclude
        for r in map(json.loads, f.read_text().splitlines())
    }
    out = []
    for rung in _RUNGS:
        taken: Counter[str] = Counter()
        for r in rows:
            if r.get("rung") != rung or (r["task"], r["seed"]) in used:
                continue
            if taken[_family(r)] < args.per_family:
                taken[_family(r)] += 1
                out.append(r)
        print(f"rung={rung} per_family={dict(taken)}")
    args.out.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"wrote rows={len(out)} path={args.out}")


if __name__ == "__main__":
    main()
