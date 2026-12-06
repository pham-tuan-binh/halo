#!/usr/bin/env python
"""Build an SFT mix from row files: each source a file, optional key=value filters and a row count.

    python abc-halo/infra/sft/mix_rows.py --out mix/train.jsonl --seed 0 \
        --source "v6/scratch/sft-c3/train.jsonl" \
        --source "v6/goal/sft-c3/train.jsonl" \
        --source "v5/scratch-c3/sft-c3/perception.jsonl|target_mode=carried,question=target|4000"

A source is ``path[|filters[|count]]``: filters are comma-separated ``key=value`` (``value`` may be ``a/b``
for either; a dotted key reads into a dict column, e.g. ``tags.stop=evidence``; ``key@file`` keeps rows whose
value is a line of ``file``, e.g. ``episode@ids.txt``); count is a number of rows
drawn without replacement (seeded), or ``all``. Rows are written as they are (image paths unchanged) with a
``mix_source`` column; ``<out>.json`` records every source's filter, available and drawn rows. Standard library.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def _get(row: dict, key: str):
    value = row
    for part in key.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--source", action="append", required=True)
    a = p.parse_args()
    rng = random.Random(a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"seed": a.seed, "sources": []}
    total = 0
    with open(a.out, "w") as f:
        for spec in a.source:
            path, _, rest = spec.partition("|")
            filt, _, count = rest.partition("|")
            conds, member = [], []
            for c in (c for c in filt.split(",") if c):
                if "@" in c and "=" not in c:  # key@file: the value is one of the file's lines
                    key, _, ids = c.partition("@")
                    member.append((key, set(Path(ids).read_text().split())))
                else:
                    conds.append(c.split("=", 1))
            rows = []
            for line in open(path):
                row = json.loads(line)
                if all(str(_get(row, k)) in v.split("/") for k, v in conds) and all(
                    str(_get(row, k)) in ids for k, ids in member
                ):
                    rows.append(line)
            n = len(rows) if count in ("", "all") else min(int(count), len(rows))
            drawn = rng.sample(rows, n)
            for line in drawn:
                row = json.loads(line)
                row["mix_source"] = spec
                f.write(json.dumps(row) + "\n")
            total += n
            report["sources"].append({"source": spec, "available": len(rows), "drawn": n})
    report["rows"] = total
    Path(str(a.out) + ".json").write_text(json.dumps(report, indent=1))
    print("mix " + json.dumps(report))


if __name__ == "__main__":
    main()
