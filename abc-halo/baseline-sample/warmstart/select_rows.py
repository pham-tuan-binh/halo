#!/usr/bin/env python
"""Write a subset of SFT row files by column values, optionally a seeded sample, for one ablation arm.

    python abc-halo/baseline-sample/warmstart/select_rows.py --out arm.jsonl \
        --rows train.jsonl --where reading_source=true --where row_kind=episode \
        [--rows perception.jsonl --where-not question=offset --sample 3616] [--seed 0]

Each ``--rows`` starts a source; the ``--where key=v1,v2``, ``--where-not key=v1,v2`` and ``--sample N`` that
follow apply to it (a row is kept when every where-key matches one of its values and no where-not key does;
values compare as lower-case strings; ``--sample`` draws N kept rows with ``--seed``).
Sources are concatenated into ``--out``. Prints ``select_done`` with the counts. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def _sources(argv: list[str]) -> list[dict]:
    sources: list[dict] = []
    it = iter(argv)
    for arg in it:
        if arg == "--rows":
            sources.append({"path": Path(next(it)), "where": {}, "where_not": {}, "sample": None})
        elif arg == "--where":
            key, _, values = next(it).partition("=")
            sources[-1]["where"][key] = set(values.split(","))
        elif arg == "--where-not":
            key, _, values = next(it).partition("=")
            sources[-1]["where_not"][key] = set(values.split(","))
        elif arg == "--sample":
            sources[-1]["sample"] = int(next(it))
    return sources


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=0)
    args, rest = p.parse_known_args()
    sources = _sources(rest)
    if not sources:
        sys.exit("give at least one --rows")
    rng = random.Random(args.seed)
    lines, counts = [], []
    for src in sources:
        kept = []
        for line in src["path"].read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if all(str(row.get(k)).lower() in v for k, v in src["where"].items()) and not any(
                str(row.get(k)).lower() in v for k, v in src["where_not"].items()
            ):
                kept.append(line)
        if src["sample"] is not None:
            if src["sample"] > len(kept):
                sys.exit(f"{src['path']}: --sample {src['sample']} > {len(kept)} kept rows")
            kept = rng.sample(kept, src["sample"])
        counts.append(f"{src['path'].name}:{len(kept)}")
        lines += kept
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"select_done rows={len(lines)} sources={','.join(counts)} out={args.out}")


if __name__ == "__main__":
    main()
