#!/usr/bin/env python
"""Episodes whose rows equal a reference row set, message for message (image roots ignored).

    python abc-halo/infra/sft/match_rows.py --rows sft-v2/train.jsonl --reference percept/rows.jsonl \
        --where reading_source=true --subset sft-v2/train.jsonl sft-c3/train.jsonl --suffix matched-true

A regenerated set can drift from the one a reference adapter trained on (a renderer that differs
by a pixel changes an aided marker reading). The matched episodes are the ones whose every row is
identical and whose row count agrees; ``--subset`` files are filtered to them (written next to each
input as ``<stem>-<suffix>.jsonl``), so two renders of the same episodes can be compared with only
the contract differing. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

_IMAGE_ROOT = re.compile(r'"/[^"]*?/images/')


def _rows(path: Path, where: dict[str, str]) -> dict[str, dict[str, str]]:
    """episode -> {row id: messages with image roots normalised}."""
    out: dict[str, dict[str, str]] = defaultdict(dict)
    for line in path.open():
        row = json.loads(line)
        if any(str(row.get(k)) != v for k, v in where.items()):
            continue
        out[row["episode"]][row["id"]] = _IMAGE_ROOT.sub('"IMG/', row["messages"])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", required=True, help="per-turn rows of the regenerated set")
    p.add_argument("--reference", required=True, help="per-turn rows the reference trained on")
    p.add_argument("--where", nargs="*", default=[], help="key=value filters on both sets")
    p.add_argument(
        "--subset", nargs="*", default=[], help="row files to filter to the matched episodes"
    )
    p.add_argument("--suffix", default="matched")
    args = p.parse_args()
    where = dict(w.split("=", 1) for w in args.where)
    mine, ref = _rows(Path(args.rows), where), _rows(Path(args.reference), where)
    matched = sorted(e for e in mine.keys() & ref.keys() if mine[e] == ref[e])
    report = {
        "episodes": len(mine),
        "reference_episodes": len(ref),
        "shared_episodes": len(mine.keys() & ref.keys()),
        "matched_episodes": len(matched),
        "matched_reference_rows": sum(len(ref[e]) for e in matched),
        "where": where,
    }
    keep = set(matched)
    for path in map(Path, args.subset):
        lines = [line for line in path.open() if json.loads(line)["episode"] in keep]
        target = path.with_name(f"{path.stem}-{args.suffix}.jsonl")
        target.write_text("".join(lines))
        report[str(target)] = len(lines)
    out = Path(args.rows).with_name(f"match-{args.suffix}.json")
    out.write_text(json.dumps({**report, "episodes_matched": matched}, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
