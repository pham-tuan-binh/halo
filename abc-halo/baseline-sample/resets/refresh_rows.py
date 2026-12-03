#!/usr/bin/env python
"""Rebuild the ``reset`` state of every row of a rows file from (task, seed, perturbation, type,
index), e.g. after the snapshot format changes. Generation is deterministic, so the
parameters must come out unchanged; a row whose parameters differ raises.

    ABC_ROOT=... uv run python baseline-sample/resets/refresh_rows.py baseline-sample/resets/rows/study.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from abc_rl.resets.generate import Rejection, ResetGenerator


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("rows", type=Path)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    todo = sorted(
        (i for i, r in enumerate(rows) if r.get("reset")),
        key=lambda i: (rows[i]["task"], rows[i]["seed"], rows[i]["perturbation"]),
    )
    for (task, seed, preset), group in itertools.groupby(
        todo, key=lambda i: (rows[i]["task"], rows[i]["seed"], rows[i]["perturbation"])
    ):
        with ResetGenerator(task, seed, preset) as g:
            for i in group:
                old = rows[i]["reset"]
                new = g.generate(old["type"], old["index"])
                if isinstance(new, Rejection) or new.params != old["params"]:
                    raise SystemExit(f"row {rows[i]['id']}: regenerated state differs: {new}")
                rows[i]["reset"] = new.to_dict()
        print(f"refreshed task={task} seed={seed}", flush=True)
    args.rows.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
