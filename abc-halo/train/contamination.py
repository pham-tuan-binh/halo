#!/usr/bin/env python
"""Refuse GRPO train rows that meet an evaluation: the repo's contamination rules (make_teacher_dataset.py
``contamination``) applied to make_dataset rows. Exits non-zero on any (task, seed) pair shared with the eval or held-out
suites make_dataset draws, with the fixed eval rows (warm-start study: generator seeds 1602-1604), on any seed inside
the eval or held-out bands, a held-out task or the held-out perturbation.

    python contamination.py <train.jsonl> --work <dir> [--fixed <dir with eval|rungs2|full/eval.jsonl>]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1] / "dataset" / "scripts"
sys.path.insert(0, str(_SCRIPTS))
from make_teacher_dataset import (  # noqa: E402
    HELDOUT_PERTURBATION,
    HELDOUT_TASK_PREFIXES,
    TRAIN_SEEDS,
)

_SUITE_MIX = "reach_above=0.2,reach=0.2,touch=0.15,grasp_lift=0.15,carry_to=0.15,full=0.15"


def _pairs(path: Path) -> set[tuple[str, int]]:
    return {(r["task"], int(r["seed"])) for r in map(json.loads, path.open())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("rows", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--fixed", type=Path, default=None)
    p.add_argument("--suite-rows", type=int, default=2000)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.rows.open()]
    pairs = {(r["task"], int(r["seed"])) for r in rows}
    report: dict = {"rows": len(rows), "pairs": len(pairs)}
    bad = 0
    for split in ("eval", "heldout"):
        d = args.work / split
        if not (d / f"{split}.jsonl").exists():
            subprocess.run(
                [
                    sys.executable,
                    str(_SCRIPTS / "make_dataset.py"),
                    "--out",
                    str(d),
                    "--splits",
                    split,
                    f"--{split}-rows",
                    str(args.suite_rows),
                    "--rung-mix",
                    _SUITE_MIX,
                ],
                check=True,
                capture_output=True,
            )
        shared = sorted(pairs & _pairs(d / f"{split}.jsonl"))
        report[split] = {"shared": len(shared), "examples": shared[:5]}
        bad += len(shared)
    if args.fixed is not None:
        fixed = set().union(*(_pairs(f) for f in sorted(args.fixed.glob("*/eval.jsonl"))))
        shared = sorted(pairs & fixed)
        report["fixed_eval_rows"] = {"pairs": len(fixed), "shared": len(shared)}
        bad += len(shared)
    report["seeds_outside_train_band"] = sum(
        not TRAIN_SEEDS[0] <= s < TRAIN_SEEDS[1] for _, s in pairs
    )
    report["heldout_tasks"] = sorted({t for t, _ in pairs if t.startswith(HELDOUT_TASK_PREFIXES)})
    report["heldout_perturbation"] = sum(
        r.get("perturbation") == HELDOUT_PERTURBATION for r in rows
    )
    bad += (
        report["seeds_outside_train_band"]
        + len(report["heldout_tasks"])
        + report["heldout_perturbation"]
    )
    print("contamination", json.dumps(report))
    if bad:
        raise SystemExit(f"contamination: {bad} problems in {args.rows}")


if __name__ == "__main__":
    main()
