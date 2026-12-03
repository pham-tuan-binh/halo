#!/usr/bin/env python
"""Rows for rollout groups: one row per (task, seed), every row one GRPO group.

    python baseline-sample/rollouts/make_rows.py --tasks handover.reach spell.touch --groups 6 \\
        --seed-base 50000 --perturbation mild --out rows/rungs.jsonl

Seeds are ``seed_base + i`` with tasks' excluded seeds skipped, outside the dataset's
train/eval/heldout ranges unless chosen otherwise. The environment builds the real
instruction at reset, so ``prompt`` is a placeholder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from abc_rl.tasks import get_task


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--groups", type=int, default=6)
    p.add_argument("--seed-base", type=int, default=50_000)
    p.add_argument("--perturbation", default="mild")
    p.add_argument("--sdk-profile", default="minimal")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows = []
    for task in args.tasks:
        spec = get_task(task)
        seed, n = args.seed_base, 0
        while n < args.groups:
            if seed not in spec.excluded_seeds:
                rows.append(
                    {
                        "id": f"{task}_s{seed}_{args.perturbation}",
                        "prompt": spec.name,
                        "task": spec.name,
                        "seed": seed,
                        "perturbation": args.perturbation,
                        "sdk_profile": args.sdk_profile,
                    }
                )
                n += 1
            seed += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote rows={len(rows)} path={args.out}")


if __name__ == "__main__":
    main()
