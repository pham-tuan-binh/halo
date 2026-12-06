#!/usr/bin/env python
"""Learning curves of a GRPO run from a checkpoint's ``trainer_state.json`` (its ``log_history``, one entry a step):
reward, the trust-region readings and step time per step, block means, and the reward's slope over steps with a
bootstrap interval (resampling steps). Standard library only.

    python curves.py <trainer_state.json> [--block 10] [--json <out.json>]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

KEYS = (
    "reward",
    "reward_std",
    "outcome/success",
    "sampling/logratio_mean",
    "sampling/is_masked_traj_frac",
    "sampling/update_skipped",
    "entropy",
    "grad_norm",
    "episode/turns",
    "step_time",
)


def _slope(xs: list[float], ys: list[float]) -> float:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / den if den else 0.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("state", type=Path)
    p.add_argument("--block", type=int, default=10)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    steps = [e for e in json.loads(args.state.read_text())["log_history"] if "reward" in e]
    rows = [{"step": e["step"], **{k: float(e[k]) for k in KEYS if k in e}} for e in steps]
    print("| steps | " + " | ".join(k.split("/")[-1] for k in KEYS) + " |")
    print("|---" * (len(KEYS) + 1) + "|")
    for lo in range(0, len(rows), args.block):
        block = rows[lo : lo + args.block]
        cells = []
        for k in KEYS:
            vals = [r[k] for r in block if k in r]
            cells.append(f"{statistics.mean(vals):.4g}" if vals else "-")
        print(f"| {block[0]['step']}-{block[-1]['step']} | " + " | ".join(cells) + " |")
    xs, ys = [r["step"] for r in rows], [r["reward"] for r in rows]
    rng = random.Random(0)
    boots = []
    for _ in range(2000):
        idx = [rng.randrange(len(xs)) for _ in xs]
        boots.append(_slope([xs[i] for i in idx], [ys[i] for i in idx]))
    boots.sort()
    slope = _slope(xs, ys)
    summary = {
        "steps": len(rows),
        "reward_slope_per_step": slope,
        "slope_95": [boots[50], boots[1949]],
        "reward_first_block": statistics.mean(ys[: args.block]),
        "reward_last_block": statistics.mean(ys[-args.block :]),
    }
    print(json.dumps(summary))
    if args.json:
        args.json.write_text(json.dumps({"rows": rows, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
