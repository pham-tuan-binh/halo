#!/usr/bin/env python
"""Row-level checks and per-profile curves from a run's saved completions (one parquet dir per step).

    python abc-halo/experiments/grpo-pilot/completions_check.py <out>/train/pilot/completions --json profiles.json

For every step: (1) each block of ``num_generations`` consecutive episodes shares one prompt (a
group); (2) each advantage equals (reward - group mean) / unbiased batch std of the step's rewards, and a
group whose rewards are all equal carries advantage exactly 0 (never NaN): rewards sit on the
rows of the episode and group they belong to; (3) reward mean, non-zero share and groups with
variance per profile (aided = the episode text uses ``marker_position``) and per rung.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("completions", type=Path)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    out, bad = [], 0
    for step_dir in sorted(args.completions.glob("completions_*")):
        if step_dir.name.endswith("_eval"):
            continue
        d = pd.read_parquet(step_dir)
        r = d.environment_reward.to_numpy(float)
        a = d.advantage.to_numpy(float)
        std = r.std(ddof=1) if r.std() > 0 else 1.0  # torch.std: unbiased
        row = {"step": int(d.step.iloc[0]), "episodes": len(d)}
        acc = defaultdict(list)
        for g in range(0, len(d), args.group):
            sl = slice(g, g + args.group)
            if d.prompt.iloc[sl].nunique() != 1:
                bad += 1
                print(f"step {row['step']}: group at {g} mixes prompts")
            rg = r[sl]
            want = np.zeros_like(rg) if np.ptp(rg) == 0 else (rg - rg.mean()) / std
            if np.isnan(a[sl]).any() or not np.allclose(a[sl], want, rtol=1e-2, atol=2e-3):
                bad += 1
                print(f"step {row['step']}: group at {g} advantages {a[sl].round(3)} != {want.round(3)}")
            text = " ".join(d.completion.iloc[sl])
            profile = "aided" if "marker_position" in text else "unaided"
            rung = "reach_above" if "directly above" in d.prompt.iloc[g] else "reach"
            for key in (profile, rung, f"{profile}/{rung}"):
                acc[key].append(rg)
        for key, groups in acc.items():
            flat = np.concatenate(groups)
            row[key] = {
                "groups": len(groups),
                "reward": float(flat.mean()),
                "nonzero": float((flat > 0).mean()),
                "success_like": float((flat >= 0.999).mean()),
                "groups_with_variance": int(sum(np.ptp(x) > 0 for x in groups)),
            }
        out.append(row)
    print(f"steps={len(out)} row_check_failures={bad}")
    print("| step | aided reward (groups) | unaided reward (groups) | reach_above | reach |")
    print("|---|---|---|---|---|")
    for row in out:
        cells = [
            f"{row[k]['reward']:.3f} ({row[k]['groups_with_variance']}/{row[k]['groups']})" if k in row else "-"
            for k in ("aided", "unaided", "reach_above", "reach")
        ]
        print(f"| {row['step']} | " + " | ".join(cells) + " |")
    if args.json:
        args.json.write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
