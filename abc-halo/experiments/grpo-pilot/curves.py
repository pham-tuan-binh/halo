#!/usr/bin/env python
"""Training curves of a pilot run from the trainer's log (one metrics dict per optimizer step).

    python abc-halo/experiments/grpo-pilot/curves.py <out>/train/pilot.log --json curves.json [--every 5]

Prints a per-step table of the learning signal and the health checks (reward, solve rate,
within-group std, degenerate-group share, KL, clip ratios, entropy, log-ratio, rows over the
cap, invalid episodes, truncation, phase times) and writes every step's selected keys as JSON.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

KEYS = (
    "reward", "reward_std", "reward/within_group_std", "outcome/solve_rate",
    "rung/reach_above/reward", "rung/reach_above/solve_rate", "rung/reach_above/count",
    "rung/reach/reward", "rung/reach/solve_rate", "rung/reach/count",
    "sampling/degenerate_group_frac", "outcome/all_fail_group_frac", "outcome/all_pass_group_frac",
    "sampling/zero_gradient_round", "sampling/invalid_episode_frac", "sampling/rows_over_cap_frac",
    "sampling/untrainable_rows_frac", "sampling/logratio_mean", "sampling/is_ratio_max",
    "sampling/is_masked_frac", "kl", "entropy", "clip_ratio/region_mean", "clip_ratio/low_mean",
    "clip_ratio/high_mean", "grad_norm", "loss", "learning_rate", "advantage/net_token_mass",
    "logps/sampling_mean", "episode/turns", "episode/truncation_rate", "episode/natural_termination_rate",
    "episode/generation_tokens", "episode/generation_tokens_max", "episode/cells_ok", "episode/cells",
    "episode/cells_unreachable", "episode/error_rate", "async/prefetch_hit_rate",
    "phase_time/rollout_s", "phase_time/no_grad_s", "phase_time/no_grad_ref_s",
    "phase_time/loss_forward_s", "phase_time/micro_step_s", "phase_time/sync_s",
)
SHOW = (
    ("reward", "reward", "{:.3f}"), ("solve", "outcome/solve_rate", "{:.3f}"),
    ("w-grp std", "reward/within_group_std", "{:.3f}"), ("degen", "sampling/degenerate_group_frac", "{:.2f}"),
    ("kl", "kl", "{:.4f}"), ("clip", "clip_ratio/region_mean", "{:.4f}"), ("entropy", "entropy", "{:.3f}"),
    ("logratio", "sampling/logratio_mean", "{:+.4f}"), ("grad", "grad_norm", "{:.3f}"),
    ("trunc", "episode/truncation_rate", "{:.2f}"), ("turns", "episode/turns", "{:.1f}"),
)


def parse(log: Path) -> list[dict]:
    steps = []
    for line in log.read_text(errors="replace").splitlines():
        hit = re.search(r"(\{'loss'.*\})", line)
        if not hit:
            continue
        d = ast.literal_eval(hit.group(1))
        row = {"step": len(steps) + 1}
        for k in KEYS:
            if k in d:
                row[k] = float(d[k])
        row["step_s"] = sum(v for k, v in row.items() if k.startswith("phase_time/"))
        steps.append(row)
    return steps


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("log", type=Path)
    p.add_argument("--json", type=Path)
    p.add_argument("--every", type=int, default=1, help="print every n-th step (and the last)")
    args = p.parse_args()
    steps = parse(args.log)
    print("| step | " + " | ".join(h for h, _, _ in SHOW) + " | step s |")
    print("|---" * (len(SHOW) + 2) + "|")
    for s in steps:
        if s["step"] % args.every and s is not steps[-1] and s["step"] != 1:
            continue
        cells = [f.format(s[k]) if k in s else "-" for _, k, f in SHOW]
        print(f"| {s['step']} | " + " | ".join(cells) + f" | {s['step_s']:.0f} |")
    if args.json:
        args.json.write_text(json.dumps(steps) + "\n")


if __name__ == "__main__":
    main()
