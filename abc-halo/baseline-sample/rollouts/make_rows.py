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
import multiprocessing as mp
from pathlib import Path

from abc_rl.tasks import get_task


def _usable(job: tuple[str, int, str]) -> tuple[str, int, str | None]:
    """Reset the scene once; the reason it cannot be a group, or None."""
    task, seed, perturbation = job
    from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415

    env = AbcCodeEnv(EnvConfig(record_video=False, perturbation=perturbation))
    try:
        _, info = env.reset(task, seed)
        scene = info["scene_config"]
        if get_task(task).screen_lost_objects and scene.get("object_lost_at_reset"):
            return task, seed, "object_lost_at_reset"
        if info["native"].get("success"):
            return task, seed, "success_at_reset"
        return task, seed, None
    except Exception as exc:  # a scene that cannot reset is not a group
        return task, seed, f"{type(exc).__name__}: {exc}"[:160]
    finally:
        env.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--groups", type=int, default=6)
    p.add_argument("--seed-base", type=int, default=50_000)
    p.add_argument("--perturbation", default="mild")
    p.add_argument("--sdk-profile", default="minimal")
    p.add_argument("--screen", action="store_true", help="Reset each seed; skip unusable scenes.")
    p.add_argument("--processes", type=int, default=16)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows = []
    for task in args.tasks:
        spec = get_task(task)
        span = range(args.seed_base, args.seed_base + 4 * args.groups + 8)
        candidates = [s for s in span if s not in spec.excluded_seeds]
        if args.screen:
            jobs = [(spec.name, s, args.perturbation) for s in candidates]
            with mp.get_context("spawn").Pool(min(args.processes, len(jobs))) as pool:
                verdicts = pool.map(_usable, jobs)
            for _, seed, why in verdicts:
                if why:
                    print(f"skip task={spec.name} seed={seed} reason={why!r}")
            candidates = [seed for _, seed, why in verdicts if why is None]
        if len(candidates) < args.groups:
            raise SystemExit(
                f"Only {len(candidates)} usable seeds for {spec.name!r}, wanted {args.groups}"
            )
        for seed in candidates[: args.groups]:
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote rows={len(rows)} path={args.out}")


if __name__ == "__main__":
    main()
