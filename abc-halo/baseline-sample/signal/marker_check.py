#!/usr/bin/env python
"""How well ``marker_position`` finds the grasp point: its reading versus the true grasp
point projected with the episode's camera (runner side), per perturbation preset.

Each row's scene is reset and each arm visits three seeded points (x 0.15-0.50 m, its own
side, 6-18 cm up, the first orientation the backend can plan).

    ABC_ROOT=~/abc python baseline-sample/signal/marker_check.py --rows ~/runs/rows-train/train.jsonl

Expect one line per preset: found share, median signed offset, median and 90th-percentile
error (0-1000 image units).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np


def _readings(task: str, seed: int, preset: str) -> list[tuple[float, float] | None]:
    from abc_harness.contract import ArmTarget, Pose, Waypoint  # noqa: PLC0415
    from abc_harness.markers import marker_position  # noqa: PLC0415
    from abc_harness.orientation import AUTO_ORIENTATIONS  # noqa: PLC0415
    from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415

    env = AbcCodeEnv(
        EnvConfig(sdk_profile="minimal_v2", perturbation=preset, record_video=False, auto_views=())
    )
    out: list[tuple[float, float] | None] = []
    try:
        env.reset(task, seed)
        b = env.backend
        rng = np.random.default_rng(seed)
        for _ in range(3):
            for arm, sign in (("left", 1.0), ("right", -1.0)):
                p = (
                    rng.uniform(0.15, 0.50),
                    sign * rng.uniform(0.0, 0.40),
                    rng.uniform(0.06, 0.18),
                )
                for _, q in AUTO_ORIENTATIONS:
                    wp = Waypoint(**{arm: ArmTarget(Pose(tuple(map(float, p)), q), None)})
                    if b.check([wp]).status == "ok":
                        b.execute([wp])
                        break
                tool = np.asarray(b.get_state().arm(arm).pose.position)
                f = b.render("top")
                fx, fy, cx, cy = f.intrinsics
                pc = np.linalg.inv(np.asarray(f.cam_to_workspace)) @ np.r_[tool, 1.0]
                h, w = f.rgb.shape[:2]
                tx, ty = (fx * pc[0] / pc[2] + cx) / w * 1000, (fy * pc[1] / pc[2] + cy) / h * 1000
                got = marker_position(f.rgb, arm)
                out.append(None if got is None else (got[0] - tx, got[1] - ty))
    finally:
        env.close()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--limit", type=int, default=20)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    for preset in ("mild", "strong", "heldout"):
        got = [g for r in rows[: args.limit] for g in _readings(r["task"], int(r["seed"]), preset)]
        found = [g for g in got if g is not None]
        mag = sorted(float(np.hypot(*g)) for g in found)
        print(
            f"preset={preset} readings={len(got)} found={len(found) / len(got):.2f} "
            f"median_dx={statistics.median(g[0] for g in found):.1f} "
            f"median_dy={statistics.median(g[1] for g in found):.1f} "
            f"median_err={statistics.median(mag):.1f} p90={mag[int(0.9 * (len(mag) - 1))]:.1f}"
        )


if __name__ == "__main__":
    main()
