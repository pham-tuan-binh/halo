#!/usr/bin/env python
"""Single-turn gripper pointing: can the model find its own grasp point, with and without the
``minimal_v2`` finger markers? Truth is the projection of the true grasp point (runner side).

Each row's scene is reset, the left arm moves to a seeded point 10 cm above the table, and the
model is asked where the left grasp point is in the top image.

    ABC_ROOT=~/abc python baseline-sample/signal/grip_probe.py --rows ~/runs/rows-train/train.jsonl \\
        --out ~/runs/grip.jsonl

Expect one JSON line per (row, condition, sample) and a summary per condition.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from point_probe import _PAIR, _ask, _png

_ASK = {
    "minimal": (
        "This is the top camera view of a robot table. Where is the grasp point of the robot's "
        "left gripper (the point between the tips of its two fingers)? Answer with image "
        "coordinates (x, y) on a 0-1000 scale (x from the left edge, y from the top edge)."
    ),
    "minimal_v2_tips": (
        "This is the top camera view of a robot table. The left gripper's two fingers are "
        "magenta and point down at the table. Where is the point midway between the lowest "
        "ends (the tips) of the two magenta fingers? Answer with image coordinates (x, y) on a "
        "0-1000 scale (x from the left edge, y from the top edge)."
    ),
    "minimal_v2": (
        "This is the top camera view of a robot table. The left gripper's two fingers are "
        "magenta. Where is its grasp point (the point between the tips of the two magenta "
        "fingers)? Answer with image coordinates (x, y) on a 0-1000 scale (x from the left "
        "edge, y from the top edge)."
    ),
}


def _scene(task: str, seed: int, profile: str) -> tuple[np.ndarray, tuple[float, float]]:
    from abc_harness.contract import ArmTarget, Pose, Waypoint  # noqa: PLC0415
    from abc_harness.geometry import top_down  # noqa: PLC0415
    from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415

    env = AbcCodeEnv(
        EnvConfig(sdk_profile=profile, perturbation="mild", record_video=False, auto_views=())
    )
    try:
        env.reset(task, seed)
        b = env.backend
        rng = np.random.default_rng(seed)
        p = (float(rng.uniform(0.22, 0.40)), float(rng.uniform(0.05, 0.30)), 0.10)
        b.execute([Waypoint(left=ArmTarget(Pose(p, top_down(0.0)), None))])
        tool = np.asarray(b.get_state().left.pose.position)
        f = b.render("top")
        fx, fy, cx, cy = f.intrinsics
        pc = np.linalg.inv(np.asarray(f.cam_to_workspace)) @ np.r_[tool, 1.0]
        h, w = f.rgb.shape[:2]
        truth = ((fx * pc[0] / pc[2] + cx) / w * 1000, (fy * pc[1] / pc[2] + cy) / h * 1000)
        return np.asarray(f.rgb), (float(truth[0]), float(truth[1]))
    finally:
        env.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--asks", nargs="+", default=list(_ASK), choices=list(_ASK))
    args = p.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    jobs = []
    for r in rows[: args.limit]:
        for ask, text in _ASK.items():
            if ask not in args.asks:
                continue
            profile = "minimal" if ask == "minimal" else "minimal_v2"
            rgb, truth = _scene(r["task"], int(r["seed"]), profile)
            for temperature in (0.0, 0.7):
                for k in range(1 if temperature == 0.0 else args.samples):
                    jobs.append(
                        (r, truth, f"{ask}/T{temperature:g}", _png(rgb), text, temperature, k)
                    )

    def run(job):
        r, truth, cond, image, text, temperature, k = job
        answer = _ask(args.base_url, args.model, image, text, temperature)
        hits = _PAIR.findall(answer)
        point = (float(hits[-1][0]), float(hits[-1][1])) if hits else None
        err = None if point is None else float(np.hypot(point[0] - truth[0], point[1] - truth[1]))
        return {
            "task": r["task"],
            "seed": r["seed"],
            "cond": cond,
            "sample": k,
            "truth": truth,
            "point": point,
            "error": err,
            "answer": answer[-200:],
        }

    with ThreadPoolExecutor(32) as pool:
        results = list(pool.map(run, jobs))
    with args.out.open("w") as f:
        for res in results:
            f.write(json.dumps(res) + "\n")
    by = defaultdict(list)
    for res in results:
        by[res["cond"]].append(res)
    for cond, rs in sorted(by.items()):
        errs = [r["error"] for r in rs if r["error"] is not None]
        print(
            f"cond={cond} n={len(rs)} answered={len(errs)} median={statistics.median(errs):.0f} "
            f"within30={sum(e <= 30 for e in errs) / len(rs):.2f} within60={sum(e <= 60 for e in errs) / len(rs):.2f}"
        )


if __name__ == "__main__":
    main()
