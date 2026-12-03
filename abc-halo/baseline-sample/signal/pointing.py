#!/usr/bin/env python
"""Closed-loop pointing: the target's image coordinates the model states in its first turn
versus the true projection of the target, computed runner side after the run.

The ``minimal_v2`` prompt asks the model to write the image coordinates it reads (0-1000 on
each side). The first ``(x, y)`` pair of its first reply is taken as its reading of the
target. The truth resets the same task, seed and perturbation, takes the rung target's top
centre and projects it with the episode's (perturbed) top camera. Nothing here reaches a
policy.

    ABC_ROOT=~/abc python baseline-sample/signal/pointing.py ~/runs/v2b --out ~/runs/v2b/pointing.json

Expect one line per episode with a stated point and a summary: median error in image units
and the share within 30 units (about 20 px on the 640 px side).
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
from pathlib import Path

import numpy as np

_PAIR = re.compile(r"[(\[]\s*(\d{1,4}(?:\.\d+)?)\s*,\s*(\d{1,4}(?:\.\d+)?)\s*[)\]]")


def _first_point(messages: list[dict]) -> tuple[float, float] | None:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        text = m["content"] if isinstance(m["content"], str) else ""
        plan = text.split("```", 1)[0]
        hit = _PAIR.search(plan)
        return (float(hit.group(1)), float(hit.group(2))) if hit else None
    return None


def _truth(task: str, seed: int, perturbation: str) -> tuple[float, float]:
    from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415

    env = AbcCodeEnv(
        EnvConfig(sdk_profile="full", perturbation=perturbation, record_video=False, auto_views=())
    )
    try:
        env.reset(task, seed)
        backend = env.backend
        rung = backend.rung
        name = next(iter(rung.plan.targets.values()))
        box = rung.reader.box(name)
        top = np.array([*box.center[:2], box.hi[2]])
        f = backend.render("top")
        fx, fy, cx, cy = f.intrinsics
        pc = np.linalg.inv(np.asarray(f.cam_to_workspace)) @ np.r_[top, 1.0]
        u, v = fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy
        h, w = f.rgb.shape[:2]
        return float(u / w * 1000), float(v / h * 1000)
    finally:
        env.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [
        json.loads(line)
        for f in sorted(glob.glob(str(args.run / "trajectories*.jsonl")))
        for line in open(f)
    ]
    truths: dict[tuple, tuple[float, float]] = {}
    out = []
    for r in rows:
        point = _first_point(r["messages"])
        if point is None:
            continue
        key = (r["task"], int(r["seed"]), r.get("perturbation") or "mild")
        if key not in truths:
            truths[key] = _truth(*key)
        t = truths[key]
        err = float(np.hypot(point[0] - t[0], point[1] - t[1]))
        out.append(
            {"task": r["task"], "seed": r["seed"], "stated": point, "truth": t, "error": err}
        )
        print(
            f"pointing task={r['task']} seed={r['seed']} stated={point} truth=({t[0]:.0f}, {t[1]:.0f}) error={err:.0f}"
        )
    errs = [o["error"] for o in out]
    summary = {
        "episodes": len(rows),
        "stated": len(out),
        "median_error": statistics.median(errs) if errs else None,
        "within_30": sum(e <= 30 for e in errs) / len(errs) if errs else None,
        "within_60": sum(e <= 60 for e in errs) / len(errs) if errs else None,
    }
    args.out.write_text(json.dumps({"summary": summary, "episodes": out}, indent=1))
    print("summary", json.dumps(summary))


if __name__ == "__main__":
    main()
