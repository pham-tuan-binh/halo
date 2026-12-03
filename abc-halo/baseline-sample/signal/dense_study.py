#!/usr/bin/env python
"""Dense reach objectives against blind policies: scene sampling and analytic scoring.

``sample`` resets reach rung scenes on training seeds and records what a reach objective
reads: the target box, the reset tool points and the reset distance (runner side).
``score`` evaluates candidate objectives on those scenes for

- every fixed blind pose on a 2.5 cm lattice (one point per arm, the pair chosen greedily),
  ignoring contacts, which can only lower a blind score; the maximum mean is the most a
  policy that never looks can farm;
- the five ``BLIND_CELLS`` policies' final poses;
- simulated perceiving policies: the final grasp point is the segment's midpoint plus
  Gaussian error (sigma per horizontal axis; half of it vertically), groups of 8.

    python baseline-sample/signal/dense_study.py sample --per-task 40 --out ~/runs/dense/scenes.jsonl
    python baseline-sample/signal/dense_study.py score --scenes ~/runs/dense/scenes.jsonl

Expect one table row per objective.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
from pathlib import Path

import numpy as np

_TOL_M = 0.03
_ABOVE_M = (0.05, 0.10)
_OVER_TOP_M = 0.02
#: Final tool points of ``abc_rl.rung_policies.BLIND_CELLS`` (left, right); noop stays home.
_BLIND_POSES = {
    "centre_hover": ((0.30, 0.10, 0.12), (0.30, -0.10, 0.12)),
    "centre_grasp": ((0.30, 0.10, 0.12), (0.30, -0.10, 0.12)),
    "home_grasp": ((0.20, 0.31, 0.12), (0.16, -0.29, 0.12)),
    "sweep": ((0.28, 0.24, 0.10), (0.28, -0.24, 0.10)),
}


def _job(job: tuple[str, int]) -> dict | None:
    from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415
    from abc_rl.rung_scene import RungUnavailable  # noqa: PLC0415

    task, seed = job
    env = AbcCodeEnv(
        EnvConfig(sdk_profile="minimal", perturbation="mild", record_video=False, auto_views=())
    )
    try:
        _, info = env.reset(task, seed)
        m = info["native"]["rung_metrics"]
        return {
            "task": task,
            "seed": seed,
            "rung": task.split(".")[-1],
            "box": m["target_box_m"]["any"],
            "tools": m["tools_m"],
            "d0": m["reset_tool_distance_m"]["any"],
        }
    except Exception as exc:  # a seed without a valid target is not a scene
        if isinstance(exc.__cause__, RungUnavailable) or "RungUnavailable" in str(exc):
            return None
        return {"task": task, "seed": seed, "error": f"{type(exc).__name__}: {exc}"[:200]}
    finally:
        env.close()


def sample(args: argparse.Namespace) -> None:
    from abc_rl.tasks import RUNG_TASKS  # noqa: PLC0415

    tasks = sorted(
        t for t, s in RUNG_TASKS.items() if s.rung in ("reach_above", "reach") and s.tier == "core"
    )
    rng = random.Random(args.seed)
    jobs = [(t, s) for t in tasks for s in rng.sample(range(0, 10_000), args.per_task)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(args.processes) as pool, args.out.open("w") as f:
        for row in pool.imap_unordered(_job, jobs):
            if row is not None:
                f.write(json.dumps(row) + "\n")
                f.flush()


def _segment(rung: str, box) -> tuple[np.ndarray, float, float]:
    lo, hi = np.asarray(box[0]), np.asarray(box[1])
    c = (lo + hi) / 2
    if rung == "reach_above":
        return c[:2], hi[2] + _ABOVE_M[0], hi[2] + _ABOVE_M[1]
    return c[:2], (lo[2] + hi[2]) / 2, hi[2] + _OVER_TOP_M


def _dist(points: np.ndarray, xy: np.ndarray, z_lo: float, z_hi: float) -> np.ndarray:
    """Distance from each point (..., 3) to the vertical segment."""
    z = np.clip(points[..., 2], z_lo, z_hi)
    return np.sqrt(((points[..., :2] - xy) ** 2).sum(-1) + (points[..., 2] - z) ** 2)


def _falloff(d, tol, zero):
    return np.clip(1.0 - (d - tol) / np.maximum(zero - tol, 1e-9), 0.0, 1.0)


def _objectives(scene: dict, blind_d: float) -> dict:
    """name -> f(d) for this scene; ``blind_d`` is the best ``_BLIND_POSES`` distance."""
    d0 = scene["d0"]
    r10 = float(np.clip(d0, 2 * _TOL_M, 0.10))
    r15 = float(np.clip(d0, 2 * _TOL_M, 0.15))
    r20 = float(np.clip(d0, 2 * _TOL_M, 0.20))
    ref_b = max(min(d0, blind_d), 2 * _TOL_M)
    return {
        "F0 current: linear to min(d0, 10 cm), squared": lambda d: _falloff(d, _TOL_M, r10) ** 2,
        "F1 linear to min(d0, 10 cm)": lambda d: _falloff(d, _TOL_M, r10),
        "F2 linear to min(d0, 15 cm)": lambda d: _falloff(d, _TOL_M, r15),
        "F3 linear to min(d0, 20 cm)": lambda d: _falloff(d, _TOL_M, r20),
        "F4 fraction of d0 closed": lambda d: _falloff(d, _TOL_M, max(d0, 2 * _TOL_M)),
        "F5 fraction closed vs best blind pose": lambda d: _falloff(d, _TOL_M, ref_b),
        "F6 F5 squared": lambda d: _falloff(d, _TOL_M, ref_b) ** 2,
    }


def score(args: argparse.Namespace) -> None:
    scenes = [json.loads(line) for line in args.scenes.read_text().splitlines()]
    scenes = [s for s in scenes if "error" not in s]
    rng = np.random.default_rng(0)
    xs = np.arange(0.05, 0.651, 0.025)
    ys = np.arange(-0.60, 0.601, 0.025)
    zs = np.arange(0.04, 0.261, 0.02)
    lattice = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    names = list(_objectives(scenes[0], 1.0))
    print(
        f"scenes={len(scenes)} rungs={sorted({s['rung'] for s in scenes})} lattice={len(lattice)}"
    )
    for rung in ("reach_above", "reach"):
        rs = [s for s in scenes if s["rung"] == rung]
        segs = [_segment(rung, s["box"]) for s in rs]
        homes = [np.asarray([s["tools"]["left"], s["tools"]["right"]]) for s in rs]
        blind_poses = {k: np.asarray(v) for k, v in _BLIND_POSES.items()}
        blind_best = [
            min(float(_dist(p, *seg).min()) for p in blind_poses.values()) for seg in segs
        ]
        objs = [_objectives(s, b) for s, b in zip(rs, blind_best, strict=True)]
        # Distances of every lattice point to every scene: (scenes, points).
        dl = np.stack([_dist(lattice, *seg) for seg in segs])
        print(f"\nrung={rung} scenes={len(rs)}")
        print(
            "| objective | best fixed pose pair (mean) | its points | best BLIND_CELLS (mean) | "
            "perceiver sigma 3/5/8/12 cm: mean | groups of 8 with variance |"
        )
        for name in names:
            # Single best lattice point (with the other arm at home), then the best partner.
            vals = np.stack([objs[i][name](dl[i]) for i in range(len(rs))])
            home_d = np.array([_dist(h, *seg).min() for h, seg in zip(homes, segs, strict=True)])
            home_v = np.array([objs[i][name](home_d[i]) for i in range(len(rs))])
            single = np.maximum(vals, home_v[:, None]).mean(0)
            p1 = int(single.argmax())
            pair = np.maximum(np.maximum(vals, vals[:, [p1]]), home_v[:, None]).mean(0)
            p2 = int(pair.argmax())
            best_pair = float(pair[p2])
            blind_means = {
                k: float(
                    np.mean(
                        [objs[i][name](float(_dist(p, *segs[i]).min())) for i in range(len(rs))]
                    )
                )
                for k, p in blind_poses.items()
            }
            kb = max(blind_means, key=blind_means.get)
            perc_mean, perc_var = [], []
            for sigma in (0.03, 0.05, 0.08, 0.12):
                means, var = [], 0
                for i, seg in enumerate(segs):
                    xy, z_lo, z_hi = seg
                    mid = np.array([*xy, (z_lo + z_hi) / 2])
                    pts = mid + rng.normal(0, 1, (8, 3)) * np.array([sigma, sigma, sigma / 2])
                    pts[:, 2] = np.maximum(pts[:, 2], 0.0)
                    v = objs[i][name](_dist(pts, xy, z_lo, z_hi))
                    means.append(v.mean())
                    var += int(v.max() > v.min())
                perc_mean.append(f"{np.mean(means):.2f}")
                perc_var.append(f"{var / len(segs):.2f}")
            print(
                f"| {name} | {best_pair:.3f} | {np.round(lattice[p1], 3).tolist()} "
                f"{np.round(lattice[p2], 3).tolist()} | {blind_means[kb]:.3f} ({kb}) | "
                f"{' / '.join(perc_mean)} | {' / '.join(perc_var)} |"
            )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sample")
    a.add_argument("--per-task", type=int, default=40)
    a.add_argument("--seed", type=int, default=7)
    a.add_argument("--processes", type=int, default=12)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("score")
    b.add_argument("--scenes", type=Path, required=True)
    args = p.parse_args()
    sample(args) if args.cmd == "sample" else score(args)


if __name__ == "__main__":
    main()
