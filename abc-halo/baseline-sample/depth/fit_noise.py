#!/usr/bin/env python
"""Fit ``abc_rl.depth.sources.NoiseModel`` to the estimator's errors on the study scenes.

Needs ``capture.py`` scenes and ``evaluate.py --save-pred`` predictions. Per frame the
prediction ``p`` is compared with the ground truth ``g`` on valid pixels:

- level: ``median(p) / median(g)``; split per camera kind into an episode term (mean
  over the episode's frames) and an image term (deviation from it);
  centre and spread are the median and the 5-95 % range / 3.29 (the tails are skewed);
- relief: slope of ``p - median(p)`` on ``g - median(g)`` divided by the level;
- warp: std of the 60 px Gaussian-smoothed relative residual after that fit.

The edge and noise terms (``thin_px``, ``edge_blur_px``, ``noise_std``) are chosen on a
grid so that the degraded simulator depth has the estimator's per-region AbsRel
(table, objects, grippers) after the same scale-and-shift alignment ``evaluate.py``
uses. Runs on numpy and scipy only:

    uv run python baseline-sample/depth/fit_noise.py --scenes ~/depth-study/scenes \
        --out baseline-sample/depth/results/noise_fit.json

Expect the fitted parameters, the grid and the region errors of the chosen model
(estimator next to ``sim_noisy`` and ``sim``) in the JSON, and a summary line.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from abc_rl.depth.sources import CameraTerms, NoiseModel, SimNoisyDepth
from scipy import ndimage

_ESTIMATOR = "da2-metric-indoor-small"
_CAMERAS = ("top", "left_wrist", "right_wrist")
_REGIONS = {"table": (1,), "object": (2,), "gripper": (3, 4)}
_MAX_DEPTH_M = 2.0


def _kind(camera: str) -> str:
    return "top" if camera == "top" else "wrist"


def _frames(scenes: Path):
    index = [json.loads(x) for x in (scenes / "index.jsonl").read_text().splitlines()]
    for rec in index:
        z = np.load(scenes / f"{rec['scene']}.npz")
        p = np.load(scenes / f"{rec['scene']}.{_ESTIMATOR}.npz")
        for k in range(rec["frames"]):
            for cam in _CAMERAS:
                g = z[f"depth_{k}_{cam}"]
                yield {
                    "scene": rec["scene"],
                    "seed": rec["seed"],
                    "frame": k,
                    "camera": cam,
                    "gt": g,
                    "pred": p[f"pred_{k}_{cam}"].astype(np.float32),
                    "label": z[f"label_{k}_{cam}"],
                    "valid": (g > 0.02) & (g < _MAX_DEPTH_M),
                    "intrinsics": z[f"intrinsics_{k}_{cam}"],
                    "cam_to_ws": z[f"cam_to_ws_{k}_{cam}"],
                }


def _region_abs_rel(pred: np.ndarray, f: dict) -> dict[str, float]:
    """Region AbsRel after the frame's least-squares scale and shift (as evaluate.py)."""
    v = f["valid"]
    a = np.stack([pred[v], np.ones(int(v.sum()))], axis=1)
    (s, t), *_ = np.linalg.lstsq(a, f["gt"][v], rcond=None)
    aligned = np.maximum(s * pred + t, 1e-3)
    out = {}
    for region, values in _REGIONS.items():
        m = v & np.isin(f["label"], values)
        if m.sum() >= 50:
            out[region] = float(np.mean(np.abs(aligned[m] - f["gt"][m]) / f["gt"][m]))
    return out


def _robust(values: list[float]) -> tuple[float, float]:
    """Median and the std a normal with the same 5-95 % spread would have."""
    p5, p50, p95 = np.percentile(values, [5, 50, 95])
    return float(p50), float((p95 - p5) / 3.29)


def _scale_terms(frames: list[dict]) -> tuple[dict[str, CameraTerms], float, list[dict]]:
    per_frame = []
    warps = []
    for f in frames:
        v = f["valid"]
        gm = float(np.median(f["gt"][v]))
        pm = float(np.median(f["pred"][v]))
        level = pm / gm
        # Relief and warp on the table and objects only: arms and walls are compressed far
        # more than heights above the table, which are what a policy measures.
        roi = v & np.isin(f["label"], (1, 2))
        g, p = f["gt"][roi].astype(np.float64), f["pred"][roi].astype(np.float64)
        slope = float(np.sum((p - pm) * (g - gm)) / np.sum((g - gm) ** 2))
        relief = max(slope / level, 1e-3)
        fit = np.where(roi, level * (gm + relief * (f["gt"] - gm)), 1.0)
        rel = np.where(roi, f["pred"] / np.maximum(fit, 1e-3) - 1.0, 0.0)
        smooth = ndimage.gaussian_filter(rel, 60) / np.maximum(
            ndimage.gaussian_filter(roi.astype(float), 60), 1e-3
        )
        warps.append(float(np.std(smooth[roi])))
        per_frame.append(
            {
                "scene": f["scene"],
                "camera": f["camera"],
                "log_level": float(np.log(level)),
                "log_relief": float(np.log(relief)),
            }
        )
    terms = {}
    for kind in ("top", "wrist"):
        rows = [r for r in per_frame if _kind(r["camera"]) == kind]
        by_ep: dict[tuple, list[float]] = defaultdict(list)
        for r in rows:
            by_ep[(r["scene"], r["camera"])].append(r["log_level"])
        ep_means = [float(np.mean(v)) for v in by_ep.values()]
        image_dev = [x - float(np.mean(v)) for v in by_ep.values() for x in v]
        level_mean, level_episode_std = _robust(ep_means)
        relief_mean, relief_std = _robust([r["log_relief"] for r in rows])
        # The deviation of n frames from their own mean underestimates the image std by sqrt((n-1)/n).
        n = float(np.mean([len(v) for v in by_ep.values()]))
        image_std = _robust(image_dev)[1] * np.sqrt(n / max(n - 1, 1))
        terms[kind] = CameraTerms(
            log_level_mean=round(level_mean, 3),
            log_level_episode_std=round(level_episode_std, 3),
            log_level_image_std=round(float(image_std), 3),
            log_relief_mean=round(relief_mean, 3),
            log_relief_std=round(relief_std, 3),
        )
    return terms, round(float(np.median(warps)), 3), per_frame


def _table_heights(depth: np.ndarray, f: dict) -> tuple[float, float] | None:
    """Top camera, true calibration: map ``depth`` onto the table plane as the
    minimal_depth reference does (trimmed affine fit on table-area pixels), then return
    the median table residual (m) and the object height bias (p90 of mapped heights on
    object pixels minus the true p90, m). None for wrist frames or frames with no object.
    """
    if f["camera"] != "top":
        return None
    T, (fx, _, cx, cy) = f["cam_to_ws"], f["intrinsics"]
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(float)
    rays = np.stack([(u - cx) / fx, (v - cy) / fx, np.ones_like(u)], -1) @ T[:3, :3].T
    t = -T[2, 3] / rays[..., 2]  # depth along the axis to the plane z = 0
    area = f["valid"] & (t > 0) & np.isin(f["label"], (1, 2, 3, 4, 5))
    obj = area & (f["label"] == 2)
    if obj.sum() < 50:
        return None
    e, tt = depth[area].astype(np.float64), t[area]
    a, b = 1.0, float(np.median(tt) - np.median(e))
    for _ in range(6):
        r = np.abs(a * e + b - tt)
        keep = r <= np.percentile(r, 60)
        a_mat = np.stack([e[keep], np.ones(int(keep.sum()))], 1)
        (a, b), *_ = np.linalg.lstsq(a_mat, tt[keep], rcond=None)
    height = T[2, 3] + (a * depth + b) * rays[..., 2]
    true_height = T[2, 3] + f["gt"] * rays[..., 2]
    table = area & (f["label"] == 1)
    resid = float(np.median(np.abs(height[table])))
    bias = float(np.percentile(height[obj], 90) - np.percentile(true_height[obj], 90))
    return resid, bias


def _task_table(frames: list[dict], depth_fn) -> dict[str, float]:
    rows = [r for r in (_table_heights(depth_fn(f), f) for f in frames) if r is not None]
    return {
        "frames": len(rows),
        "table_residual_m": round(float(np.median([r[0] for r in rows])), 4),
        "object_height_bias_m": round(float(np.median([r[1] for r in rows])), 4),
    }


def _region_table(frames: list[dict], depth_fn) -> dict[str, dict[str, float]]:
    acc: dict[tuple[str, str], list[float]] = defaultdict(list)
    for f in frames:
        for region, err in _region_abs_rel(depth_fn(f), f).items():
            acc[(_kind(f["camera"]), region)].append(err)
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for (kind, region), errs in sorted(acc.items()):
        out[kind][region] = round(float(np.mean(errs)), 3)
    return dict(out)


def _noisy_fn(model: NoiseModel):
    def fn(f):
        provider = SimNoisyDepth(zlib.crc32(f"{f['scene']}/{f['frame']}".encode()), model)
        return provider.depth(f["camera"], None, f["gt"])

    return fn


def _loss(table: dict, target: dict, task: dict, task_target: dict) -> float:
    """Squared relative differences of the region errors, plus the two task numbers in
    units of 1 cm (they are what a policy that reads heights off the table depends on)."""
    region = sum(
        ((table[kind][r] - target[kind][r]) / target[kind][r]) ** 2
        for kind in target
        for r in target[kind]
    )
    return region + sum(
        ((task[k] - task_target[k]) / 0.01) ** 2
        for k in ("table_residual_m", "object_height_bias_m")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grid-frames", type=int, default=90, help="frames used in the grid search")
    args = ap.parse_args()
    frames = list(_frames(args.scenes))
    terms, warp_std, per_frame = _scale_terms(frames)
    target = _region_table(frames, lambda f: f["pred"])
    rng = np.random.default_rng(0)
    subset = [frames[i] for i in sorted(rng.choice(len(frames), args.grid_frames, replace=False))]
    target_subset = _region_table(subset, lambda f: f["pred"])
    tops = [f for f in frames if f["camera"] == "top"]
    top_subset = [tops[i] for i in sorted(rng.choice(len(tops), 60, replace=False))]
    task_target = _task_table(top_subset, lambda f: f["pred"])
    grid = []
    base = NoiseModel(
        top=terms["top"],
        wrist=terms["wrist"],
        thin_px=1,
        edge_blur_px=0.0,
        local_gain=1.0,
        local_sigma_px=20.0,
        warp_std=warp_std,
        noise_std=0.0,
        noise_blur_px=2.0,
    )
    # Edge blur is held at 0: a first grid over blur 0, 3 and 8 px never chose a blur.
    for thin, gain, noise in itertools.product(
        (1, 15), (1.0, 1.5, 2.0, 2.5, 3.0, 4.0), (0.0, 0.03)
    ):
        model = dataclasses.replace(base, thin_px=thin, local_gain=gain, noise_std=noise)
        table = _region_table(subset, _noisy_fn(model))
        task = _task_table(top_subset, _noisy_fn(model))
        grid.append(
            {
                "thin_px": thin,
                "local_gain": gain,
                "noise_std": noise,
                "loss": round(_loss(table, target_subset, task, task_target), 5),
                "regions": table,
                "task": task,
            }
        )
        print(
            f"grid thin_px={thin} local_gain={gain} noise_std={noise} "
            f"loss={grid[-1]['loss']} task={task}"
        )
    best = min(grid, key=lambda r: r["loss"])
    model = dataclasses.replace(
        base,
        thin_px=best["thin_px"],
        local_gain=best["local_gain"],
        noise_std=best["noise_std"],
    )
    result = {
        "estimator": _ESTIMATOR,
        "frames": len(frames),
        "model": dataclasses.asdict(model),
        "regions_abs_rel": {
            "estimated": target,
            "sim_noisy": _region_table(frames, _noisy_fn(model)),
            "sim": _region_table(frames, lambda f: f["gt"]),
        },
        "table_heights_top": {
            "estimated": _task_table(frames, lambda f: f["pred"]),
            "sim_noisy": _task_table(frames, _noisy_fn(model)),
            "sim": _task_table(frames, lambda f: f["gt"]),
        },
        "grid": grid,
        "per_frame": per_frame,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"fit model={json.dumps(result['model'])}")
    print(f"fit regions={json.dumps(result['regions_abs_rel'])}")
    print(f"fit table_heights={json.dumps(result['table_heights_top'])}")


if __name__ == "__main__":
    main()
