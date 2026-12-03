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
        g, p = f["gt"][v].astype(np.float64), f["pred"][v].astype(np.float64)
        gm, pm = np.median(g), np.median(p)
        level = pm / gm
        slope = float(np.sum((p - pm) * (g - gm)) / np.sum((g - gm) ** 2))
        relief = max(slope / level, 1e-3)
        fit = np.where(v, level * (gm + relief * (f["gt"] - gm)), 1.0)
        rel = np.where(v, f["pred"] / np.maximum(fit, 1e-3) - 1.0, 0.0)
        smooth = ndimage.gaussian_filter(rel, 60) / np.maximum(
            ndimage.gaussian_filter(v.astype(float), 60), 1e-3
        )
        warps.append(float(np.std(smooth[v])))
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


def _loss(table: dict, target: dict) -> float:
    return sum((table[kind][r] - target[kind][r]) ** 2 for kind in target for r in target[kind])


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
    grid = []
    base = NoiseModel(
        top=terms["top"],
        wrist=terms["wrist"],
        thin_px=1,
        edge_blur_px=0.0,
        warp_std=warp_std,
        noise_std=0.0,
        noise_blur_px=2.0,
    )
    for thin, blur, noise in itertools.product((1, 7, 15, 25), (0.0, 3.0, 8.0), (0.0, 0.02, 0.05)):
        model = dataclasses.replace(base, thin_px=thin, edge_blur_px=blur, noise_std=noise)
        table = _region_table(subset, _noisy_fn(model))
        grid.append(
            {
                "thin_px": thin,
                "edge_blur_px": blur,
                "noise_std": noise,
                "loss": round(_loss(table, target_subset), 5),
                "regions": table,
            }
        )
        print(f"grid thin_px={thin} edge_blur_px={blur} noise_std={noise} loss={grid[-1]['loss']}")
    best = min(grid, key=lambda r: r["loss"])
    model = dataclasses.replace(
        base,
        thin_px=best["thin_px"],
        edge_blur_px=best["edge_blur_px"],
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
        "grid": grid,
        "per_frame": per_frame,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"fit model={json.dumps(result['model'])}")
    print(f"fit regions={json.dumps(result['regions_abs_rel'])}")


if __name__ == "__main__":
    main()
