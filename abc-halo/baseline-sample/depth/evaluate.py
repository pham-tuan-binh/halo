#!/usr/bin/env python
"""Score depth estimators against the simulator's depth on the scenes of ``capture.py``.

For every camera frame the estimator sees only the (perturbed) RGB image. Its output is
compared with the ground-truth depth on pixels nearer than ``--max-depth-m``:

- ``raw``: a metric model's output as it is;
- ``scale``: after the least-squares scale (metric models);
- ``scale_shift``: after the least-squares scale and shift, in depth for metric models
  and in inverse depth for relative ones;
- per region (table, task objects, grippers): the same metrics on that region's pixels
  under the frame's own ``scale_shift`` alignment, so they measure shape, not scale.

Metrics are AbsRel (mean |d - d*| / d*) and delta1 (share with max(d/d*, d*/d) < 1.25).
Run with an interpreter that has torch and transformers (``.venv-halo``):

    .venv-halo/bin/python baseline-sample/depth/evaluate.py --scenes ~/depth-study/scenes \
        --estimators da2-metric-indoor-small,da2-small --out baseline-sample/depth/results

Expect ``<out>/frames_<estimator>.jsonl`` (one row per frame) and a few
``<out>/../images/*.png`` panels (RGB, ground truth, prediction, error).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from abc_rl.depth.estimator import get_estimator_spec, load_estimator

_REGIONS = {"table": (1,), "object": (2,), "gripper": (3, 4)}
_CAMERAS = ("top", "left_wrist", "right_wrist")


def _fit(pred: np.ndarray, gt: np.ndarray, *, shift: bool) -> tuple[float, float]:
    """Least-squares (scale, shift) mapping ``pred`` onto ``gt``."""
    if not shift:
        return float((pred * gt).sum() / max((pred * pred).sum(), 1e-12)), 0.0
    a = np.stack([pred, np.ones_like(pred)], axis=1)
    (s, t), *_ = np.linalg.lstsq(a, gt, rcond=None)
    return float(s), float(t)


def _metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    pred = np.maximum(pred, 1e-3)
    ratio = np.maximum(pred / gt, gt / pred)
    return {
        "abs_rel": float(np.mean(np.abs(pred - gt) / gt)),
        "delta1": float(np.mean(ratio < 1.25)),
        "n": int(gt.size),
    }


def _aligned(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, kind: str) -> dict[str, Any]:
    """Every alignment of one frame's prediction: metrics and the aligned map."""
    out: dict[str, Any] = {}
    p, g = pred[valid], gt[valid]
    if kind == "metric":
        out["raw"] = _metrics(p, g)
        s, _ = _fit(p, g, shift=False)
        out["scale"] = {**_metrics(s * p, g), "s": s}
        s, t = _fit(p, g, shift=True)
        out["scale_shift"] = {**_metrics(s * p + t, g), "s": s, "t": t}
        full = s * pred + t
    else:
        # Relative models predict inverse depth up to an affine map; align there.
        s, t = _fit(p, 1.0 / g, shift=True)
        inv = np.maximum(s * pred + t, 1e-3)
        out["scale_shift"] = {**_metrics(1.0 / inv[valid], g), "s": s, "t": t}
        full = 1.0 / inv
    return {"metrics": out, "aligned": full}


def _panel(rgb, gt, aligned, valid, path: Path) -> None:
    from PIL import Image  # noqa: PLC0415

    lo, hi = np.percentile(gt[valid], [1, 99])

    def grey(d):
        return (np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)

    err = np.clip(np.abs(aligned - gt) / gt / 0.25, 0, 1)
    err_rgb = np.stack([err * 255, (1 - err) * 80, np.zeros_like(err)], -1).astype(np.uint8)
    err_rgb[~valid] = 0
    tiles = [rgb, *[np.stack([grey(d)] * 3, -1) for d in (gt, aligned)], err_rgb]
    Image.fromarray(np.concatenate(tiles, axis=1)).save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", type=Path, required=True)
    ap.add_argument("--estimators", default="da2-metric-indoor-small,da2-small")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-depth-m", type=float, default=2.0)
    ap.add_argument("--panels", type=int, default=12, help="panels saved per estimator")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--save-pred", action="store_true", help="keep predictions for fit_noise.py")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panels_dir = args.scenes / "panels"
    panels_dir.mkdir(exist_ok=True)
    index = [json.loads(x) for x in (args.scenes / "index.jsonl").read_text().splitlines()]
    for name in args.estimators.split(","):
        spec = get_estimator_spec(name)
        est = load_estimator(name, threads=args.threads)
        rows_path = args.out / f"frames_{name}.jsonl"
        n_panels = 0
        with rows_path.open("w") as fh:
            for rec in index:
                z = np.load(args.scenes / f"{rec['scene']}.npz")
                preds: dict[str, np.ndarray] = {}
                for k in range(rec["frames"]):
                    for cam in _CAMERAS:
                        rgb, gt = z[f"rgb_{k}_{cam}"], z[f"depth_{k}_{cam}"]
                        label = z[f"label_{k}_{cam}"]
                        valid = (gt > 0.02) & (gt < args.max_depth_m)
                        t0 = time.perf_counter()
                        pred = est.estimate(rgb)
                        latency_s = time.perf_counter() - t0
                        preds[f"pred_{k}_{cam}"] = pred.astype(np.float16)
                        res = _aligned(pred, gt, valid, spec.kind)
                        regions = {}
                        for region, values in _REGIONS.items():
                            m = valid & np.isin(label, values)
                            if m.sum() >= 50:
                                regions[region] = _metrics(res["aligned"][m], gt[m])
                        row = {
                            **{k2: rec[k2] for k2 in ("scene", "task", "preset", "seed")},
                            "frame": k,
                            "camera": cam,
                            "estimator": name,
                            "latency_s": round(latency_s, 4),
                            "gt_median_m": float(np.median(gt[valid])),
                            "pred_median": float(np.median(pred[valid])),
                            **res["metrics"],
                            "regions": regions,
                        }
                        fh.write(json.dumps(row) + "\n")
                        if rec["seed"] == 0 and k in (0, 2) and n_panels < args.panels * 3:
                            _panel(
                                rgb,
                                gt,
                                res["aligned"],
                                valid,
                                panels_dir / f"{name}_{rec['scene']}_f{k}_{cam}.png",
                            )
                            n_panels += 1
                if args.save_pred:
                    np.savez_compressed(args.scenes / f"{rec['scene']}.{name}.npz", **preds)
                print(f"evaluate estimator={name} scene={rec['scene']}", flush=True)


if __name__ == "__main__":
    main()
