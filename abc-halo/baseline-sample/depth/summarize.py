#!/usr/bin/env python
"""Aggregate ``evaluate.py`` frame rows into the accuracy tables of the depth README.

    python baseline-sample/depth/summarize.py --frames <dir with frames_*.jsonl> \
        --out baseline-sample/depth/results/accuracy.json

Prints markdown tables (per estimator x camera x preset, per region, per task) and
writes the same numbers as JSON. Scale drift is the max/min ratio of the per-frame
least-squares scale over the three frames of one episode and camera.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _mean(rows: list[dict], path: tuple[str, ...]) -> float | None:
    vals = []
    for r in rows:
        v: Any = r
        for k in path:
            v = v.get(k) if isinstance(v, dict) else None
        if v is not None:
            vals.append(float(v))
    return round(float(np.mean(vals)), 3) if vals else None


def _cell(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"


def _summary(rows: list[dict], kind_metric: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"frames": len(rows)}
    alignments = ("raw", "scale", "scale_shift") if kind_metric else ("scale_shift",)
    for a in alignments:
        out[a] = {m: _mean(rows, (a, m)) for m in ("abs_rel", "delta1")}
    for region in ("table", "object", "gripper"):
        sub = [r for r in rows if region in r["regions"]]
        out[f"region_{region}"] = {
            "frames": len(sub),
            **{m: _mean(sub, ("regions", region, m)) for m in ("abs_rel", "delta1")},
        }
    if kind_metric:
        scales = [r["scale"]["s"] for r in rows]
        out["scale_s"] = {
            "median": round(float(np.median(scales)), 3),
            "p10": round(float(np.percentile(scales, 10)), 3),
            "p90": round(float(np.percentile(scales, 90)), 3),
        }
        by_ep: dict[tuple, list[float]] = defaultdict(list)
        for r in rows:
            by_ep[(r["scene"], r["camera"])].append(r["scale"]["s"])
        drift = [max(v) / min(v) for v in by_ep.values() if len(v) > 1]
        out["scale_drift"] = {
            "episodes": len(drift),
            "median": round(float(np.median(drift)), 3),
            "p90": round(float(np.percentile(drift, 90)), 3),
            "max": round(float(np.max(drift)), 3),
        }
    out["latency_s_median"] = round(float(np.median([r["latency_s"] for r in rows])), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result: dict[str, Any] = {}
    for path in sorted(args.frames.glob("frames_*.jsonl")):
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        name = path.stem.removeprefix("frames_")
        metric = "raw" in rows[0]
        per: dict[str, Any] = {"all": _summary(rows, metric)}
        for cam in ("top", "left_wrist", "right_wrist"):
            for preset in ("none", "mild", "strong"):
                sub = [r for r in rows if r["camera"] == cam and r["preset"] == preset]
                if sub:
                    per[f"{cam}/{preset}"] = _summary(sub, metric)
        for task in sorted({r["task"] for r in rows}):
            sub = [r for r in rows if r["task"] == task and r["camera"] == "top"]
            per[f"top/task/{task}"] = _summary(sub, metric)
        result[name] = per
        print(f"\n### {name} ({rows[0]['estimator']}, {len(rows)} frames)\n")
        cols = ["raw", "scale", "scale_shift"] if metric else ["scale_shift"]
        head = " | ".join(f"{c} AbsRel | {c} d1" for c in cols)
        print(f"| camera / preset | {head} | table | object | gripper | scale median [p10, p90] |")
        print("|" + " --- |" * (2 + 2 * len(cols) + 3))
        for key, s in per.items():
            if key.startswith("top/task/"):
                continue
            cells = " | ".join(f"{_cell(s[c]['abs_rel'])} | {_cell(s[c]['delta1'])}" for c in cols)
            regions = " | ".join(
                _cell(s[f"region_{g}"]["abs_rel"]) for g in ("table", "object", "gripper")
            )
            sc = s.get("scale_s")
            scale = "-" if sc is None else f"{sc['median']} [{sc['p10']}, {sc['p90']}]"
            print(f"| {key} | {cells} | {regions} | {scale} |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
