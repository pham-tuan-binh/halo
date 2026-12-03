#!/usr/bin/env python
"""One row per probed model from ``probe/results/*/summary.json``: the best pointing format per model.

    python baseline-sample/probe/table.py                  # markdown table, 640x480
    python baseline-sample/probe/table.py --size 320x240 --json probe/table.json

For each model the pointing format with the lower object median error is reported
(``qwen`` = 0-1000 ``point_2d``, ``neutral`` = pixels as asked, ``neutral_as1000`` = the
pixel answer read on a 0-1000 grid). ``obj``/``grip``: median px error, share within
20 px, share on the target's pixels. ``lr``/``far``: share correct.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

_RESULTS = Path(__file__).with_name("results")


def row(summary: dict[str, Any], size: str) -> dict[str, Any]:
    res = summary["results"]
    best = None
    for fmt in ("qwen", "qwen_yx", "neutral", "neutral_as1000"):
        obj = res.get(f"{size}/point/{fmt}/object")
        if (
            obj
            and obj.get("median_px") is not None
            and (best is None or obj["median_px"] < best[1]["median_px"])
        ):
            best = (fmt, obj)
    if best is None:
        return {"model": summary["model"], "size": size}
    fmt, obj = best
    grip = res.get(f"{size}/point/{fmt}/gripper", {})
    return {
        "model": summary["model"],
        "provider": summary.get("provider") or "local vLLM",
        "quantization": summary.get("quantization") or "bf16",
        "size": size,
        "image_tokens": summary.get("image_tokens", {}).get(size),
        "format": fmt,
        "obj_median_px": obj.get("median_px"),
        "obj_p90_px": obj.get("p90_px"),
        "obj_within20": obj.get("within20"),
        "obj_hit": obj.get("hit"),
        "grip_median_px": grip.get("median_px"),
        "grip_within20": grip.get("within20"),
        "lr_correct": res.get(f"{size}/lr", {}).get("correct"),
        "far_correct": res.get(f"{size}/far", {}).get("correct"),
        "parsed": obj.get("parsed"),
        "cost_usd": summary.get("cost_usd"),
        "errors": summary.get("errors"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--size", default="640x480")
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args()
    rows = [
        row(json.loads(f.read_text()), args.size) for f in sorted(_RESULTS.glob("*/summary.json"))
    ]
    rows.sort(key=lambda r: (r.get("obj_median_px") is None, r.get("obj_median_px") or 0))
    cols = [
        "model",
        "provider",
        "quantization",
        "image_tokens",
        "format",
        "obj_median_px",
        "obj_p90_px",
        "obj_within20",
        "obj_hit",
        "grip_median_px",
        "grip_within20",
        "lr_correct",
        "far_correct",
        "cost_usd",
    ]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
