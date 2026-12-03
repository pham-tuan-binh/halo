#!/usr/bin/env python
"""Closed-loop gripper readings: the grasp-point coordinates the model writes versus the true
projection of the tool position the previous feedback reported (runner side).

A reading is an ``(x, y)`` pair in a plan sentence that names the grasp point or the
gripper, from turn 2 on. Its truth is the projection, with the episode's own (perturbed)
top camera, of the tool position in the preceding user turn's robot state; the arm named in
the sentence is used, else the arm whose projection is nearer (which flatters the reading).

    ABC_ROOT=~/abc python baseline-sample/signal/grip_pointing.py ~/runs/fu7 --rows ~/runs/val60.jsonl \\
        --out ~/runs/fu7/grip_pointing.json

Expect a summary: readings, median error and the share within 30 and 60 units (0-1000 scale).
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
_TOOL = re.compile(r"- (left|right) arm: tool position \[([-\d.]+), ([-\d.]+), ([-\d.]+)\]")
_GRIPPER_WORDS = ("grasp point", "gripper", "fingertip")


def _camera(task: str, seed: int, perturbation: str) -> tuple[np.ndarray, tuple, tuple[int, int]]:
    from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415

    env = AbcCodeEnv(
        EnvConfig(sdk_profile="full", perturbation=perturbation, record_video=False, auto_views=())
    )
    try:
        env.reset(task, seed)
        f = env.backend.render("top")
        return np.asarray(f.cam_to_workspace), tuple(f.intrinsics), f.rgb.shape[:2]
    finally:
        env.close()


def _project(cam, p) -> tuple[float, float]:
    T, (fx, fy, cx, cy), (h, w) = cam
    pc = np.linalg.inv(T) @ np.r_[np.asarray(p, float), 1.0]
    return (fx * pc[0] / pc[2] + cx) / w * 1000, (fy * pc[1] / pc[2] + cy) / h * 1000


def _readings(messages: list[dict]) -> list[tuple[str | None, tuple[float, float], dict]]:
    out, tools = [], {}
    for m in messages:
        text = m["content"] if isinstance(m["content"], str) else ""
        if isinstance(m["content"], list):
            text = " ".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")
        if m["role"] == "user":
            tools = {a: (float(x), float(y), float(z)) for a, x, y, z in _TOOL.findall(text)}
            continue
        if m["role"] != "assistant" or not tools:
            continue
        plan = text.split("```", 1)[0]
        for sentence in re.split(r"(?<=[.\n])", plan):
            low = sentence.lower()
            if not any(w in low for w in _GRIPPER_WORDS) or "target" in low:
                continue
            hit = _PAIR.search(sentence)
            if hit is None:
                continue
            arm = "left" if "left" in low else "right" if "right" in low else None
            out.append((arm, (float(hit.group(1)), float(hit.group(2))), dict(tools)))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    perturbation = {
        (r["task"], int(r["seed"])): r.get("perturbation") or "none"
        for r in map(json.loads, args.rows.read_text().splitlines())
    }
    trajectories = [
        json.loads(line)
        for f in sorted(glob.glob(str(args.run / "trajectories*.jsonl")))
        for line in open(f)
    ]
    cams: dict[tuple, tuple] = {}
    errors = []
    for t in trajectories:
        key = (t["task"], int(t["seed"]))
        for arm, point, tools in _readings(t["messages"])[:20]:
            if key not in cams:
                cams[key] = _camera(*key, perturbation[key])
            arms = [arm] if arm in tools else list(tools)
            err = min(
                float(np.hypot(*(np.subtract(point, _project(cams[key], tools[a]))))) for a in arms
            )
            errors.append(err)
    summary = {
        "trajectories": len(trajectories),
        "readings": len(errors),
        "median_error": statistics.median(errors) if errors else None,
        "within_30": sum(e <= 30 for e in errors) / len(errors) if errors else None,
        "within_60": sum(e <= 60 for e in errors) / len(errors) if errors else None,
    }
    args.out.write_text(json.dumps({"summary": summary, "errors": errors}, indent=1))
    print("summary", json.dumps(summary))


if __name__ == "__main__":
    main()
