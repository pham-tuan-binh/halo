#!/usr/bin/env python
"""Single-turn pointing on rung scenes: does the grid, the wording or the temperature move the
model's reading of the target? Truth as in ``pointing.py`` (runner side).

Each row is reset once; its top view (perturbed camera) is shown with or without the
``minimal_v2`` grid, and the model is asked for the target of the row's instruction.

    ABC_ROOT=~/abc python baseline-sample/signal/point_probe.py --rows ~/runs/rows-train/train.jsonl \\
        --out ~/runs/probe.jsonl --samples 4

Expect one JSON line per (row, condition, sample) and a summary per condition.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import statistics
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from abc_harness.drawing import _draw_text
from PIL import Image

_PAIR = re.compile(r"(\d{1,4}(?:\.\d+)?)\s*,\s*(\d{1,4}(?:\.\d+)?)")

_ASK = {
    "task": (
        "This is the top camera view of a robot table. The robot's task: {instruction}\n"
        "Which object is the task's target? Give its centre as image coordinates (x, y) on a "
        "0-1000 scale (x from the left edge, y from the top edge). Answer with the object's name "
        "and then (x, y)."
    ),
    "point": "Point to the target object of this instruction: {instruction}\nAnswer as (x, y).",
    "native": (
        "Locate the target object of this instruction in the image: {instruction}\n"
        'Output its point coordinates in JSON format, like {{"point_2d": [x, y], "label": "name"}}.'
    ),
}
_IMAGES = ("plain", "grid", "ruler")
_TEMPERATURES = (0.0, 0.7, 1.0)


#: Spacing of the probe grid in image coordinates (0-1000 across each side).
_GRID_STEP = 100


def draw_coordinate_grid(image: Any) -> np.ndarray:
    """Copy of an RGB image with a light grid every 100 units of image coordinates.

    Image coordinates run 0-1000 across each side: x from the left edge to the right
    edge, y from the top edge to the bottom edge, whatever the pixel size. Lines are
    blended at 35 % so the scene stays visible; the x labels run along the top edge and
    the y labels down the left edge.
    """
    img = np.asarray(image, dtype=np.uint8).copy()
    H, W = img.shape[:2]
    line = np.array([255, 255, 255], dtype=float)
    for k in range(_GRID_STEP, 1000, _GRID_STEP):
        u = int(round(k * W / 1000))
        v = int(round(k * H / 1000))
        img[:, u] = (0.65 * img[:, u] + 0.35 * line).astype(np.uint8)
        img[v, :] = (0.65 * img[v, :] + 0.35 * line).astype(np.uint8)
    for k in range(_GRID_STEP, 1000, _GRID_STEP):
        u = int(round(k * W / 1000))
        v = int(round(k * H / 1000))
        label = str(k)
        # Labels 14 px tall: the vision encoder's patches are 16-32 px, so smaller digits blur.
        _draw_text(img, u - 4 * len(label), 1, label, (255, 255, 255), scale=2, bg=(0, 0, 0))
        _draw_text(img, 1, v - 7, label, (255, 255, 255), scale=2, bg=(0, 0, 0))
    return img


def draw_edge_ruler(image: Any) -> np.ndarray:
    """Copy of an RGB image with tick marks every 100 units of image coordinates on its edges.

    Nothing is drawn over the scene itself: 6 px ticks on all four edges, labelled along the
    top and left edges (same 0-1000 convention as ``draw_coordinate_grid``).
    """
    img = np.asarray(image, dtype=np.uint8).copy()
    H, W = img.shape[:2]
    for k in range(_GRID_STEP, 1000, _GRID_STEP):
        u = int(round(k * W / 1000))
        v = int(round(k * H / 1000))
        for rows in (slice(0, 6), slice(H - 6, H)):
            img[rows, max(0, u - 1) : u + 1] = (255, 255, 255)
        for cols in (slice(0, 6), slice(W - 6, W)):
            img[max(0, v - 1) : v + 1, cols] = (255, 255, 255)
        label = str(k)
        _draw_text(img, u - 4 * len(label), 7, label, (255, 255, 255), scale=2, bg=(0, 0, 0))
        _draw_text(img, 7, v - 7, label, (255, 255, 255), scale=2, bg=(0, 0, 0))
    return img


def _scene(task: str, seed: int, perturbation: str) -> tuple[np.ndarray, tuple[float, float]]:
    from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415

    env = AbcCodeEnv(
        EnvConfig(sdk_profile="full", perturbation=perturbation, record_video=False, auto_views=())
    )
    try:
        env.reset(task, seed)
        backend = env.backend
        rung = backend.rung
        box = rung.reader.box(next(iter(rung.plan.targets.values())))
        top = np.array([*box.center[:2], box.hi[2]])
        f = backend.render("top")
        fx, fy, cx, cy = f.intrinsics
        pc = np.linalg.inv(np.asarray(f.cam_to_workspace)) @ np.r_[top, 1.0]
        h, w = f.rgb.shape[:2]
        truth = ((fx * pc[0] / pc[2] + cx) / w * 1000, (fy * pc[1] / pc[2] + cy) / h * 1000)
        return np.asarray(f.rgb), (float(truth[0]), float(truth[1]))
    finally:
        env.close()


def _png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _ask(url: str, model: str, image: str, text: str, temperature: float) -> str:
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image}},
                    {"type": "text", "text": text},
                ],
            }
        ],
        "temperature": temperature,
        "max_tokens": 200,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


def main() -> None:

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--images", nargs="+", default=list(_IMAGES), choices=_IMAGES)
    p.add_argument("--asks", nargs="+", default=list(_ASK), choices=list(_ASK))
    p.add_argument("--temperatures", nargs="+", type=float, default=list(_TEMPERATURES))
    args = p.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    rows = rows[: args.limit]
    jobs = []
    for r in rows:
        rgb, truth = _scene(r["task"], int(r["seed"]), r.get("perturbation") or "mild")
        images = {
            "plain": _png(rgb),
            "grid": _png(draw_coordinate_grid(rgb)),
            "ruler": _png(draw_edge_ruler(rgb)),
        }
        images = {k: v for k, v in images.items() if k in args.images}
        for image_kind, image in images.items():
            for ask_kind, template in _ASK.items():
                if ask_kind not in args.asks:
                    continue
                for temperature in args.temperatures:
                    n = 1 if temperature == 0.0 else args.samples
                    for k in range(n):
                        cond = f"{image_kind}/{ask_kind}/T{temperature:g}"
                        text = template.format(instruction=r["prompt"])
                        jobs.append((r, truth, cond, image, text, temperature, k))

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
            "answer": answer[-300:],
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
