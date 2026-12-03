#!/usr/bin/env python
"""Depth study scene set: RGB, ground-truth depth and region labels per camera frame.

Each episode is reset through ``AbcCodeEnv`` (the training run's render path: 480x640,
the perturbation preset, image noise included), then three frames are taken: at reset,
after both arms move to a hover pose, and after they descend. Every frame stores the
three cameras' RGB, the simulator depth in metres along the optical axis and a label
image from a MuJoCo segmentation render. Ground-truth depth is used for measurement
only.

    uv run python baseline-sample/depth/capture.py --out ~/depth-study/scenes --seeds 0-3

Expect ``<out>/<task>_<preset>_s<seed>.npz`` per episode and ``<out>/index.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

_H, _W = 480, 640
_TASKS = (
    "handover",
    "bottle_placement",
    "bottle_throw",
    "grab_from_clutter",
    "put_relative",
    "spell_cat",
)
_PRESETS = ("none", "mild", "strong")
_CAMERAS = ("top", "left_wrist", "right_wrist")
#: Label values of the region image.
LABELS = {"other": 0, "table": 1, "object": 2, "left_gripper": 3, "right_gripper": 4, "arm": 5}
_MOVES = (
    "robot.move(left=Pose((0.30, 0.22, 0.18), top_down(0.0)), "
    "right=Pose((0.30, -0.22, 0.18), top_down(0.0)), duration=1.5)",
    "robot.move(left=Pose((0.32, 0.18, 0.09), top_down(0.0)), "
    "right=Pose((0.32, -0.18, 0.09), top_down(0.0)), duration=1.5)",
)


def _seeds(text: str) -> list[int]:
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def _body_labels(model: Any) -> np.ndarray:
    """Label per body: table, free objects (and their subtrees), grippers, other arm links."""
    import mujoco  # noqa: PLC0415

    labels = np.zeros(model.nbody, dtype=np.int8)
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    roots = {int(model.jnt_bodyid[j]) for j in range(model.njnt) if model.jnt_type[j] == free}
    for b in range(model.nbody):
        name = model.body(b).name.lower()
        p = b
        while p > 0 and p not in roots:
            p = int(model.body_parentid[p])
        if p in roots:
            labels[b] = LABELS["object"]
        elif name == "play_table":
            labels[b] = LABELS["table"]
        elif re.fullmatch(r"left_(link_(left|right)_finger|lf_\w+|rf_\w+)", name):
            labels[b] = LABELS["left_gripper"]
        elif re.fullmatch(r"right_(link_(left|right)_finger|lf_\w+|rf_\w+)", name):
            labels[b] = LABELS["right_gripper"]
        elif name.startswith(("left_", "right_")):
            labels[b] = LABELS["arm"]
    return labels


def _segment(renderer: Any, backend: Any, camera: str, body_labels: np.ndarray) -> np.ndarray:
    import mujoco  # noqa: PLC0415

    m, d = backend.sim.model, backend.sim.data
    renderer.update_scene(d, camera=backend.cameras._cam_ids[camera])
    seg = renderer.render()
    geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
    body = np.where(geom >= 0, m.geom_bodyid[np.clip(geom, 0, None)], -1)
    return np.where(body >= 0, body_labels[np.clip(body, 0, None)], 0).astype(np.int8)


def _capture(task: str, preset: str, seed: int, out: Path) -> dict[str, Any] | None:
    import mujoco  # noqa: PLC0415
    from abc_harness.contract import EpisodeLimits  # noqa: PLC0415
    from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415
    from abc_rl.tasks import get_task  # noqa: PLC0415

    spec = get_task(task)
    env = AbcCodeEnv(
        EnvConfig(
            image_size=(_H, _W),
            perturbation=preset,
            enable_depth=True,
            sdk_profile="full",
            record_video=False,
            diagnostics=False,
        )
    )
    try:
        _, info = env.reset(
            task,
            seed,
            EpisodeLimits(max_turns=4, max_physics_steps=8000, session=spec.default_limits.session),
        )
        if info["scene_config"].get("object_lost_at_reset"):
            return None
        backend = env.backend
        m = backend.sim.model
        body_labels = _body_labels(m)
        arrays: dict[str, np.ndarray] = {}
        samples = int(m.vis.quality.offsamples)
        # Multisampling blends segmentation ids at edges; the label render runs without it.
        m.vis.quality.offsamples = 0
        renderer = mujoco.Renderer(m, height=_H, width=_W)
        m.vis.quality.offsamples = samples
        renderer.enable_segmentation_rendering()
        try:
            for k in range(len(_MOVES) + 1):
                if k > 0:
                    env.step(
                        f"try:\n    {_MOVES[k - 1]}\nexcept UnreachableError as e:\n    print(e)"
                    )
                for cam in _CAMERAS:
                    f = backend.render(cam, depth=True)
                    arrays[f"rgb_{k}_{cam}"] = f.rgb
                    arrays[f"depth_{k}_{cam}"] = f.depth.astype(np.float32)
                    arrays[f"label_{k}_{cam}"] = _segment(renderer, backend, cam, body_labels)
                    arrays[f"intrinsics_{k}_{cam}"] = np.asarray(f.intrinsics, dtype=np.float64)
                    arrays[f"cam_to_ws_{k}_{cam}"] = np.asarray(f.cam_to_workspace, dtype=float)
        finally:
            renderer.close()
        name = f"{task}_{preset}_s{seed}"
        np.savez_compressed(out / f"{name}.npz", **arrays)
        return {"scene": name, "task": task, "preset": preset, "seed": seed, "frames": 3}
    finally:
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--tasks", default=",".join(_TASKS))
    ap.add_argument("--presets", default=",".join(_PRESETS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = args.out / "index.jsonl"
    done = set()
    if index.exists():
        done = {json.loads(line)["scene"] for line in index.read_text().splitlines()}
    for task in args.tasks.split(","):
        for preset in args.presets.split(","):
            for seed in _seeds(args.seeds):
                if f"{task}_{preset}_s{seed}" in done:
                    continue
                t0 = time.perf_counter()
                try:
                    rec = _capture(task, preset, seed, args.out)
                except Exception:
                    traceback.print_exc()
                    rec = None
                status = "skipped" if rec is None else "ok"
                print(
                    f"capture task={task} preset={preset} seed={seed} status={status} "
                    f"wall_s={time.perf_counter() - t0:.1f}",
                    flush=True,
                )
                if rec is not None:
                    with index.open("a") as fh:
                        fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
