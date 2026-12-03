#!/usr/bin/env python
"""Q14 scene set: top-camera frames with runner-side ground truth for the pointing probe.

Each scene is reset through ``AbcCodeEnv`` (the training run's render path: 480x640,
the chosen perturbation preset, image noise included), then rendered once more as a
MuJoCo segmentation image of the same camera. Ground truth per target:

- objects: the visible pixels of the object's bodies (segmentation mask), their centroid,
  and the projection of the body centre (for occlusion checks);
- grippers: the projection of the tool-centre point (``RobotState`` pose) and the visible
  pixels of that arm's finger/gripper bodies.

    python baseline-sample/probe/probe_scenes.py --out ~/q14/scenes --per-task 20 --processes 16

Expect ``<out>/scenes.jsonl`` (one record per scene) and ``<out>/<scene>.png`` plus
``<out>/<scene>.<target>.mask.png``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import traceback
from pathlib import Path
from typing import Any

import numpy as np

_H, _W = 480, 640
_TASKS = {
    "handover": 40,
    "bottle_placement": 25,
    "grab_from_clutter": 45,
    "put_relative": 10,
    "spell_cat": 16,
    "spell_dog": 16,
    "spell_fish": 16,
    "spell_abc": 16,
    "spell_yam": 16,
}
_SEED_BASE = 40_000  # outside every dataset split


def _subtree(model: Any, root: int) -> set[int]:
    bodies = {root}
    for b in range(model.nbody):
        p = b
        while p > 0:
            if p == root:
                bodies.add(b)
                break
            p = int(model.body_parentid[p])
    return bodies


def _mask_stats(seg_body: np.ndarray, bodies: set[int]) -> tuple[np.ndarray, dict[str, Any]]:
    mask = np.isin(seg_body, list(bodies))
    n = int(mask.sum())
    if n == 0:
        return mask, {"visible_px": 0}
    rows, cols = np.nonzero(mask)
    return mask, {
        "visible_px": n,
        "centroid_uv": [float(cols.mean()), float(rows.mean())],
        "bbox_uvuv": [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())],
    }


def _project(frame: Any, p_w: np.ndarray) -> tuple[list[float], float]:
    cam_from_ws = np.linalg.inv(np.asarray(frame.cam_to_workspace))
    x, y, z = (cam_from_ws @ np.append(p_w, 1.0))[:3]
    fx, fy, cx, cy = frame.intrinsics
    return [float(fx * x / z + cx), float(fy * y / z + cy)], float(z)


def _targets(env: Any, task: str, instruction: str, scene: dict[str, Any]) -> list[dict[str, Any]]:
    """(name, phrase, bodies) for every object the probe asks about in this scene."""
    m = env.backend.sim.model
    out = []
    joints = [m.joint(j).name for j in range(m.njnt)]

    def by_joint(pattern: str) -> list[tuple[str, int]]:
        return [(n, int(m.jnt_bodyid[j])) for j, n in enumerate(joints) if re.fullmatch(pattern, n)]

    if task == "handover":
        category = (scene.get("inhand_category") or "object").replace("_", " ")
        for _name, body in by_joint(r"task_object_joint"):
            out.append(
                {"target": "object", "phrase": f"the {category} lying on the table", "body": body}
            )
    elif task == "bottle_placement":
        for i, (_name, body) in enumerate(by_joint(r"bottle_\d+_joint")[:2]):
            out.append(
                {
                    "target": f"bottle{i}",
                    "phrase": "the plastic bottle",
                    "body": body,
                    "group": "bottle",
                }
            )
        for b in range(m.nbody):
            if re.search(r"bin", m.body(b).name) and int(m.body_parentid[b]) == 0:
                out.append({"target": "bin", "phrase": "the bin", "body": b})
                break
    elif task == "grab_from_clutter":
        match = re.search(
            r"(?:grab|pick up|pick|get|take)\s+(?:the\s+)?(.+?)(?:\s+and\s|\s+from|\s+out|\.|,|$)",
            instruction,
            re.I,
        )
        phrase = f"the {match.group(1).strip()}" if match else "the target object"
        for _name, body in by_joint(r"target_object_joint"):
            out.append({"target": "object", "phrase": phrase, "body": body})
    elif task.startswith("spell_"):
        letters = by_joint(r"block_([A-Z])_jnt")
        rng = np.random.default_rng(int(scene["seed"]) * 31 + len(task))
        for idx in rng.permutation(len(letters))[:2]:
            name, body = letters[int(idx)]
            letter = re.fullmatch(r"block_([A-Z])_jnt", name).group(1)
            out.append(
                {
                    "target": f"block_{letter}",
                    "phrase": f"the letter block showing the letter {letter}",
                    "body": body,
                }
            )
    return out


def _gripper_bodies(model: Any, arm: str) -> set[int]:
    bodies = set()
    for b in range(model.nbody):
        name = model.body(b).name.lower()
        if re.fullmatch(rf"{arm}_(link_(left|right)_finger|lf_\w+|rf_\w+)", name):
            bodies.add(b)
    return bodies


def _one_scene(args: tuple[str, int, str, str]) -> dict[str, Any] | None:
    task, seed, perturbation, out_dir = args
    import mujoco  # noqa: PLC0415
    from abc_harness.contract import EpisodeLimits  # noqa: PLC0415
    from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415
    from abc_rl.tasks import get_task  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    out = Path(out_dir)
    sid = f"{task}_s{seed}"
    spec = get_task(task)
    env = AbcCodeEnv(
        EnvConfig(
            image_size=(_H, _W),
            perturbation=perturbation,
            enable_depth=True,
            sdk_profile="full",
            record_video=False,
            sandbox="subprocess",
        )
    )
    try:
        _, info = env.reset(
            task,
            seed,
            EpisodeLimits(max_turns=1, max_physics_steps=1000, session=spec.default_limits.session),
        )
        scene = info["scene_config"]
        if scene.get("object_lost_at_reset"):
            return None
        backend = env.backend
        frame = backend.render("top", depth=True)
        Image.fromarray(frame.rgb).save(out / f"{sid}.png")
        m, d = backend.sim.model, backend.sim.data
        cid = backend.cameras._cam_ids["top"]
        # Multisampling blends segmentation colours at edges into other ids; render it without.
        samples = int(m.vis.quality.offsamples)
        m.vis.quality.offsamples = 0
        try:
            with mujoco.Renderer(m, height=_H, width=_W) as r:
                r.enable_segmentation_rendering()
                r.update_scene(d, camera=cid)
                seg = r.render()
        finally:
            m.vis.quality.offsamples = samples
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        seg_body = np.where(geom >= 0, m.geom_bodyid[np.clip(geom, 0, None)], -1)
        w_from_world = np.linalg.inv(np.asarray(backend.world_from_W()))
        targets = []
        for t in _targets(env, task, env.instruction, scene):
            bodies = _subtree(m, t.pop("body"))
            mask, stats = _mask_stats(seg_body, bodies)
            centre_w = (w_from_world @ np.append(d.xpos[min(bodies)], 1.0))[:3]
            proj, depth_m = _project(frame, centre_w)
            Image.fromarray((mask * 255).astype(np.uint8)).save(
                out / f"{sid}.{t['target']}.mask.png"
            )
            targets.append(
                {
                    **t,
                    **stats,
                    "proj_uv": proj,
                    "centre_W": centre_w.round(4).tolist(),
                    "kind": "object",
                }
            )
        state = backend.get_state()
        for arm in ("left", "right"):
            tcp = np.asarray(getattr(state, arm).pose.position)
            proj, z = _project(frame, tcp)
            u, v = int(round(proj[0])), int(round(proj[1]))
            seen_depth = float(frame.depth[v, u]) if 0 <= u < _W and 0 <= v < _H else None
            mask, stats = _mask_stats(seg_body, _gripper_bodies(m, arm))
            Image.fromarray((mask * 255).astype(np.uint8)).save(
                out / f"{sid}.{arm}_gripper.mask.png"
            )
            targets.append(
                {
                    "target": f"{arm}_gripper",
                    "phrase": f"the gripper of the robot's {arm} arm",
                    "kind": "gripper",
                    "proj_uv": proj,
                    "centre_W": tcp.round(4).tolist(),
                    "tcp_occluded": None if seen_depth is None else bool(seen_depth < z - 0.03),
                    **stats,
                }
            )
        return {
            "scene": sid,
            "task": task,
            "seed": seed,
            "perturbation": perturbation,
            "image": f"{sid}.png",
            "width": _W,
            "height": _H,
            "instruction": env.instruction,
            "targets": targets,
            "inhand_category": scene.get("inhand_category"),
        }
    except Exception:
        traceback.print_exc()
        return None
    finally:
        env.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--perturbation", default="mild")
    p.add_argument("--scale", type=float, default=1.0, help="Multiply the per-task scene counts.")
    p.add_argument("--processes", type=int, default=12)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (task, _SEED_BASE + i, args.perturbation, str(args.out))
        for task, n in _TASKS.items()
        for i in range(max(1, int(n * args.scale)))
    ]
    ctx = mp.get_context("spawn")
    with (
        ctx.Pool(args.processes, maxtasksperchild=4) as pool,
        open(args.out / "scenes.jsonl", "w") as f,
    ):
        for rec in pool.imap_unordered(_one_scene, jobs):
            if rec is not None:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"scene {rec['scene']} targets={[t['target'] for t in rec['targets']]}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
