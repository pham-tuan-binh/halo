#!/usr/bin/env python
"""Probe states: a true-reading teacher episode stopped at its first check turn, the acting arm placed at controlled
offsets from the target there, and every image variant rendered from each placed state.

    python abc-halo/baseline-sample/percept/states.py --out <dir> --scenes 64 --per-scene 12 --workers 20 \
        --exclude abc-halo/baseline-sample/percept/used_pairs.json

Scenes: core-family reach / reach_above rung tasks on train-split seeds (0-9,999) that no teacher dataset used, mild
cameras, the deployment profile (minimal_v2_unaided). The teacher (``TeacherPolicy``, exact readings) runs until it
is about to write its first check cell; the episode stops there (its trace, up to that observation, is the history of
the in-episode variants). From a simulator snapshot of that moment, for each probe state: the acting arm moves (up, across at 0.22 m,
down, in the first orientation of the SDK's position-only order that plans) to the target's top centre plus a
horizontal offset (0.5-40 cm, log-uniform, any direction) at 2.5, 5 or 10 cm over the target's top or at carry height (0.20 m); states whose arm misses the goal by > 1 cm or that
move an object by > 1 cm are dropped. Per state: top view 640x480 and 1280x960, the acting wrist 640x480, the truth
(grasp point and target top on the 0-1000 grid of the top and of the wrist view) and the share of the target's
silhouette visible from the top camera (segmentation render with and without everything else).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

HOVERS = (("hover2.5", 0.025), ("hover5", 0.05), ("hover10", 0.10), ("carry", None))
CARRY_Z = 0.20
TRAVEL_Z = 0.22
TOP_HW = (480, 640)
HI_HW = (960, 1280)


def _grid(uv: tuple[float, float], hw: tuple[int, int]) -> list[int]:
    return [round(uv[0] * 1000.0 / hw[1]), round(uv[1] * 1000.0 / hw[0])]


def _projector(rig: Any, data: Any, camera: str, hw: tuple[int, int]):
    saved = rig.image_size
    rig.image_size = hw
    try:
        (fx, fy, cx, cy), cam_to_w = rig.calibration(data, camera)
    finally:
        rig.image_size = saved
    inv = np.linalg.inv(cam_to_w)

    def project(xyz: Any) -> tuple[float, float, float]:
        p = inv @ np.r_[np.asarray(xyz, float), 1.0]
        return float(fx * p[0] / p[2] + cx), float(fy * p[1] / p[2] + cy), float(p[2])

    return project


def _render(rig: Any, data: Any, camera: str, hw: tuple[int, int]) -> np.ndarray:
    saved = rig.image_size
    rig.image_size = hw
    try:
        return rig.render(data, camera, depth=False, time_s=float(data.time)).rgb
    finally:
        rig.image_size = saved


def _visible_share(model: Any, data: Any, camera: str, target_geoms: set[int], top_uv_px: tuple[float, float]):
    """(visible share of the target's silhouette, target top centre pixel visible) from a segmentation render."""
    import mujoco  # noqa: PLC0415

    renderer = mujoco.Renderer(model, TOP_HW[0], TOP_HW[1])
    try:
        renderer.enable_segmentation_rendering()
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        renderer.update_scene(data, camera=cid)
        seg = renderer.render()
        geom = mujoco.mjtObj.mjOBJ_GEOM

        def mask(s: np.ndarray) -> np.ndarray:
            return (s[..., 1] == int(geom)) & np.isin(s[..., 0], list(target_geoms))

        seen = mask(seg)
        renderer.update_scene(data, camera=cid)
        scene = renderer.scene
        for i in range(scene.ngeom):
            g = scene.geoms[i]
            if not (g.objtype == int(geom) and g.objid in target_geoms):
                g.pos[2] -= 100.0  # everything else out of view: the target's full silhouette
        full = mask(renderer.render())
    finally:
        renderer.close()
    u, v = int(round(top_uv_px[0])), int(round(top_uv_px[1]))
    centre = bool(0 <= v < TOP_HW[0] and 0 <= u < TOP_HW[1] and seen[v, u])
    n_full = int(full.sum())
    return (round(float(seen.sum()) / n_full, 3) if n_full else None), centre, n_full


class _StopAtCheck:
    """Delegates to the teacher; at its first check turn runs ``on_check`` on the live env and ends the episode."""

    def __init__(self, teacher: Any, on_check) -> None:
        self.teacher = teacher
        self.on_check = on_check
        self.fired = False
        self.check_turn: int | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.teacher, name)

    def reset(self, observation: Any) -> None:
        self.teacher.reset(observation)

    def act(self, observation: Any) -> str | None:
        cell = self.teacher.act(observation)
        phase = (self.teacher.last_metadata.get("teacher") or {}).get("phase")
        if not self.fired and phase == "check" and observation.turns_remaining > 1:
            self.fired = True
            self.check_turn = int(observation.turn)
            self.on_check(observation)
            return None
        return cell


def run_scene(spec: dict[str, Any], out: str, per_scene: int) -> dict[str, Any]:
    """Child process: one scene, its trace and its probe states under ``<out>/scenes/<id>``."""
    from abc_harness.contract import ArmTarget, EpisodeLimits, Pose, Waypoint  # noqa: PLC0415
    from abc_harness.orientation import auto_orientation_order  # noqa: PLC0415
    from abc_rl.backend.snapshot import capture_state, restore_state  # noqa: PLC0415
    from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415
    from abc_rl.runner import run_episode  # noqa: PLC0415
    from abc_rl.tasks import get_task  # noqa: PLC0415
    from abc_rl.teacher import NoiseConfig, TeacherConfig, TeacherPolicy  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    t0 = time.time()
    task = get_task(spec["task"])
    env = AbcCodeEnv(
        EnvConfig(
            sdk_profile="minimal_v2_unaided",
            image_size=TOP_HW,
            auto_views=("top",),
            sandbox="subprocess",
            record_video=False,
            perturbation=spec["perturbation"],
        )
    )
    teacher = TeacherPolicy(
        env,
        seed=spec["seed"],
        config=TeacherConfig(interface="minimal_v2_unaided", noise=NoiseConfig(scale=0.0, exact=True)),
    )
    sdir = Path(out) / "scenes" / spec["id"]
    states: list[dict[str, Any]] = []
    rng = random.Random(f"percept:{spec['id']}")

    def on_check(observation: Any) -> None:
        backend = env.backend
        rig, model, data = backend.cameras, backend.sim.model, backend.sim.data
        oracle, arm = teacher.oracle, teacher.arm
        target = oracle.target()
        tgeoms = {int(g) for g in oracle.rung.reader.geoms[target.name]}
        snap = capture_state(backend)
        quat = backend.get_state().arm(arm).pose.quat
        start = backend.get_state().arm(arm).pose.position
        objects0 = {n: np.asarray(b.center) for n, b in oracle.rung.reader.read().objects.items()}
        top = (target.center[0], target.center[1], target.top_z_m)
        tries = 0
        while len(states) < per_scene and tries < per_scene * 4:
            tries += 1
            hover_name, above = HOVERS[len(states) % len(HOVERS)]
            dist = math.exp(rng.uniform(math.log(0.005), math.log(0.40)))
            ang = rng.uniform(0, 2 * math.pi)
            z = CARRY_Z if above is None else target.top_z_m + above
            goal = (top[0] + dist * math.cos(ang), top[1] + dist * math.sin(ang), z)
            if not (0.05 < goal[0] < 0.62 and abs(goal[1]) < 0.62):
                continue
            restore_state(backend, snap)
            backend.physics_steps = snap.physics_steps  # restore_state keeps the budget spent since the capture
            res = None
            for _name, q in auto_orientation_order(quat):
                # Up, across at travel height, down: a straight low path would sweep other objects.
                path = [
                    Waypoint(**{arm: ArmTarget(Pose((start[0], start[1], TRAVEL_Z), q), None)}),
                    Waypoint(**{arm: ArmTarget(Pose((goal[0], goal[1], TRAVEL_Z), q), None)}),
                    Waypoint(**{arm: ArmTarget(Pose(goal, q), None)}),
                ]
                if backend.check(path).status == "ok":
                    res = backend.execute(path)
                    break
            if res is None:
                continue
            tool = np.asarray(backend.get_state().arm(arm).pose.position)
            moved = max(
                float(np.linalg.norm(np.asarray(b.center) - objects0[n]))
                for n, b in oracle.rung.reader.read().objects.items()
                if n in objects0
            )
            if res.status != "ok" or float(np.linalg.norm(tool - goal)) > 0.01 or moved > 0.01:
                continue
            k = len(states)
            name = f"s{k:02d}"
            top_p = _projector(rig, data, "top", TOP_HW)
            wrist_p = _projector(rig, data, f"{arm}_wrist", TOP_HW)
            g_top, t_top = top_p(tool), top_p(top)
            g_w, t_w = wrist_p(tool), wrist_p(top)
            Image.fromarray(_render(rig, data, "top", TOP_HW)).save(sdir / f"{name}-top.png")
            Image.fromarray(_render(rig, data, "top", HI_HW)).save(sdir / f"{name}-top1280.png")
            Image.fromarray(_render(rig, data, f"{arm}_wrist", TOP_HW)).save(sdir / f"{name}-wrist.png")
            vis, centre, n_px = _visible_share(model, data, "top", tgeoms, t_top[:2])
            st = backend.get_state().arm(arm)
            truth_g, truth_t = _grid(g_top[:2], TOP_HW), _grid(t_top[:2], TOP_HW)
            states.append(
                {
                    "state": name,
                    "hover": hover_name,
                    "dist_cm": round(100 * float(np.hypot(*(tool[:2] - np.asarray(top[:2])))), 2),
                    "dxy_m": [round(float(top[0] - tool[0]), 4), round(float(top[1] - tool[1]), 4)],
                    "height_over_top_m": round(float(tool[2] - target.top_z_m), 4),
                    "tool": [round(float(v), 4) for v in tool],
                    "quat": [round(float(v), 4) for v in st.pose.quat],
                    "gripper_opening": float(st.gripper),
                    "truth": {
                        "gripper": truth_g,
                        "target": truth_t,
                        "offset": [truth_t[0] - truth_g[0], truth_t[1] - truth_g[1]],
                        "wrist_gripper": _grid(g_w[:2], TOP_HW),
                        "wrist_target": _grid(t_w[:2], TOP_HW),
                        "wrist_target_in_front": t_w[2] > 0,
                    },
                    "visible_share": vis,
                    "top_centre_visible": centre,
                    "target_px": n_px,
                }
            )
        restore_state(backend, snap)
        meta.update(
            {
                "arm": arm,
                "target": target.name,
                "designator": target.designator,
                "target_top_m": [round(float(v), 4) for v in top],
                "teacher_tool": [round(float(v), 4) for v in backend.get_state().arm(arm).pose.position],
            }
        )

    meta: dict[str, Any] = {}
    sdir.mkdir(parents=True, exist_ok=True)
    policy = _StopAtCheck(teacher, on_check)
    limits = EpisodeLimits(
        max_turns=7,
        max_physics_steps=task.default_limits.max_physics_steps,
        session=task.default_limits.session,
    )
    try:
        summary = run_episode(env, policy, spec["task"], spec["seed"], limits, sdir / "trace")
    finally:
        env.close()
    rec = {
        **spec,
        **meta,
        "check_turn": policy.check_turn,
        "terminal_reason": summary.terminal_reason,
        "states": states,
        "wall_s": round(time.time() - t0, 1),
    }
    (sdir / "scene.json").write_text(json.dumps(rec, indent=1))
    return rec


def _draw(n: int, exclude: set[tuple[str, int]], seed: int) -> list[dict[str, Any]]:
    from abc_rl.tasks import rung_tasks  # noqa: PLC0415

    pool = list(rung_tasks("core", rungs=("reach", "reach_above")))
    families = sorted({t.family for t in pool})
    rng = random.Random(seed)
    specs, used = [], set()
    while len(specs) < n:
        family = families[len(specs) % len(families)]
        task = rng.choice([t for t in pool if t.family == family])
        s = rng.randrange(0, 10_000)
        key = (task.name, s)
        if s in task.excluded_seeds or key in used or key in exclude or (task.name.split(".")[0], s) in exclude:
            continue
        used.add(key)
        specs.append({"id": f"{task.name}-s{s}", "task": task.name, "seed": s, "perturbation": "mild"})
    return specs


def _safe(spec: dict[str, Any], out: str, per_scene: int) -> dict[str, Any]:
    try:
        return run_scene(spec, out, per_scene)
    except Exception as e:  # one scene that fails is recorded, not fatal
        return {**spec, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--scenes", type=int, default=64)
    p.add_argument("--per-scene", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude", type=Path, help="JSON list of [task, seed] pairs used by any training dataset")
    args = p.parse_args()
    exclude = {tuple(x) for x in json.loads(args.exclude.read_text())} if args.exclude else set()
    specs = _draw(args.scenes, exclude, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    done = set()
    index = args.out / "scenes.jsonl"
    if index.exists():
        done = {json.loads(line)["id"] for line in index.read_text().splitlines()}
    todo = [s for s in specs if s["id"] not in done]
    print(f"states scenes={len(specs)} todo={len(todo)} workers={args.workers}", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool, index.open("a") as f:
        for rec in pool.imap_unordered(_safe_star, [(s, str(args.out), args.per_scene) for s in todo]):
            f.write(json.dumps({k: v for k, v in rec.items() if k != "states"} | {"n_states": len(rec.get("states", []))}) + "\n")
            f.flush()
            print(f"scene id={rec['id']} states={len(rec.get('states', []))} err={rec.get('error')} wall_s={rec.get('wall_s')}", flush=True)
    print("states_done", flush=True)


def _safe_star(a: tuple) -> dict[str, Any]:
    return _safe(*a)


if __name__ == "__main__":
    main()
