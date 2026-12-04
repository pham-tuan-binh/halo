"""Per-episode work of the pipeline stages, each run in its own process by the stage driver.

``chunk_episode`` rebuilds a recording, checks it at the source, cuts it into
segments and per-object scripts and builds their start states; ``oracle_episode``
replays the exact expert segments (stage A); ``demo_episode`` runs one
student-plausible demonstration (stage B, or a perturbed one). Each returns a
JSON-safe record; files go under the stage's directory in ``out``.
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

from abc_harness.contract import EpisodeLimits

from ..env import AbcCodeEnv, EnvConfig
from ..runner import run_episode
from ..tasks import get_task
from ..teacher.interface import get_interface
from ..teacher.noise import NoiseConfig
from . import chunk, demo, demo2, expert, offpath, oracle, script, source, starts

#: Seeds below this are the catalogue's train/eval/held-out bands (0-29,999); the release's
#: randomizer seeds lie far above it, and an episode inside it is refused.
MIN_SOURCE_SEED = 30_000


def scaled_noise(scale: float) -> NoiseConfig:
    """The teacher's reading noise with every term (pixels, heights, offsets, misreads) scaled."""
    base = NoiseConfig()
    return NoiseConfig(
        scale=scale,
        height_log_sigma=base.height_log_sigma * scale,
        height_add_sigma_m=base.height_add_sigma_m * scale,
        offset_base_px=base.offset_base_px * scale,
        offset_frac=base.offset_frac * scale,
        misread_prob=base.misread_prob * scale,
        exact=scale == 0,
    )


def _keypose(d: dict[str, Any]) -> chunk.KeyPose:
    return chunk.KeyPose(int(d["t"]), tuple(d["pos"]), tuple(d["quat"]), float(d.get("grip", 1.0)))


def segment_to_dict(s: chunk.Segment) -> dict[str, Any]:
    return {
        "t0": s.t0,
        "t1": s.t1,
        "frames": s.frames,
        "waypoints": [{a: asdict(k) for a, k in wp.items()} for wp in s.waypoints],
        "events": [p.to_dict() for p in s.events],
        "names": s.names,
    }


def segment_from_dict(d: dict[str, Any]) -> chunk.Segment:
    events = [
        chunk.Phase(
            e["name"],
            e["arm"],
            e["t0"],
            e["t1"],
            [],
            e.get("grip"),
            e.get("obj"),
            e.get("anchor", "free"),
            e.get("extra") or {},
        )
        for e in d["events"]
    ]
    wps = [{a: _keypose(k) for a, k in wp.items()} for wp in d["waypoints"]]
    return chunk.Segment(d["t0"], d["t1"], d["frames"], wps, events, events)


def script_from_dict(d: dict[str, Any]) -> script.Script:
    d = dict(d)
    for k in ("grasp", "release", "meet"):
        if d.get(k) is not None:
            d[k] = _keypose(d[k])
    for k in ("held", "between", "second"):
        d[k] = [{a: _keypose(kp) for a, kp in wp.items()} for wp in d.get(k) or []]
    d["retreat"] = [_keypose(kp) for kp in d.get("retreat") or []]
    if d.get("goal") is not None:
        d["goal"] = script.Goal(**d["goal"])
    for k in ("approach", "closing", "frames", "meet_giver"):
        if d.get(k) is not None:
            d[k] = tuple(d[k])
    if d.get("meet_obj") is not None:
        d["meet_obj"] = (tuple(d["meet_obj"][0]), tuple(d["meet_obj"][1]))
    return script.Script(**d)


def chunk_episode(path: str, out: str, *, tol_m: float, script_tol_m: float) -> dict[str, Any]:
    """Source check, segments, scripts and start states of one recording."""
    t0 = time.time()
    ep = source.load_episode(path)
    rec: dict[str, Any] = {
        "episode": ep.id,
        "dataset_task": ep.dataset_task,
        "split": ep.split,
        "seed": ep.seed,
        "frames": len(ep),
    }
    if ep.seed < MIN_SOURCE_SEED:
        return {**rec, "status": "seed_in_catalogue_bands"}
    try:
        backend = expert.rebuild(ep)
    except expert.SceneMismatch as e:
        return {**rec, "status": "scene_mismatch", "why": str(e)}
    try:
        rec["source"] = expert.source_check(backend, ep, stride=2)
        tr = expert.track(backend, ep)
        ph = chunk.phases(tr, tol_m=tol_m)
        segs = chunk.segments(tr, ph)
        rec["chunk"] = chunk.summary(tr, ph)
        scripts, why = script.build_scripts(
            tr, ep.source.family, backend, ep.scene_qpos, ep.randomization, tol_m=script_tol_m
        )
    finally:
        backend.close()
    rec["why_no_script"] = why
    body = {
        "episode_path": str(ep.path),
        "segments": [segment_to_dict(s) for s in segs],
        "scripts": [],
        "starts": {},
    }
    try:
        body["starts"]["0"] = starts.build_start(ep, frame=0, situation=None).to_dict()
    except (starts.StartRejected, expert.SceneMismatch) as e:
        body["start_error"] = str(e)
    for i, sc in enumerate(scripts):
        entry = {"script": sc.to_dict(), "index": i}
        key = str(sc.start_frame)
        if key not in body["starts"]:
            try:
                st = starts.build_start(ep, frame=sc.start_frame, situation=None)
                body["starts"][key] = st.to_dict()
            except (starts.StartRejected, expert.SceneMismatch) as e:
                entry["start_error"] = str(e)
        body["scripts"].append(entry)
    d = Path(out) / "chunk" / ep.source.task
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{ep.id}.json").write_text(json.dumps(body))
    rec.update(
        status="ok",
        scripts=len(scripts),
        starts=len(body["starts"]),
        start_errors=sum("start_error" in e for e in body["scripts"]) + ("start_error" in body),
        wall_s=round(time.time() - t0, 1),
    )
    return rec


def _env(interface: str, perturbation: str = "none") -> AbcCodeEnv:
    iface = get_interface(interface)
    return AbcCodeEnv(
        EnvConfig(
            sdk_profile=iface.sdk_profile,
            image_size=iface.image_size,
            auto_views=("top",),
            sandbox="subprocess",
            record_video=False,
            perturbation=perturbation,
        )
    )


def oracle_episode(chunk_file: str, task: str, seed: int, run_dir: str) -> dict[str, Any]:
    """Stage A: the whole recording's segments with exact key poses from the frame-0 start."""
    body = json.loads(Path(chunk_file).read_text())
    if "0" not in body["starts"]:
        return {"status": "no_start", "why": body.get("start_error")}
    segs = [segment_from_dict(s) for s in body["segments"]]
    cells = oracle.oracle_cells(segs)
    spec = get_task(task)
    env = _env("minimal_v2_unaided")
    lim = EpisodeLimits(
        max_turns=len(cells) + 1,
        max_physics_steps=spec.default_limits.max_physics_steps * 3,
        session=spec.default_limits.session,
    )
    try:
        s = run_episode(
            env,
            oracle.CellListPolicy(cells),
            spec.name,
            seed,
            lim,
            run_dir,
            options={"reset": body["starts"]["0"]},
        )
    finally:
        env.close()
    return {
        "status": "ok",
        "success": bool(s.success),
        "settled_success": s.settled_success,
        "terminal_reason": s.terminal_reason,
        "handover_verdict": s.handover_verdict,
        "cells": len(cells),
        "improvement": s.improvement,
    }


def demo_episode(
    chunk_file: str,
    task: str,
    seed: int,
    index: int,
    run_dir: str,
    *,
    interface: str,
    perturbation: str = "none",
    noise_scale: float = 1.0,
    demo_seed: int = 0,
    inject: dict[str, float] | None = None,
    max_turns: int = 7,
    demo_version: str = "v1",
) -> dict[str, Any]:
    """Stage B: one student-plausible demonstration of script ``index`` from its start."""
    body = json.loads(Path(chunk_file).read_text())
    entry = body["scripts"][index]
    sc = script_from_dict(entry["script"])
    start = body["starts"].get(str(sc.start_frame))
    if start is None:
        return {"status": "no_start", "why": entry.get("start_error")}
    if perturbation != "none":
        start = rebuild_start(body, str(sc.start_frame), perturbation)
        if isinstance(start, str):
            return {"status": "no_start", "why": start}
    last = index == len(body["scripts"]) - 1
    return _run_demo(
        sc,
        start,
        task,
        seed,
        run_dir,
        interface,
        perturbation,
        noise_scale,
        demo_seed,
        inject,
        max_turns,
        last,
        demo_version,
    )


def perturb_episode(
    chunk_file: str,
    task: str,
    seed: int,
    index: int,
    run_dir: str,
    *,
    kind: str,
    interface: str,
    perturbation: str = "none",
    demo_seed: int = 0,
    max_turns: int = 7,
    demo_version: str = "v1",
    noise_scale: float = 1.0,
) -> dict[str, Any]:
    """An off-path start (``offpath.KINDS``) labelled by the pseudo-expert, verified by running it."""
    import numpy as np  # noqa: PLC0415  (numpy is light; keeps the module's imports simulator-only)

    body = json.loads(Path(chunk_file).read_text())
    sc = script_from_dict(body["scripts"][index]["script"])
    base = body["starts"].get(str(sc.start_frame))
    if base is None:
        return {"status": "no_start", "why": body["scripts"][index].get("start_error")}
    rng = np.random.default_rng([demo_seed, 7841])
    ep = source.load_episode(body["episode_path"])
    edit, inject, planned = None, None, {}
    if demo_version == "v2":
        if kind not in offpath.KINDS_V2:
            raise ValueError(f"Expected kind in {offpath.KINDS_V2}, got {kind!r}")
        recorded = sc

        def edit(backend: Any) -> dict[str, Any]:
            rec: dict[str, Any] = {"kind": kind}
            new = recorded
            if kind == "relocate":
                n = offpath.draw_relocate(recorded, backend, rng)
                new = offpath.retarget(recorded, n)
                rec = {**offpath.nudge_edit(task, recorded.obj, n)(backend), "kind": kind}
            elif kind == "displaced":
                rec = offpath.displaced_edit(task, recorded, rng)(backend)
            plan, new = offpath.plan_v2(new, demo2.decide(new), backend, rng)
            planned.update(sc=new, plan=plan)
            return {**rec, "plan": plan}

    elif kind == "nudge":
        n = offpath.draw_nudge(sc, rng)
        sc = offpath.retarget(sc, n)
        edit = offpath.nudge_edit(task, sc.obj, n)
    elif kind == "displaced":
        edit = offpath.displaced_edit(task, sc, rng)
    elif kind == "misread":
        inject = {"first_misread": float(rng.uniform(4.0, 6.0))}
    else:
        raise ValueError(f"Expected kind in {offpath.KINDS}, got {kind!r}")
    try:
        start = starts.build_start(
            ep,
            perturbation=perturbation,
            frame=int(base["params"]["frame"]),
            situation=base["situation"],
            edit=edit,
        ).to_dict()
    except (starts.StartRejected, expert.SceneMismatch, ValueError) as e:
        return {"status": "no_start", "why": str(e), "kind": kind}
    sc = planned.get("sc", sc)
    last = index == len(body["scripts"]) - 1
    rec = _run_demo(
        sc,
        start,
        task,
        seed,
        run_dir,
        interface,
        perturbation,
        noise_scale,
        demo_seed,
        inject,
        max_turns,
        last,
        demo_version,
        planned.get("plan"),
    )
    return {**rec, "kind": kind, "edit": start["params"].get("edit"), "inject": inject}


def _run_demo(
    sc: script.Script,
    start: dict[str, Any],
    task: str,
    seed: int,
    run_dir: str,
    interface: str,
    perturbation: str,
    noise_scale: float,
    demo_seed: int,
    inject: dict[str, float] | None,
    max_turns: int,
    last: bool,
    demo_version: str = "v1",
    plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec = get_task(task)
    env = _env(interface, perturbation)
    lim = EpisodeLimits(
        max_turns=max_turns,
        max_physics_steps=spec.default_limits.max_physics_steps,
        session=spec.default_limits.session,
    )
    cfg = demo.DemoConfig(
        interface=interface,
        noise=scaled_noise(noise_scale),
        axis_sigma_deg=demo.DemoConfig.axis_sigma_deg * noise_scale,
        inject=dict(inject or {}),
        subepisode=sc.family == "bottles" and not last,
        plan=dict(plan or {}),
    )
    cls = demo2.GoalDemonstrator if demo_version == "v2" else demo.TrajDemonstrator
    pol = cls(env, sc, seed=demo_seed, config=cfg)
    try:
        s = run_episode(env, pol, spec.name, seed, lim, run_dir, options={"reset": start})
    except Exception as e:  # a crashing demonstration loses one episode, not the stage
        return {
            "status": "crash",
            "error": f"{type(e).__name__}: {e}",
            "trace": traceback.format_exc(limit=4),
        }
    finally:
        env.close()
    rec = json.loads((Path(run_dir) / "episode.json").read_text())
    native = (rec.get("final") or {}).get("settled_native") or {}
    short = sc.obj[: -len("_joint")] if sc.obj.endswith("_joint") else sc.obj
    # A sub-episode succeeds when its own bottle ends in the bin.
    ok = bool(s.success) if not cfg.subepisode else short in (native.get("bottles_in_bin") or [])
    if sc.family == "handover":
        ok = ok and s.handover_verdict == "completed"
    turns = rec.get("turns") or []
    meta = [((t.get("policy_output") or {}).get("teacher") or {}) for t in turns]
    return {
        "status": "ok",
        "success": ok,
        "native_success": bool(s.success),
        "subepisode": cfg.subepisode,
        "terminal_reason": s.terminal_reason,
        "handover_verdict": s.handover_verdict,
        "turns": s.turns,
        "phases": [m.get("phase") for m in meta],
        "events": sorted({e for m in meta for e in (m.get("events") or [])}),
        "improvement": s.improvement,
        "interface": interface,
        "perturbation": perturbation,
        "family": sc.family,
        "demo_version": demo_version,
    }


def rebuild_start(body: dict[str, Any], key: str, perturbation: str) -> dict[str, Any] | str:
    """The start state ``key`` rebuilt under a perturbation preset (the physics hash changes)."""
    st = body["starts"][key]
    ep = source.load_episode(body["episode_path"])
    try:
        return starts.build_start(
            ep,
            perturbation=perturbation,
            frame=int(st["params"]["frame"]),
            situation=st["situation"],
        ).to_dict()
    except (starts.StartRejected, expert.SceneMismatch) as e:
        return str(e)


def causal_episode(run_dir: str, interface: str, perturbation: str, seed: int) -> dict[str, Any]:
    """The teacher's causal replay of one recorded episode from its own start state."""
    from .checks import causal_check  # noqa: PLC0415  (same package; keeps stage imports light)

    ep = json.loads((Path(run_dir) / "episode.json").read_text())
    env = _env(interface, perturbation or "none")
    try:
        return {"status": "ok", **causal_check(env, ep, seed=seed)}
    finally:
        env.close()
