#!/usr/bin/env python
"""Generate privileged-teacher demonstrations on training seeds and turn them into SFT rows.

Subcommands, run in order (``generate`` and ``check`` need the simulator; ``rows``
needs Halo importable, e.g. ``abc-halo/.venv-halo``):

    uv run python dataset/scripts/make_teacher_dataset.py generate --out data/teacher-v1 --episodes 400 --workers 4
    uv run python dataset/scripts/make_teacher_dataset.py check --out data/teacher-v1 --causal-sample 20
    .venv-halo/bin/python dataset/scripts/make_teacher_dataset.py rows --out data/teacher-v1 \
        --halo-config configs/sft-teacher-qwen3.5-9b.yaml
    uv run python dataset/scripts/make_teacher_dataset.py report --out data/teacher-v1

``generate`` draws (rung task, seed, perturbation) from the training split only
(core families, seeds 0-9,999, presets none/mild/strong), runs each episode
through ``abc_rl.runner.run_episode`` with ``TeacherPolicy`` (one simulator per
worker process), and appends one line per episode to ``episodes.jsonl``; the
traces (episode.json, images) go under ``episodes/<id>/``. Everything is a
function of ``--generator-seed``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from abc_rl.tasks import get_task, rung_tasks

TRAIN_SEEDS = (0, 10_000)
#: Held-out material the teacher never touches (abc-halo/dataset/scripts/make_dataset.py).
HELDOUT_TASK_PREFIXES = ("sort_lego", "dish_rack", "spell_bair", "spell_xdof", "spell_agi")
HELDOUT_PERTURBATION = "heldout"
_GOAL_PHASES = ("go", "check", "low", "grasp", "lifted", "carry_check")


def _parse_mix(text: str) -> dict[str, float]:
    out = {}
    for item in text.split(","):
        name, _, weight = item.partition("=")
        out[name.strip()] = float(weight)
    return out


def _draw(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Episode specs: family-balanced rung tasks, weighted rungs, weighted presets, train seeds."""
    rng = random.Random(args.generator_seed)
    rungs = {k: v for k, v in _parse_mix(args.rungs).items() if v > 0}
    presets = _parse_mix(args.perturbations)
    pool = [t for t in rung_tasks("core", rungs=tuple(r for r in rungs if r != "full"))]
    if "full" in rungs:
        from abc_rl.teacher.privileged import SCRATCH_FULL_TASKS

        pool += [get_task(name) for name in SCRATCH_FULL_TASKS]
    if any(t.name.startswith(HELDOUT_TASK_PREFIXES) for t in pool):
        raise RuntimeError("held-out task in the teacher pool")
    families = sorted({t.family for t in pool if (t.rung or "full") in rungs})
    lo, hi = args.seed_range
    if lo < TRAIN_SEEDS[0] or hi > TRAIN_SEEDS[1]:
        raise ValueError(f"Expected seeds inside the train split {TRAIN_SEEDS}, got {(lo, hi)}")
    if HELDOUT_PERTURBATION in presets:
        raise ValueError("The heldout perturbation band is never used for training data")
    from abc_rl.teacher.interface import UNAIDED

    unaided = UNAIDED[args.interface]
    specs, used = [], set()
    while len(specs) < args.episodes:
        family = families[len(specs) % len(families)]
        rung = rng.choices(list(rungs), weights=list(rungs.values()))[0]
        choices = [t for t in pool if t.family == family and (t.rung or "full") == rung]
        if not choices:
            continue
        task = rng.choice(choices)
        seed = rng.randrange(lo, hi)
        if seed in task.excluded_seeds or (task.name, seed) in used:
            continue
        used.add((task.name, seed))
        preset = rng.choices(list(presets), weights=list(presets.values()))[0]
        iface = unaided if rng.random() < args.unaided_share else args.interface
        reading = "noised" if rng.random() < args.noised_share else "true"
        tag = (
            ""
            if iface == args.interface and unaided == args.interface
            else ("-unaided" if iface == unaided else "-aided")
        )
        specs.append(
            {
                "id": f"{task.name}-s{seed}-{preset}{tag}-{reading}",
                "interface": iface,
                "reading_source": reading,
                "noise_scale": args.noise_scale if reading == "noised" else 0.0,
                **(
                    {
                        "explicit_check_readings": True,
                        "offset_readings": False,
                        "keep_occluded_target": bool(getattr(args, "keep_occluded_target", False)),
                        "tags": {
                            "offset_mode": "subtract",
                            **({"dataset": args.dataset} if getattr(args, "dataset", None) else {}),
                        },
                    }
                    if getattr(args, "explicit_check_readings", False)
                    else {}
                ),
                "aided": iface != unaided,
                "check_view": getattr(args, "check_view", "top"),
                "task": task.name,
                "family": task.family,
                "rung": task.rung or "full",
                "seed": seed,
                "perturbation": preset,
            }
        )
    return specs


def _student_one(row: dict[str, Any], sample: int, args_d: dict[str, Any]) -> dict[str, Any]:
    from abc_rl.teacher.student import rollout

    kwargs, max_turns, sampling = args_d["env"], args_d["max_turns"], args_d["sampling"]
    rec = rollout(
        row,
        environment_kwargs=kwargs,
        max_turns=max_turns,
        sampling=sampling,
        base_url=args_d["base_url"],
        model=args_d["model"],
        out_dir=args_d["out"],
        sample=sample,
    )
    return rec


def student(args: argparse.Namespace) -> None:
    """Roll out the served student on train rows; snapshot every non-final turn (teacher-v4 states)."""
    import yaml

    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines()]
    bad = [
        r
        for r in rows
        if not (TRAIN_SEEDS[0] <= int(r["seed"]) < TRAIN_SEEDS[1])
        or r.get("perturbation") == HELDOUT_PERTURBATION
    ]
    if bad or any(r["task"].startswith(HELDOUT_TASK_PREFIXES) for r in rows):
        raise SystemExit("student rollouts use train rows only")
    cfg = yaml.safe_load(Path(args.grpo_config).read_text())
    env = dict(cfg["environment_kwargs"])
    env.pop("max_length_cutoff_recoveries", None)
    if args.sdk_profile:
        env["sdk_profile"] = args.sdk_profile
        for r in rows:
            r["sdk_profile"] = args.sdk_profile
    sampling = {
        "temperature": args.temperature
        if args.temperature is not None
        else float(cfg.get("rollout_temperature", 0.7)),
        "max_tokens": int(cfg.get("rollout_max_tokens", 1536)),
        "max_episode_tokens": int(cfg.get("rollout_max_episode_tokens", 15000)),
    }
    out = Path(args.out) / "student"
    out.mkdir(parents=True, exist_ok=True)
    index = out / "episodes.jsonl"
    done = {json.loads(line)["id"] for line in index.open()} if index.exists() else set()
    args_d = {
        "env": env,
        "max_turns": int(cfg["max_turns"]),
        "sampling": sampling,
        "base_url": args.base_url,
        "model": args.model,
        "out": str(out),
    }
    (out / "student_args.json").write_text(
        json.dumps(
            {**vars(args), "sampling": sampling, "environment_kwargs": env}, indent=1, default=str
        )
    )
    jobs = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, maxtasksperchild=4) as pool, index.open("a") as f:
        for r in rows:
            for k in range(args.samples):
                eid = f"{r['task']}-s{r['seed']}-{r.get('perturbation', 'none')}-k{k}"
                if eid not in done:
                    jobs.append(pool.apply_async(_student_one, (r, k, args_d)))
        ok = n_succ = 0
        for i, job in enumerate(jobs):
            try:
                rec = job.get(timeout=3600)
            except Exception as e:
                rec = {"id": f"job{i}", "ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
            rec["student_adapter"] = args.student_id or args.model
            f.write(json.dumps(rec) + "\n")
            f.flush()
            ok += bool(rec.get("ok"))
            n_succ += bool(rec.get("success"))
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                print(f"student done={i + 1}/{len(jobs)} ok={ok} success={n_succ}", flush=True)


_BINS = ((0.5, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 40.0))


def _bin(d: float) -> str | None:
    for lo, hi in _BINS:
        if lo <= d < hi:
            return f"{lo:g}-{hi:g}cm"
    return None


def select(args: argparse.Namespace) -> None:
    """Stratified student states: every distance bin, all directions, the failure flags first."""
    out = Path(args.out)
    states = []
    for path in sorted((out / "student" / "states").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            st = json.loads(line)
            m = st["metrics"]
            b = _bin(m["dist_xy_cm"])
            if b is None:
                continue
            flags = [k for k in ("moved_away", "unreachable", "too_high", "nudged") if m.get(k)]
            states.append(
                {
                    "path": str(path),
                    "state_id": st["state_id"],
                    "bin": b,
                    "sector": int(m["dir_deg"] // 45),
                    "flags": flags,
                    "dist": m["dist_xy_cm"],
                }
            )
    rng = random.Random(args.seed)
    rng.shuffle(states)
    chosen = []
    by_bin: dict[str, list[dict[str, Any]]] = {}
    for st in states:
        by_bin.setdefault(st["bin"], []).append(st)
    bin_weight = _parse_mix(args.bin_weight) if args.bin_weight else {}
    for bin_name, group in sorted(by_bin.items()):
        quota = int(round(args.per_bin * bin_weight.get(bin_name, 1.0)))
        # Flagged states first (nudged before the other flags when asked), then round-robin
        # over the eight directions.
        group.sort(
            key=lambda x: (
                not x["flags"],
                not (args.nudged_first and "nudged" in x["flags"]),
                rng.random(),
            )
        )
        flagged = [x for x in group if x["flags"]][: int(quota * args.flagged_share)]
        rest = [x for x in group if x not in flagged]
        sectors: dict[int, list[dict[str, Any]]] = {}
        for x in rest:
            sectors.setdefault(x["sector"], []).append(x)
        picked = list(flagged)
        while len(picked) < quota and any(sectors.values()):
            for sec in sorted(sectors):
                if sectors[sec] and len(picked) < quota:
                    picked.append(sectors[sec].pop())
        chosen += picked
    wanted = {x["state_id"]: x for x in chosen}
    adapter = None
    idx_path = out / "student" / "episodes.jsonl"
    if idx_path.exists():
        adapter = next((json.loads(line).get("student_adapter") for line in idx_path.open()), None)
    n = 0
    with open(out / "starts.jsonl", "w") as f:
        for path in sorted({x["path"] for x in chosen}):
            for line in Path(path).read_text().splitlines():
                st = json.loads(line)
                if st["state_id"] not in wanted:
                    continue
                sel = wanted[st["state_id"]]
                reset = {
                    "task": st["task"],
                    "seed": st["seed"],
                    "perturbation": st["perturbation"],
                    "type": "student",
                    "index": n,
                    "difficulty": sel["bin"],
                    "situation": "",
                    "params": st["metrics"],
                    "native_reward": float(st["metrics"]["objective"]),
                    "noop_success": False,
                    "release_success": False,
                    "attempts": 1,
                    "state": st["snapshot"],
                }
                f.write(
                    json.dumps(
                        {
                            "state_id": st["state_id"],
                            "task": st["task"],
                            "seed": st["seed"],
                            "perturbation": st["perturbation"],
                            "bin": sel["bin"],
                            "flags": sel["flags"],
                            "metrics": st["metrics"],
                            "student_adapter": adapter,
                            "reset": reset,
                        }
                    )
                    + "\n"
                )
                n += 1
    counts = Counter(x["bin"] for x in chosen)
    all_counts = Counter(x["bin"] for x in states)
    flags = Counter(fl for x in chosen for fl in x["flags"])
    summary = {
        "states_seen": len(states),
        "by_bin_seen": dict(all_counts),
        "selected": n,
        "by_bin": dict(counts),
        "flags": dict(flags),
    }
    (out / "select.json").write_text(json.dumps(summary, indent=1))
    print("select " + json.dumps(summary))


def _from_starts(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Teacher episodes that begin at selected student states (``select``); unaided, true readings."""
    from abc_rl.teacher.interface import UNAIDED

    specs = []
    for line in Path(args.starts).read_text().splitlines():
        st = json.loads(line)
        if (
            not (TRAIN_SEEDS[0] <= int(st["seed"]) < TRAIN_SEEDS[1])
            or st.get("perturbation") == HELDOUT_PERTURBATION
        ):
            raise SystemExit(f"Start {st['state_id']} is outside the train split")
        task = get_task(st["task"])
        specs.append(
            {
                "id": f"{st['state_id']}-teach",
                "interface": UNAIDED[args.interface],
                "aided": False,
                "reading_source": "true",
                "noise_scale": 0.0,
                "task": task.name,
                "family": task.family,
                "rung": task.rung or "full",
                "seed": int(st["seed"]),
                "perturbation": st.get("perturbation", "none"),
                "explicit_check_readings": True,
                "offset_readings": False,
                "keep_occluded_target": bool(getattr(args, "keep_occluded_target", False)),
                "check_view": getattr(args, "check_view", "top"),
                "tags": {
                    "origin": st.get("origin", "student-state"),
                    "offset_mode": "subtract",
                    **({"dataset": args.dataset} if getattr(args, "dataset", None) else {}),
                    "student_adapter": st.get("student_adapter"),
                    "round": int(args.round),
                    "state_bin": st.get("bin"),
                    "state_flags": st.get("flags"),
                },
                "state_bin": st.get("bin"),
                "start": st["reset"],
            }
        )
    return specs


def _check_modes(specs: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    """teacher-v5 check variants, drawn per episode id (the main draw is unchanged): a share
    carries a static target's reading forward at checks (``target_mode: carried``), and a share
    of from-scratch episodes makes a short first move so the first check follows a large miss."""
    carried = float(getattr(args, "carried_share", 0.0) or 0.0)
    big_miss = float(getattr(args, "big_miss_share", 0.0) or 0.0)
    if getattr(args, "hidden_turns", False):
        for spec in specs:
            spec["hidden_turns"] = True
    if getattr(args, "wrist_moments", False):
        for spec in specs:  # teacher-v7: wrist views before/after closing and releasing
            spec["wrist_moments"] = True
            spec["wrist_correction"] = getattr(args, "wrist_correction", "probe")
            spec["tags"] = {**spec.get("tags", {}), "wrist": "moments"}
    if getattr(args, "verify_stop", False):
        # teacher-v6: stops from evidence, no success detector, a training-only execution offset.
        offsets = _parse_mix(args.offset_mix) if args.offset_mix else {"0": 1.0}
        for spec in specs:
            rng = random.Random(f"{args.generator_seed}:{spec['id']}:v6")
            sigma = float(rng.choices(list(offsets), weights=list(offsets.values()))[0])
            spec.update({"verify_stop": True, "end_on_success": False, "execution_offset_m": sigma})
            spec["tags"] = {**spec.get("tags", {}), "stop": "evidence", "execution_offset_m": sigma}
    if getattr(args, "verify_reread_target", False):
        # teacher-v6b: verify re-reads the target; a share starts from a misjudged first look
        # (carried through the checks) that only the verify turn's fresh reading catches.
        lo, hi = (float(v) for v in args.first_read_error_units.split("-"))
        for spec in specs:
            rng = random.Random(f"{args.generator_seed}:{spec['id']}:v6b")
            spec["verify_reread_target"] = True
            wrong = rng.random() < args.first_read_error_share
            spec["tags"] = {**spec.get("tags", {}), "first_read": "wrong" if wrong else "right"}
            if wrong:
                spec["first_read_error_units"] = round(rng.uniform(lo, hi))
                spec["target_mode"] = "carried"
                spec["tags"]["target_mode"] = "carried"
                spec["id"] += "-misread"
        if not carried and not big_miss:
            return specs
    if not carried and not big_miss:
        return specs
    for spec in specs:
        if not spec.get("explicit_check_readings") or spec.get("first_read_error_units"):
            continue  # a misjudged first look keeps its own (carried) mode
        rng = random.Random(f"{args.generator_seed}:{spec['id']}")
        mode = "carried" if rng.random() < carried else "reread"
        spec["target_mode"] = mode
        spec["tags"] = {**spec.get("tags", {}), "target_mode": mode}
        if "start" not in spec and rng.random() < big_miss:
            spec["first_gain"] = rng.choice([0.3, 0.35, 0.4, 0.45, 0.5])
            spec["tags"]["first_move"] = "big_miss"
            spec["id"] += "-bigmiss"
    return specs


def _make_start(spec: dict[str, Any]) -> dict[str, Any]:
    """The start state a spec names (``start_kind`` goal / offnominal / midtask), made in-process."""
    from abc_rl.teacher.goal_starts import goal_start
    from abc_rl.teacher.midtask_starts import bottle_start
    from abc_rl.teacher.offnominal_starts import offnominal_start

    kind, sub, index = (
        spec["start_kind"],
        spec.get("start_sub", ""),
        int(spec.get("start_index", 0)),
    )
    if kind == "goal":
        return goal_start(spec["task"], spec["seed"], spec["perturbation"], sub, index)
    if kind == "offnominal":
        return offnominal_start(spec["task"], spec["seed"], spec["perturbation"], sub, index)
    if kind == "midtask":
        return bottle_start(spec["task"], spec["seed"], spec["perturbation"], index)
    raise ValueError(f"Expected start_kind in goal / offnominal / midtask, got {kind!r}")


def _run_one(
    spec: dict[str, Any], out: str, noise_scale: float, max_turns: int, offset_readings: bool
) -> dict[str, Any]:
    """Child process: one teacher episode, its trace under ``episodes/<id>``."""
    from abc_harness.contract import EpisodeLimits
    from abc_rl.env import AbcCodeEnv, EnvConfig
    from abc_rl.runner import run_episode
    from abc_rl.tasks import get_task
    from abc_rl.teacher import NoiseConfig, TeacherConfig, TeacherPolicy

    t0 = time.time()
    task = get_task(spec["task"])
    interface = spec["interface"]
    noise = (
        NoiseConfig(scale=noise_scale)
        if spec.get("reading_source", "noised") == "noised"
        else NoiseConfig(scale=0.0, exact=True)
    )
    teacher = TeacherConfig(
        interface=interface,
        noise=noise,
        offset_readings=bool(spec.get("offset_readings", offset_readings)),
        explicit_check_readings=bool(spec.get("explicit_check_readings")),
        keep_occluded_target=bool(spec.get("keep_occluded_target")),
        target_mode=spec.get("target_mode", "reread"),
        first_gain=spec.get("first_gain"),
        stop_on_last_turn=not spec.get("hidden_turns", False),
        verify_stop=bool(spec.get("verify_stop")),
        verify_reread_target=bool(spec.get("verify_reread_target")),
        first_read_error_units=float(spec.get("first_read_error_units") or 0.0),
        stale_read_beside=bool(spec.get("stale_read_beside")),
        check_view=spec.get("check_view", "top"),
        wrist_moments=bool(spec.get("wrist_moments")),
        wrist_correction=spec.get("wrist_correction", "probe"),
        goal_nominal_check=bool(spec.get("goal_nominal_check", True)),
        tags=dict(spec.get("tags") or {}),
    )
    start = spec.pop("start", None)  # a restored state (teacher-v4): the episode begins there
    if start is None and spec.get("start_kind"):
        # The one-version data step: the start is made here, from the spec alone.
        made = _make_start(spec)
        if "skipped" in made:
            return {**spec, "skipped": made["skipped"], "wall_s": round(time.time() - t0, 1)}
        start = made["reset"]
    from abc_rl.teacher import get_interface

    iface = get_interface(interface)
    env = AbcCodeEnv(
        EnvConfig(
            sdk_profile=iface.sdk_profile,
            image_size=iface.image_size,
            auto_views=("top",),
            sandbox="subprocess",
            record_video=False,
            perturbation=spec["perturbation"],
            end_on_success=bool(spec.get("end_on_success", True)),
            execution_offset_m=float(spec.get("execution_offset_m", 0.0)),
        )
    )
    limits = EpisodeLimits(
        max_turns=max_turns,
        max_physics_steps=task.default_limits.max_physics_steps,
        session=task.default_limits.session,
    )
    policy = TeacherPolicy(env, seed=spec["seed"], config=teacher)
    if spec.get(
        "record_timeline"
    ):  # the viewer's state timeline, beside episode.json (not in rows)
        from abc_rl.teacher.timeline import TimelineRecorder

        policy = TimelineRecorder(policy)
    run_dir = Path(out) / "episodes" / spec["id"]
    captured: dict[str, Any] = {}
    close = env.close

    def close_and_keep_offsets() -> None:
        # run_episode closes the env; the backend's offset log goes with it.
        backend = getattr(env, "_backend", None)
        captured["offsets"] = list(getattr(backend, "execution_offsets", None) or [])
        captured["fallbacks"] = int(getattr(backend, "execution_offset_fallbacks", 0))
        close()

    env.close = close_and_keep_offsets
    summary = run_episode(
        env,
        policy,
        spec["task"],
        spec["seed"],
        limits,
        run_dir,
        options={"reset": start} if start else None,
    )
    if spec.get("record_timeline") and run_dir.exists():
        policy.write(run_dir)
    record = {**spec, "summary": summary.to_dict(), "wall_s": round(time.time() - t0, 1)}
    offsets = captured.get("offsets")
    if offsets:
        # Training-only aid: the commanded-to-reached offset of every arm move (m).
        record["execution_offsets"] = [[round(x, 4), round(y, 4)] for x, y in offsets]
        # Moves planned as commanded because the offset target was out of reach.
        record["execution_offset_fallbacks"] = captured.get("fallbacks", 0)
    episode_path = run_dir / "episode.json"
    if episode_path.exists():
        doc = json.loads(episode_path.read_text())
        turns = doc.get("turns") or []
        meta = [((t.get("policy_output") or {}).get("teacher") or {}) for t in turns]
        record.update(
            {
                "phases": [m.get("phase") for m in meta],
                "events": sorted({e for m in meta for e in (m.get("events") or [])}),
                "teacher": {
                    k: v for k, v in (meta[0].get("episode") or {}).items() if k != "privileged"
                }
                if meta
                else None,
                "n_readings": sum(len(m.get("readings") or []) for m in meta),
                "reread_shifts": (meta[-1].get("reread_shifts") or []) if meta else [],
                "done_message": _done_message(turns),
            }
        )
    return record


#: Keys a generate record adds to its spec: what ``--respec`` strips to get the spec back.
_RESULT_KEYS = (
    "summary",
    "wall_s",
    "phases",
    "events",
    "teacher",
    "n_readings",
    "done_message",
    "error",
    "execution_offsets",
    "execution_offset_fallbacks",
    "reread_shifts",
    "skipped",
)


def _respec(args: argparse.Namespace) -> list[dict[str, Any]]:
    """The specs of earlier episodes (their records, one id per line in ``--respec-ids``) under
    ``--interface``: the same task, seed, start, offset and check modes, for a paired rerun."""
    ids = Path(args.respec_ids).read_text().split()
    keep = set(ids)
    by_id = {}
    for path in args.respec.split(","):
        for line in Path(path).read_text().splitlines():
            rec = json.loads(line)
            if rec["id"] in keep:
                if "state_bin" in rec:
                    raise SystemExit(f"{rec['id']} began at a restored state its record omits")
                by_id[rec["id"]] = {k: v for k, v in rec.items() if k not in _RESULT_KEYS}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} --respec-ids not in --respec records, e.g. {missing[:3]}")
    return [{**by_id[i], "interface": args.interface} for i in ids]


def generate(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.respec:
        specs = _respec(args)
    else:
        specs = _check_modes(_from_starts(args) if args.starts else _draw(args), args)
    from abc_harness.profiles import PROFILES
    from abc_rl.teacher import get_interface

    missing = sorted({get_interface(s["interface"]).sdk_profile for s in specs} - set(PROFILES))
    if missing:
        raise SystemExit(
            f"SDK profile(s) {missing} do not exist in this checkout (abc_harness.profiles: "
            f"{sorted(PROFILES)}); set --unaided-share 0 or wait for the profile."
        )
    done_ids = set()
    results = out / "episodes.jsonl"
    if results.exists():
        done_ids = {json.loads(line)["id"] for line in results.open()}
    todo = [s for s in specs if s["id"] not in done_ids]
    print(f"generate episodes={len(specs)} todo={len(todo)} workers={args.workers}", flush=True)
    (out / "generate_args.json").write_text(json.dumps(vars(args), indent=1, default=str))
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool, results.open("a") as f:
        jobs = [
            pool.apply_async(
                _run_one,
                (s, str(out), args.noise_scale, args.max_turns, not args.no_offset_readings),
            )
            for s in todo
        ]
        n_ok = 0
        for i, job in enumerate(jobs):
            try:
                rec = job.get(timeout=args.episode_timeout_s)
            except Exception as e:  # a crashed worker or a timeout loses one episode, not the run
                rec = {**todo[i], "error": f"{type(e).__name__}: {e}"[:500]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            s = rec.get("summary") or {}
            n_ok += bool(s.get("success"))
            print(
                f"episode i={i + 1}/{len(jobs)} id={rec['id']} success={s.get('success')} "
                f"turns={s.get('turns')} reason={s.get('terminal_reason')} wall_s={rec.get('wall_s')} ok={n_ok}",
                flush=True,
            )


def _records(out: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (out / "episodes.jsonl").open()]


def _done_message(turns: list[dict[str, Any]]) -> str | None:
    """The message of the episode's done() call as the cell feedback reports it, if any."""
    for t in reversed(turns):
        fb = (t.get("observation_after") or {}).get("feedback") or ""
        for line in fb.splitlines():
            if line.startswith("done() called"):
                return line.partition(": ")[2] or ""
    return None


def outcome(r: dict[str, Any]) -> str:
    """success | honest_failure | wrong_claim | no_stop | invalid for one generated episode.

    teacher-v6 (no success detector): success = the teacher's own done() claims success and the
    settled state passes; honest_failure = it reports "Not completed" and the state fails;
    wrong_claim = the claim and the settled state disagree; no_stop = the silent cap ended it."""
    s = r.get("summary") or {}
    if s.get("infrastructure_failure") or r.get("error") or not r.get("phases"):
        return "invalid"
    if not r.get("verify_stop"):
        if s.get("success"):
            return "success"
        return "honest_failure" if "honest_stop" in (r.get("events") or []) else "no_stop"
    msg = r.get("done_message")
    if msg is None:
        return "no_stop"
    claims = not msg.startswith("Not completed")
    passed = bool(s.get("settled_success"))
    if claims == passed:
        return "success" if passed else "honest_failure"
    return "wrong_claim"


def kept_episodes(
    records: list[dict[str, Any]], failure_share: float, seed: int = 0
) -> list[dict[str, Any]]:
    """Successes reached by a goal-directed cell, plus at most ``failure_share`` honest stops."""
    good, honest = [], []
    for r in records:
        s = r.get("summary") or {}
        phases = r.get("phases") or []
        if s.get("infrastructure_failure") or r.get("error") or not phases:
            continue
        kind = outcome(r)
        if kind == "success" and (r.get("verify_stop") or phases[-1] in _GOAL_PHASES):
            good.append({**r, "kind": "success"})
        elif kind == "honest_failure" and (
            r.get("verify_stop") or "honest_stop" in (r.get("events") or [])
        ):
            honest.append({**r, "kind": "honest_failure"})
    rng = random.Random(seed)
    rng.shuffle(honest)
    n_fail = int(round(failure_share * len(good) / max(1e-9, 1.0 - failure_share)))
    return good + honest[:n_fail]


def report(args: argparse.Namespace) -> None:
    """Success per profile, rung, family and perturbation, as a markdown table."""
    recs = _records(Path(args.out))
    table: dict[tuple, list[int]] = {}
    for r in recs:
        s = r.get("summary") or {}
        key = (r.get("interface", "minimal"), r["rung"], r["family"], r["perturbation"])
        cell = table.setdefault(key, [0, 0, 0])
        if r.get("error") or s.get("infrastructure_failure"):
            cell[2] += 1
        else:
            cell[0] += outcome(r) == "success"
            cell[1] += 1
    print("| profile | rung | family | perturbation | success / valid | invalid (reset/crash) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for (iface, rung, fam, pert), (ok, n, bad) in sorted(table.items()):
        print(f"| {iface} | {rung} | {fam} | {pert} | {ok}/{n} | {bad} |")
    for level in (
        lambda k: (k[0], k[1]),
        lambda k: (k[0], "family", k[2]),
        lambda k: (k[0], "perturbation", k[3]),
    ):
        agg: dict[tuple, list[int]] = {}
        for key, (ok, n, _) in table.items():
            a = agg.setdefault(level(key), [0, 0])
            a[0] += ok
            a[1] += n
        for key, (ok, n) in sorted(agg.items()):
            print(" ".join(key) + f" success={ok}/{n}")
    events = Counter(e for r in recs for e in (r.get("events") or []))
    print("events", dict(events))
    outcomes = Counter(outcome(r) for r in recs)
    print("outcomes", dict(outcomes))
    claims = outcomes["success"] + outcomes["wrong_claim"]
    if any(r.get("verify_stop") for r in recs) and claims:
        # How often the teacher's own done() verdict matches the settled state.
        print(
            f"stop precision {(outcomes['success'] + outcomes['honest_failure']) / max(1, claims + outcomes['honest_failure']):.3f}"
        )
    turns = Counter(len(r.get("phases") or []) for r in recs if outcome(r) == "success")
    print("turns of successes", dict(sorted(turns.items())))
    offs = [np.hypot(*o) for r in recs for o in (r.get("execution_offsets") or [])]
    if offs:
        q = np.quantile(offs, [0.5, 0.9, 0.99])
        print(
            f"execution offsets (m): n={len(offs)} median={q[0]:.4f} p90={q[1]:.4f} p99={q[2]:.4f} max={max(offs):.4f}"
        )


def _check_one(run_dir: str, causal: bool, seed: int, perturbation: str) -> dict[str, Any]:
    """Child process: leak scan and span check; with ``causal`` the replay check too."""
    from abc_rl.teacher.checks import causal_check, leak_scan, load_episode, readings_cover_cells

    ep = load_episode(run_dir)
    first = ((ep["turns"][0].get("policy_output") or {}).get("teacher") or {}).get("episode") or {}
    out = {
        "id": Path(run_dir).name,
        "leaks": leak_scan(ep, first.get("privileged") or {}),
        "span_problems": readings_cover_cells(ep),
        "has_privileged_record": bool(first.get("privileged")),
    }
    if causal:
        from abc_rl.env import AbcCodeEnv, EnvConfig

        cfg = ep.get("env_config") or {}
        env = AbcCodeEnv(
            EnvConfig(
                sdk_profile=cfg.get("sdk_profile", "minimal"),
                image_size=tuple(cfg.get("image_size") or (480, 640)),
                auto_views=("top",),
                sandbox="subprocess",
                record_video=False,
                perturbation=perturbation,
                # teacher-v6: replay under the episode's own settings (no detector, the offset aid).
                end_on_success=bool(cfg.get("end_on_success", True)),
                execution_offset_m=float(cfg.get("execution_offset_m") or 0.0),
            )
        )
        try:
            out["causal"] = causal_check(env, ep, seed=seed)
        finally:
            env.close()
    return out


def check(args: argparse.Namespace) -> None:
    out = Path(args.out)
    kept = kept_episodes(_records(out), args.failure_share)
    rng = random.Random(args.seed)
    causal_ids = {r["id"] for r in rng.sample(kept, min(args.causal_sample, len(kept)))}
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
        jobs = [
            pool.apply_async(
                _check_one,
                (
                    str(out / "episodes" / r["id"]),
                    r["id"] in causal_ids,
                    args.seed,
                    r["perturbation"],
                ),
            )
            for r in kept
        ]
        for job in jobs:
            results.append(job.get(timeout=1800))
    leaks = [
        r for r in results if r["leaks"] or r["span_problems"] or not r["has_privileged_record"]
    ]
    causal = [r for r in results if "causal" in r]
    summary = {
        "episodes_scanned": len(results),
        "episodes_with_leaks_or_span_problems": len(leaks),
        "causal_checked": len(causal),
        "causal_pass": sum(r["causal"]["causal"] for r in causal),
        "causal_turns_checked": sum(len(r["causal"]["max_change_m_by_turn"]) for r in causal),
        "causal_turns_changed": sum(
            sum(v > 0.005 for v in r["causal"]["max_change_m_by_turn"].values()) for r in causal
        ),
        "determinism_max_m": max((r["causal"]["determinism_m"] for r in causal), default=None),
    }
    (out / "checks.json").write_text(
        json.dumps({"summary": summary, "episodes": results}, indent=1)
    )
    print("check " + " ".join(f"{k}={v}" for k, v in summary.items()))
    for r in leaks[:10]:
        print("problem", r["id"], r["leaks"][:3], r["span_problems"][:3])


_DEFAULT_ENV_KWARGS = {
    # docs/halo_gpu/abc-9b-image.yaml: the image-mode GRPO settings measured on 1+1 H100
    "observation": "image",
    "image_size": [480, 640],
    "max_images_per_observation": 2,
    "image_history_turns": 3,
    "max_prompt_images": 6,
    "sdk_profile": "minimal",
    "sandbox": "subprocess",
}


def _env_settings(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    if args.grpo_config:
        import yaml

        cfg = yaml.safe_load(Path(args.grpo_config).read_text())
        kwargs = dict(cfg["environment_kwargs"])
        kwargs.pop("max_length_cutoff_recoveries", None)
        return kwargs, int(cfg["max_turns"])
    return dict(_DEFAULT_ENV_KWARGS), args.max_turns


def rows(args: argparse.Namespace) -> None:
    from abc_rl.adapters.sft_abc_code import write_rows
    from abc_rl.teacher.checks import diversity, load_episode

    out = Path(args.out)
    recs = _records(out)
    kept = kept_episodes(recs, args.failure_share)
    kwargs, max_turns = _env_settings(args)
    data = out / "sft"
    stats = write_rows(
        [out / "episodes" / r["id"] for r in kept],
        data,
        environment_kwargs=kwargs,
        max_turns=max_turns,
        image_root=args.image_root,
        history_redaction=args.history_redaction,
        workers=args.workers,
        full_episode=args.full_episode_rows,
        require_seen_images=args.require_seen_images,
    )
    div = diversity([load_episode(out / "episodes" / r["id"]) for r in kept])
    checks = (
        json.loads((out / "checks.json").read_text())["summary"]
        if (out / "checks.json").exists()
        else None
    )
    gen = json.loads((out / "generate_args.json").read_text())
    count = lambda key: dict(sorted(Counter(str(r[key]) for r in kept).items()))  # noqa: E731
    manifest = {
        "format": "abc-teacher-sft/1",
        "purpose": "Warm start for multi-turn GRPO in the White Circle Halo Competition (abc_code environment).",
        "file": "sft/train.jsonl",
        "conversation_field": "messages",
        "episodes": len(kept),
        "kinds": count("kind"),
        "by_rung": count("rung"),
        "by_family": count("family"),
        "by_perturbation": count("perturbation"),
        "by_task": count("task"),
        "by_interface": count("interface"),
        "by_reading_source": count("reading_source"),
        "by_state_bin": dict(
            sorted(Counter(str(r.get("state_bin")) for r in kept if r.get("state_bin")).items())
        ),
        "origin": sorted({(r.get("tags") or {}).get("origin", "teacher") for r in kept}),
        "round": sorted(
            {(r.get("tags") or {}).get("round") for r in kept if (r.get("tags") or {}).get("round")}
        ),
        "student_adapter": sorted(
            {
                str((r.get("tags") or {}).get("student_adapter"))
                for r in kept
                if (r.get("tags") or {}).get("student_adapter")
            }
        ),
        "history_redaction": args.history_redaction,
        "rows": stats["rows"],
        "images": stats["images"],
        "tokens_est": stats["tokens_est"],
        "assistant_turn_repetition": stats["assistant_turn_repetition"],
        "unseen_image_readings": stats["unseen_image_readings"],
        "row_lengths": stats["row_lengths"],
        "full_episode_rows": stats["full_episode_rows"],
        "contract": args.grpo_config,
        "generated_episodes": len(recs),
        "generated_successes": sum(bool((r.get("summary") or {}).get("success")) for r in recs),
        "split": {
            "source_split": "train (abc-halo/dataset/scripts/make_dataset.py)",
            "seed_range": gen.get("seed_range"),
            "families": sorted({r["family"] for r in kept}),
            "perturbations": sorted({r["perturbation"] for r in kept}),
            "never_used": {
                "families": ["lego_sorting", "dish_rack"],
                "spell_words": ["bair", "xdof", "agi"],
                "seeds": ">= 10,000 (eval and heldout splits)",
                "perturbation": "heldout",
            },
            "pairs": sorted([r["task"], r["seed"]] for r in kept),
        },
        "environment_kwargs": kwargs,
        "max_turns": max_turns,
        "generator": gen,
        "teacher": (kept[0].get("teacher") or {}).get("interface") if kept else None,
        "checks": checks,
        "diversity": div,
        "revision": _git_revision(),
    }
    (data / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (data / "README.md").write_text(_card(manifest))
    print(
        f"rows episodes={len(kept)} rows={stats['rows']} images={stats['images']} "
        f"unseen_image_readings={stats['unseen_image_readings']['turns']} "
        f"lengths={json.dumps(stats['row_lengths'])} out={data}"
    )


def _state_one(row: dict[str, Any], out: str, interface: str) -> dict[str, Any]:
    """Child process: restore one reset state, record its top view and what it shows."""
    from abc_harness.contract import EpisodeLimits
    from abc_rl.env import AbcCodeEnv, EnvConfig
    from abc_rl.tasks import get_task
    from abc_rl.teacher import get_interface
    from abc_rl.teacher.truth import scene_truth
    from abc_rl.trace import TraceRecorder

    iface = get_interface(interface)
    spec = get_task(row["task"])
    env = AbcCodeEnv(
        EnvConfig(
            sdk_profile=iface.sdk_profile,
            image_size=iface.image_size,
            auto_views=("top",),
            sandbox="subprocess",
            record_video=False,
            perturbation=row.get("perturbation", "mild"),
        )
    )
    rid = f"state-{row['id'].removeprefix('reset-')}-{'unaided' if iface.gripper_by == 'eye' else 'aided'}"
    try:
        limits = EpisodeLimits(
            max_turns=7,
            max_physics_steps=spec.default_limits.max_physics_steps,
            session=spec.default_limits.session,
        )
        obs, info = env.reset(
            task=row["task"], seed=int(row["seed"]), limits=limits, options={"reset": row["reset"]}
        )
        truth = [scene_truth(env, im.time_s) for im in obs.images if im.camera == "top"]
        rec = TraceRecorder(Path(out) / "states" / rid)
        rec.start(obs=obs, info=info, policy_name="perception-state")
        rec.doc["state_truth"] = truth
        rec.doc["reset_type"] = row.get("reset_type")
        rec.finish({"task": row["task"], "seed": row["seed"]})
        return {
            "id": rid,
            "task": row["task"],
            "seed": int(row["seed"]),
            "interface": interface,
            "ok": True,
        }
    except Exception as e:  # a state that does not restore is skipped, with its reason
        return {
            "id": rid,
            "task": row["task"],
            "seed": int(row["seed"]),
            "ok": False,
            "error": f"{type(e).__name__}: {e}"[:300],
        }
    finally:
        env.close()


def states(args: argparse.Namespace) -> None:
    """Render reset states (``make_reset_states.py`` rows) for perception rows; train seeds only."""
    from abc_rl.teacher.interface import UNAIDED

    rows = [json.loads(line) for path in args.rows for line in Path(path).read_text().splitlines()]
    bad = [
        r
        for r in rows
        if not (TRAIN_SEEDS[0] <= int(r["seed"]) < TRAIN_SEEDS[1])
        or r.get("perturbation") == HELDOUT_PERTURBATION
    ]
    if bad:
        raise SystemExit(f"{len(bad)} reset rows outside the train split / with the heldout band")
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.max_states] if args.max_states else rows
    out = Path(args.out)
    (out / "states").mkdir(parents=True, exist_ok=True)
    done = set()
    index = out / "states.jsonl"
    if index.exists():
        done = {json.loads(line)["source_id"] for line in index.open()}
    unaided = UNAIDED[args.interface]
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool, index.open("a") as f:
        jobs = []
        for r in rows:
            if r["id"] in done:
                continue
            iface = unaided if rng.random() < args.unaided_share else args.interface
            jobs.append((r, pool.apply_async(_state_one, (r, str(out), iface))))
        ok = 0
        for r, job in jobs:
            try:
                rec = job.get(timeout=600)
            except Exception as e:
                rec = {"id": r["id"], "ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
            rec["source_id"] = r["id"]
            rec["reset_type"] = r.get("reset_type")
            f.write(json.dumps(rec) + "\n")
            f.flush()
            ok += bool(rec.get("ok"))
    print(f"states rendered={ok} of {len(jobs)} out={out / 'states'}")


def recontract(args: argparse.Namespace) -> None:
    """Per-turn rows rendered under a contract that dropped older images -> one full-history row
    per episode under a contract that keeps every image (rows and images only, no simulator)."""
    import yaml  # noqa: PLC0415
    from abc_halo import prompts  # noqa: PLC0415  (Halo venv)
    from abc_rl.adapters.sft_abc_code import full_history_rows  # noqa: PLC0415

    kwargs = (yaml.safe_load(Path(args.grpo_config).read_text()) or {})["environment_kwargs"]
    if kwargs.get("image_history_turns") != "all":
        raise SystemExit(f"{args.grpo_config} does not keep every image (image_history_turns)")
    hidden = kwargs.get("show_turn_budget") is False
    rows = [json.loads(line) for line in Path(args.rows).open()]
    out_rows = full_history_rows(
        rows,
        system_fn=prompts.system_without_turns if hidden else (lambda t: t),
        user_text_fn=prompts.user_text_without_turns if hidden else (lambda t: t),
        contract=Path(args.grpo_config).stem,
        image_size=kwargs.get("image_size", (480, 640)),
    )
    unseen = sum(r["unseen_image_readings"] for r in out_rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    import numpy as np  # noqa: PLC0415

    def dist(key: str) -> dict[str, int]:
        v = [r[key] for r in out_rows]
        return {"median": int(np.median(v)), "p95": int(np.quantile(v, 0.95)), "max": int(max(v))}

    stats = {
        "rows_in": len(rows),
        "rows": len(out_rows),
        "assistant_turns": sum(r["n_assistant"] for r in out_rows),
        "unseen_image_readings": unseen,
        "tokens_est": dist("tokens_est"),
        "n_images": dist("n_images"),
        "contract": args.grpo_config,
    }
    Path(args.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    print("recontract", json.dumps(stats))
    if unseen:
        raise SystemExit(f"{unseen} trained turns read an image the row lacks")


def _replay_one(job: tuple[str, str]) -> dict[str, Any]:
    """Child process: replay one recorded full-task episode with the detector off, then verify."""
    from abc_rl.teacher.replay_verify import replay_verify

    src, out = Path(job[0]), Path(job[1])
    ep = json.loads((src / "episode.json").read_text())
    rid = src.name
    spec = get_task(ep["task"])
    pert = (ep.get("scene_config") or {}).get("perturbation")
    record: dict[str, Any] = {
        "id": rid,
        "task": ep["task"],
        "family": spec.family,
        "rung": spec.rung or "full",
        "seed": int(ep["seed"]),
        "perturbation": (pert.get("preset") if isinstance(pert, dict) else pert) or "none",
        "interface": (ep.get("env_config") or {}).get("sdk_profile"),
        "reading_source": "true",
        "verify_stop": True,
        "tags": {"origin": "traj-v2-replay", "source_run": rid, "stop": "evidence"},
    }
    t0 = time.time()
    try:
        record["summary"] = replay_verify(src, out / "episodes" / rid)
    except Exception as e:  # a scene that cannot be rebuilt or re-planned: counted, not fatal
        record["error"] = f"{type(e).__name__}: {e}"[:300]
        return record
    doc = json.loads((out / "episodes" / rid / "episode.json").read_text())
    turns = doc.get("turns") or []
    meta = [((t.get("policy_output") or {}).get("teacher") or {}) for t in turns]
    record.update(
        {
            "phases": [m.get("phase") for m in meta],
            "events": sorted({e for m in meta for e in (m.get("events") or [])}),
            "done_message": _done_message(turns),
            "wall_s": round(time.time() - t0, 1),
        }
    )
    return record


def replay(args: argparse.Namespace) -> None:
    """traj-v2 full-task episodes replayed with the success detector off, ending in a verify turn."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "generate_args.json").write_text(
        json.dumps({"cmd": "replay", **vars(args)}, indent=1, default=str)
    )
    dirs = [line.strip() for line in Path(args.list).read_text().splitlines() if line.strip()]
    done_ids = set()
    if (out / "episodes.jsonl").exists():
        done_ids = {json.loads(line)["id"] for line in (out / "episodes.jsonl").open()}
    jobs = [
        (str(Path(args.src) / d), str(out))
        for d in dirs
        if Path(d).name not in done_ids and (Path(args.src) / d / "episode.json").exists()
    ]
    print(f"replay episodes={len(dirs)} todo={len(jobs)} workers={args.workers}", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool, open(out / "episodes.jsonl", "a") as f:
        for i, rec in enumerate(pool.imap_unordered(_replay_one, jobs), 1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"replay {i}/{len(jobs)} last={rec['id']} outcome={outcome(rec)}", flush=True)


def _mid_one(job: tuple[str, int, str, int]) -> dict[str, Any]:
    from abc_rl.teacher.midtask_starts import bottle_start

    try:
        return bottle_start(*job)
    except Exception as e:  # a scene the generator cannot handle: counted, not fatal
        return {"skipped": f"{type(e).__name__}: {e}"}


def midtask_starts(args: argparse.Namespace) -> None:
    """teacher-v6 full bottle tasks: starts with every bottle but one in the bin (train seeds)."""
    from abc_rl.teacher.midtask_starts import BOTTLE_TASKS

    rng = random.Random(args.generator_seed)
    presets = _parse_mix(args.perturbations)
    jobs, used = [], set()
    while len(jobs) < args.n:
        task = BOTTLE_TASKS[len(jobs) % len(BOTTLE_TASKS)]
        seed = rng.randrange(*TRAIN_SEEDS)
        if seed in get_task(task).excluded_seeds or (task, seed) in used:
            continue
        used.add((task, seed))
        preset = rng.choices(list(presets), weights=list(presets.values()))[0]
        jobs.append((task, seed, preset, len(jobs)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    skipped: Counter = Counter()
    kept: Counter = Counter()
    with mp.get_context("spawn").Pool(args.workers) as pool_, open(out, "w") as f:
        for rec in pool_.imap_unordered(_mid_one, jobs):
            if "skipped" in rec:
                skipped[rec["skipped"].split(":")[0]] += 1
                continue
            kept[rec["task"]] += 1
            f.write(json.dumps(rec) + "\n")
    print(
        "midtask-starts",
        json.dumps({"drawn": len(jobs), "kept": dict(kept), "skipped": dict(skipped)}),
    )


#: A give-up that follows a real attempt: the object slipped, or it rests off the goal after a
#: release (teacher cells and traj-v2's recorded and appended stops), not a re-approach loop.
_REAL_ATTEMPT = ("slipped", "rests ", "no longer in", "closed to", "outside ")
_GRASP_RUNGS = ("touch", "grasp_lift", "carry_to", "full")


def checks_before_close(record: dict[str, Any]) -> int:
    """Correction checks before the first closing turn of a teacher episode."""
    n = 0
    for p in record.get("phases") or []:
        if p == "grasp":
            break
        n += p == "check"
    return n


def select_rows(args: argparse.Namespace) -> None:
    """v6b: the episodes whose rows enter a mix. Successes; give-ups only after a real attempt and
    at most ``--give-up-share`` of a rung and family's successes; no grasp-rung row with ``--max-checks`` or
    more checks before the first close; no row over ``--max-tokens`` exact tokens."""
    recs = [json.loads(line) for line in Path(args.records).open()]
    tokens: dict[str, int] = {}
    for r in json.loads(Path(args.tokens).read_text())["per_row"]:
        if Path(r["file"]).parent.name == args.stage:
            tokens[r["id"].rsplit("-t", 1)[0]] = r["tokens"]
    why: Counter = Counter()
    good: dict[str, list[dict[str, Any]]] = {}
    give_ups: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        kind = outcome(r)
        if kind not in ("success", "honest_failure"):
            why[kind] += 1
            continue
        mode = r.get("target_mode") or (r.get("tags") or {}).get("target_mode")
        if r["rung"] in args.drop_rungs.split(",") or (
            r["rung"] in args.drop_carried_rungs.split(",") and mode == "carried"
        ):
            why["rung left out"] += 1
            continue
        n = tokens.get(r["id"])
        if n is None:
            why["no row"] += 1
            continue
        if n > args.max_tokens:
            why["over max tokens"] += 1
            continue
        if r["rung"] in _GRASP_RUNGS and checks_before_close(r) >= args.max_checks:
            why[f"{kind}: {args.max_checks}+ checks before closing"] += 1
            continue
        if kind == "success":
            good.setdefault((r["rung"], r["family"]), []).append(r)
        elif r["rung"] in _GRASP_RUNGS and any(
            w in (r.get("done_message") or "") for w in _REAL_ATTEMPT
        ):
            give_ups.setdefault((r["rung"], r["family"]), []).append(r)
        else:
            why["give-up without a real attempt"] += 1
    rng = random.Random(args.seed)
    chosen = [r for rows in good.values() for r in rows]
    for group, rows in sorted(give_ups.items()):
        rng.shuffle(rows)
        k = int(args.give_up_share * len(good.get(group, [])))
        chosen += rows[:k]
        why["give-ups over the share"] += max(0, len(rows) - k)
    Path(args.ids).parent.mkdir(parents=True, exist_ok=True)
    Path(args.ids).write_text(
        "".join(r["id"] + "\n" for r in sorted(chosen, key=lambda r: r["id"]))
    )
    kinds = Counter((r["rung"], outcome(r)) for r in chosen)
    report = {
        "stage": args.stage,
        "episodes": len(recs),
        "selected": len(chosen),
        "by_rung_and_kind": {f"{a}/{b}": n for (a, b), n in sorted(kinds.items())},
        "by_family": dict(Counter(r["family"] for r in chosen)),
        "tokens": sum(tokens[r["id"]] for r in chosen),
        "left_out": dict(why),
    }
    Path(args.ids + ".json").write_text(json.dumps(report, indent=1))
    print("select-rows " + json.dumps(report))


def _goal_one(job: tuple[str, int, str, str, int]) -> dict[str, Any]:
    from abc_rl.teacher.goal_starts import goal_start

    try:
        return goal_start(*job)
    except Exception as e:  # a scene the generator cannot handle: counted, not fatal
        return {"skipped": f"{type(e).__name__}: {e}"}


def goal_starts(args: argparse.Namespace) -> None:
    """teacher-v6 hold / near-miss starts on reach rungs (train seeds), written as starts.jsonl."""
    rng = random.Random(args.generator_seed)
    pool = [t for t in rung_tasks("core", rungs=("reach",))]
    families = sorted({t.family for t in pool})
    kinds = _parse_mix(args.kinds)
    presets = _parse_mix(args.perturbations)
    jobs, used = [], set()
    while len(jobs) < args.n:
        fam = families[len(jobs) % len(families)]
        task = rng.choice([t for t in pool if t.family == fam])
        seed = rng.randrange(*TRAIN_SEEDS)
        if seed in task.excluded_seeds or (task.name, seed) in used:
            continue
        used.add((task.name, seed))
        kind = rng.choices(list(kinds), weights=list(kinds.values()))[0]
        preset = rng.choices(list(presets), weights=list(presets.values()))[0]
        jobs.append((task.name, seed, preset, kind, len(jobs)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    skipped: Counter = Counter()
    kept: Counter = Counter()
    with mp.get_context("spawn").Pool(args.workers) as pool_, open(out, "w") as f:
        for rec in pool_.imap_unordered(_goal_one, jobs):
            if "skipped" in rec:
                skipped[rec["skipped"].split(":")[0].split(" state")[0]] += 1
                continue
            kept[rec["bin"]] += 1
            f.write(json.dumps(rec) + "\n")
    print(
        "goal-starts",
        json.dumps({"drawn": len(jobs), "kept": dict(kept), "skipped": dict(skipped)}),
    )


def contamination(args: argparse.Namespace) -> None:
    """(task, seed) pairs of every demonstration and student rollout against the eval and
    held-out suites ``make_dataset.py`` draws; exits non-zero on any overlap."""
    import subprocess  # noqa: PLC0415

    out = Path(args.out)
    pairs = {(r["task"], int(r["seed"])) for r in _records(out)}
    # The student's own rollouts and the train rows it was rolled out on (records of failed
    # rollouts carry no task).
    for path in (out / "student" / "episodes.jsonl", out / "rows.jsonl"):
        if path.exists():
            pairs |= {
                (r["task"], int(r["seed"])) for r in map(json.loads, path.open()) if r.get("task")
            }
    perts = {r.get("perturbation") for r in _records(out)}
    report: dict[str, Any] = {"pairs": len(pairs), "max_seed": max(s for _, s in pairs)}
    bad = 0
    for split in ("eval", "heldout"):
        d = out / "contamination" / split
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent / "make_dataset.py"),
                "--out",
                str(d),
                "--splits",
                split,
                f"--{split}-rows",
                str(args.rows),
                "--rung-mix",
                args.rung_mix,
            ],
            check=True,
            capture_output=True,
        )
        suite = {
            (r["task"], int(r["seed"])) for r in map(json.loads, (d / f"{split}.jsonl").open())
        }
        shared = sorted(pairs & suite)
        report[split] = {"suite_pairs": len(suite), "shared": len(shared), "examples": shared[:5]}
        bad += len(shared)
    report["heldout_tasks"] = sorted({t for t, _ in pairs if t.startswith(HELDOUT_TASK_PREFIXES)})
    report["heldout_band"] = HELDOUT_PERTURBATION in perts
    bad += len(report["heldout_tasks"]) + int(report["heldout_band"])
    # Eval and held-out rows draw seeds in [10,000, 30,000) (make_dataset.py); recording-derived
    # sources (traj-v2) use seeds above every band, which cannot meet them.
    report["seeds_in_eval_or_heldout_bands"] = sum(TRAIN_SEEDS[1] <= s < 30_000 for _, s in pairs)
    bad += report["seeds_in_eval_or_heldout_bands"]
    (out / "contamination.json").write_text(json.dumps(report, indent=1))
    print("contamination", json.dumps({k: v for k, v in report.items() if k != "examples"}))
    if bad:
        raise SystemExit(f"contamination: {bad} problems, see {out / 'contamination.json'}")


def perception(args: argparse.Namespace) -> None:
    """Perception rows from every valid episode's observations; adds them to the manifest and card."""
    from abc_rl.adapters.sft_perception import write_perception

    out = Path(args.out)
    recs = [
        r
        for r in _records(out)
        if not r.get("error")
        and not (r.get("summary") or {}).get("infrastructure_failure")
        and r.get("phases")
    ]
    rng = random.Random(args.seed)
    rng.shuffle(recs)
    recs = recs[: args.max_episodes] if args.max_episodes else recs
    state_dirs = []
    if (out / "states.jsonl").exists():
        state_dirs = [
            out / "states" / json.loads(line)["id"]
            for line in (out / "states.jsonl").open()
            if json.loads(line).get("ok")
        ]
    kwargs, max_turns = _env_settings(args)
    data = out / "sft"
    stats = write_perception(
        [out / "episodes" / r["id"] for r in recs] + state_dirs,
        data,
        environment_kwargs=kwargs,
        max_turns=max_turns,
        per_turn=args.per_turn,
        seed=args.seed,
        image_root=args.image_root,
        kinds=[k for k in args.kinds.split(",") if k] if args.kinds else None,
        workers=args.workers,
    )
    stats["pairs"] = sorted(
        [[r["task"], r["seed"]] for r in recs]
        + [
            [
                json.loads((d / "episode.json").read_text())["task"],
                json.loads((d / "episode.json").read_text())["seed"],
            ]
            for d in state_dirs
        ]
    )
    stats["reset_states"] = len(state_dirs)
    (data / "perception_manifest.json").write_text(json.dumps(stats, indent=1))
    manifest_path = data / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest["perception"] = {k: v for k, v in stats.items() if k != "pairs"}
        manifest_path.write_text(json.dumps(manifest, indent=1))
        (data / "README.md").write_text(_card(manifest))
    print(
        f"perception rows={stats['rows']} episodes={stats['episodes']} out={data / 'perception.jsonl'}"
    )


def _git_revision() -> str | None:
    import subprocess

    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
    except Exception:
        return None


def _card(m: dict[str, Any]) -> str:
    rung = ", ".join(f"{k} {v}" for k, v in m["by_rung"].items())
    fam = ", ".join(f"{k} {v}" for k, v in m["by_family"].items())
    pert = ", ".join(f"{k} {v}" for k, v in m["by_perturbation"].items())
    src = ", ".join(f"{k} {v}" for k, v in (m.get("by_reading_source") or {}).items())
    prof = ", ".join(f"{k} {v}" for k, v in (m.get("by_interface") or {}).items())
    checks = m.get("checks") or {}
    perc = m.get("perception")
    lines = [
        "---",
        "license: apache-2.0",
        "task_categories: [robotics, image-text-to-text]",
        "tags: [halo-competition, white-circle, code-as-policy, abc-sim, sft, warm-start, perception]",
        "---",
        "",
        "# ABC-Sim privileged-teacher demonstrations and perception rows (abc_code, image observations)",
        "",
        "Made for the White Circle Halo Competition: supervised warm-start data for multi-turn",
        "GRPO of Qwen/Qwen3.5-9B in the `abc_code` environment of `abc-halo`. Episode rows are",
        "one turn each: the exact request the environment sends at rollout time (system prompt,",
        "task, earlier turns, cell feedback, robot state, budgets, top-view images) and the",
        "teacher's reply (a short plan and one Python cell). Perception rows are single-turn:",
        "the same request up to one observation, a question about its images, and the true answer.",
        "",
        "## How it was generated",
        "",
        "Generator: `abc-halo/dataset/scripts/make_teacher_dataset.py` (code in `abc_rl/teacher/` and",
        "`abc_rl/adapters/sft_{abc_code,perception}.py`), no language model and no paid API. A",
        "scripted teacher reads simulator state to decide what to do and writes each turn as a",
        "student could: it states what it reads off the image (the target's and its gripper's",
        "image coordinates, the target's offset from the gripper, the object's height and",
        "long-axis angle), probes the image-to-workspace map by moving the gripper by known",
        "steps, fits a local 2x3 map (height included) from four sightings, moves, looks again",
        "and corrects, and on grasp rungs reads the finger gap to lift or re-grasp. Cells use",
        "only one-arm `move`, one-arm `gripper`, `look`/`show`, `state` and `done`.",
        "",
        "**Readings.** `reading_source: true` rows state the exact privileged value of every",
        "by-eye number (the projection through that episode's true camera, rounded to integer",
        "0-1000 image coordinates; heights on the 5 mm grid; angles in whole degrees), computed",
        "at data-generation time only. The remaining error then comes from the linear map over",
        "a perspective camera, crude probes (`probe_scale`), first moves that deliberately stop",
        "short (`first_gain`), the painted-finger marker's offset from the grasp point (aided",
        "profile) and unreachable poses; corrections are driven by a re-read that is correct.",
        "`reading_source: noised` rows (a tagged subset) add the v2 noise: the base model's",
        "measured pointing errors (Qwen3.5-9B, median 10.9 px objects, 19.7 px grippers at",
        "640x480), a persistent per-object bias, occasional misreads.",
        "",
        "Every episode ran through `AbcCodeEnv` (traces with rewards and replays exist); only",
        "episodes the rung evaluator scored as successes are kept, plus a capped share of",
        "honest failures. `checks.json` holds the leak scan (no simulator-only number in any",
        "cell) and the replay test that each turn's readings change the motion.",
        "",
        "## Contents",
        "",
        f"- {m['episodes']} episodes ({', '.join(f'{k} {v}' for k, v in m['kinds'].items())}), {m['rows']} episode rows, {m['images']} images",
        f"- reading source: {src}; profiles: {prof}",
        f"- rungs: {rung}",
        f"- families: {fam}",
        f"- perturbations: {pert}",
        f"- estimated tokens per episode row: mean {m['tokens_est']['mean_row']}, max {m['tokens_est']['max_row']}",
        f"- generated {m['generated_episodes']} episodes, {m['generated_successes']} successes",
        f"- checks: {json.dumps(checks)}",
    ]
    if m.get("by_state_bin"):
        lines += [
            f"- teacher-v4: episodes start at the student's own states (origin {m.get('origin')}, DAgger round {m.get('round')}, student {m.get('student_adapter')}); by gripper-to-target distance at the start: {json.dumps(m['by_state_bin'])}",
            "- every check turn re-reads the gripper's and the target's image positions, computes the offset by subtraction and refits the map by least squares over all logged (pose, reading) pairs (`offset_mode: subtract`)",
            f"- history redaction: in a share {m.get('history_redaction')} of rows the earlier turns' image coordinates read `(…)` (`redacted`); Halo's VLM SFT trains those history turns too",
        ]
    if perc:
        lines += [
            f"- perception rows (`perception.jsonl`): {perc['rows']} from {perc['episodes']} episodes; by question {json.dumps(perc['by_question'])}",
            f"- blind baseline (what a prior-only answer scores): {json.dumps(perc['blind_baseline'])}",
        ]
    lines += [
        "",
        "## Tags for mixing",
        "",
        "Every row carries `row_kind` (`episode` | `perception`), `reading_source` (`true` |",
        "`noised`), `noise_scale`, `sdk_profile` (`minimal_v2` aided | `minimal_v2_unaided`),",
        "`family`, `rung`, `perturbation`, `phase` (episode rows) or `question` and `label`",
        "(perception rows), and on teacher-v4 rows `origin` (`student-state`), `student_adapter`,",
        "`round`, `state_bin`, `state_flags`, `offset_mode`, `check_view`, `history_redaction`,",
        "`redacted`. Ablations: noised-only, true-only, mixed at a chosen ratio.",
        "",
        "## Splits and contamination",
        "",
        "Training split only: core families, seeds 0-9,999, perturbation presets none/mild/strong.",
        "Never used: the held-out families (lego sorting, dish rack), the held-out spell words",
        "(bair, xdof, agi), seeds >= 10,000 (eval and held-out splits) and the `heldout`",
        "perturbation band. `manifest.json` lists every (task, seed) pair.",
        "",
        "## Format",
        "",
        "`train.jsonl` and `perception.jsonl`: `messages` is a JSON string of OpenAI-style",
        'messages; image parts are `{"type": "image", "image": "<root>/images/<episode>/images/<file>.png"}`',
        "(`abc-halo/train/relocate_rows.py` moves the root). Halo's SFT-VLM path reads them",
        "with `conversation_field: messages`.",
        "",
        "## Limitations",
        "",
        "- The teacher knows which object the instruction names; a student must recognise it.",
        "- Keeping only successes selects the episodes whose remaining errors were small.",
        "- Occlusion of the target by the arm is not modelled in readings or questions.",
        "- Halo's VLM SFT trains every assistant turn of a row, so earlier turns repeat across",
        f"  rows (mean {m['assistant_turn_repetition']} assistant turns per row).",
        "",
        "Licence: scenes and assets from ABC (amazon-far/abc, ABC-Sim at the pinned fork commit),",
        "Apache-2.0, with attribution to ABC; this derived dataset and its code are Apache-2.0.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", required=True)
    g.add_argument("--episodes", type=int, default=400)
    g.add_argument("--workers", type=int, default=1)
    g.add_argument("--generator-seed", type=int, default=0)
    g.add_argument(
        "--seed-range", type=lambda s: tuple(int(v) for v in s.split("-")), default=TRAIN_SEEDS
    )
    g.add_argument("--rungs", default="reach_above=0.35,reach=0.35,touch=0.15,grasp_lift=0.15")
    g.add_argument("--perturbations", default="none=0.2,mild=0.4,strong=0.4")
    g.add_argument(
        "--interface", default="minimal", help="the aided interface (or one without aids)"
    )
    g.add_argument(
        "--starts", default=None, help="select's starts.jsonl: teach from student states"
    )
    g.add_argument(
        "--respec",
        default=None,
        help="episodes.jsonl record file(s), comma-separated: rerun their specs under --interface",
    )
    g.add_argument("--respec-ids", default=None, help="the record ids to rerun, one per line")
    g.add_argument(
        "--keep-occluded-target",
        action="store_true",
        help="checks within 5 cm of the target keep its earlier, separated reading (teacher-v5)",
    )
    g.add_argument("--dataset", default=None, help="dataset name recorded in every row's tags")
    g.add_argument(
        "--verify-stop",
        action="store_true",
        help="teacher-v6: stops from evidence (verify turns), no success detector",
    )
    g.add_argument(
        "--offset-mix",
        default="",
        help="teacher-v6 training aid: execution-offset sigma (m) mix per episode, e.g. 0=0.25,0.01=0.75",
    )
    g.add_argument(
        "--verify-reread-target",
        action="store_true",
        help="teacher-v6b: the verify turn reads the target afresh in the current image",
    )
    g.add_argument("--first-read-error-share", type=float, default=0.0)
    g.add_argument(
        "--first-read-error-units",
        default="40-90",
        help="lo-hi image units of a misjudged first look",
    )
    g.add_argument(
        "--hidden-turns",
        action="store_true",
        help="contract v3: the teacher never stops because the turns run out (the model cannot see them)",
    )
    g.add_argument(
        "--carried-share",
        type=float,
        default=0.0,
        help="share of episodes whose checks carry a static target's reading forward (teacher-v5)",
    )
    g.add_argument(
        "--big-miss-share",
        type=float,
        default=0.0,
        help="share of from-scratch episodes whose first move stops at 30-50 %% of the way",
    )
    g.add_argument("--round", type=int, default=1, help="DAgger round recorded in the rows")
    g.add_argument("--check-view", default="top", choices=["top", "wrist", "crop"])
    g.add_argument("--wrist-correction", default="probe", choices=["probe", "top"])
    g.add_argument(
        "--wrist-moments",
        action="store_true",
        help="teacher-v7: the acting arm's wrist view before/after closing and releasing",
    )
    g.add_argument(
        "--unaided-share",
        type=float,
        default=0.5,
        help="share of episodes in the interface's unaided twin (minimal is unaided already)",
    )
    g.add_argument(
        "--noised-share",
        type=float,
        default=0.25,
        help="share of episodes with noised readings (v2 style, tagged reading_source=noised); "
        "the rest state the true values",
    )
    g.add_argument(
        "--no-offset-readings",
        action="store_true",
        help="unaided checks read the gripper absolutely, never the target's offset from it",
    )
    g.add_argument(
        "--explicit-check-readings",
        action="store_true",
        help="unaided check turns re-read gripper and target and subtract in code (teacher-v4's format)",
    )
    g.add_argument("--noise-scale", type=float, default=1.0)
    g.add_argument("--max-turns", type=int, default=8, help="the GRPO run's max_turns")
    g.add_argument("--episode-timeout-s", type=float, default=900.0)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--out", required=True)
    c.add_argument("--causal-sample", type=int, default=20)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--failure-share", type=float, default=0.1)
    w = sub.add_parser("rows")
    w.add_argument("--out", required=True)
    w.add_argument("--workers", type=int, default=1, help="replay processes")
    w.add_argument(
        "--full-episode-rows",
        action="store_true",
        help="one row per episode (contracts whose history keeps every image)",
    )
    w.add_argument(
        "--require-seen-images",
        action="store_true",
        help="refuse rows whose trained turns state a reading of an image the row lacks",
    )
    w.add_argument(
        "--grpo-config", default=None, help="take environment_kwargs and max_turns from it"
    )
    w.add_argument("--max-turns", type=int, default=8)
    w.add_argument(
        "--history-redaction",
        type=float,
        default=0.0,
        help="share of rows whose earlier turns' image coordinates read (…)",
    )
    w.add_argument(
        "--image-root",
        default=None,
        help="prefix of image paths in rows (default: absolute sft dir)",
    )
    w.add_argument("--failure-share", type=float, default=0.1)
    su = sub.add_parser("student")
    su.add_argument("--out", required=True)
    su.add_argument("--rows", required=True, help="make_dataset.py train rows (rung tasks)")
    su.add_argument(
        "--grpo-config", required=True, help="the rollout contract (environment, turns, sampling)"
    )
    su.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    su.add_argument("--model", required=True, help="served model name (the LoRA name)")
    su.add_argument("--samples", type=int, default=1)
    su.add_argument(
        "--student-id", default=None, help="adapter id recorded in the rows (default: --model)"
    )
    su.add_argument("--workers", type=int, default=8)
    su.add_argument("--temperature", type=float, default=None)
    su.add_argument("--sdk-profile", default="minimal_v2_unaided")
    se = sub.add_parser("select")
    se.add_argument("--out", required=True)
    se.add_argument("--per-bin", type=int, default=800)
    se.add_argument(
        "--bin-weight", default="", help="quota multipliers per bin, e.g. 0.5-2cm=2,2-5cm=1.5"
    )
    se.add_argument("--flagged-share", type=float, default=0.5, help="flagged states per quota")
    se.add_argument("--nudged-first", action="store_true", help="nudged states lead the flagged")
    se.add_argument("--seed", type=int, default=0)
    st = sub.add_parser("states")
    st.add_argument("--out", required=True)
    st.add_argument(
        "--rows", nargs="+", required=True, help="make_reset_states.py rows.jsonl files"
    )
    st.add_argument("--interface", default="minimal_v2")
    st.add_argument("--unaided-share", type=float, default=0.5)
    st.add_argument("--max-states", type=int, default=0)
    st.add_argument("--workers", type=int, default=1)
    st.add_argument("--seed", type=int, default=0)
    rc = sub.add_parser("recontract")
    rc.add_argument("--rows", required=True, help="per-turn rows (train.jsonl)")
    rc.add_argument("--out", required=True)
    rc.add_argument("--grpo-config", required=True, help="the target contract")
    ms = sub.add_parser("midtask-starts")
    ms.add_argument("--out", required=True, help="starts.jsonl to write")
    ms.add_argument("--n", type=int, default=100)
    ms.add_argument("--perturbations", default="mild=0.5,strong=0.5")
    ms.add_argument("--generator-seed", type=int, default=0)
    ms.add_argument("--workers", type=int, default=1)
    rp = sub.add_parser("replay")
    rp.add_argument("--out", required=True)
    rp.add_argument("--src", required=True, help="directory the recorded episode dirs are under")
    rp.add_argument("--list", required=True, help="file of episode dirs (relative to --src)")
    rp.add_argument("--workers", type=int, default=1)
    sr = sub.add_parser("select-rows")
    sr.add_argument("--records", required=True, help="a stage's episodes.jsonl")
    sr.add_argument("--stage", required=True, help="the stage name in tokens.json's file paths")
    sr.add_argument("--tokens", required=True, help="count_tokens.py --per-row output")
    sr.add_argument("--ids", required=True, help="episode ids file to write")
    sr.add_argument("--give-up-share", type=float, default=0.10)
    sr.add_argument("--max-checks", type=int, default=6)
    sr.add_argument("--max-tokens", type=int, default=24576)
    sr.add_argument("--seed", type=int, default=0)
    sr.add_argument("--drop-rungs", default="", help="comma-separated rungs to leave out")
    sr.add_argument(
        "--drop-carried-rungs",
        default="",
        help="rungs whose target_mode=carried episodes are left out",
    )
    gs = sub.add_parser("goal-starts")
    gs.add_argument("--out", required=True, help="starts.jsonl to write")
    gs.add_argument("--n", type=int, default=100)
    gs.add_argument("--kinds", default="hold=0.5,near=0.5")
    gs.add_argument("--perturbations", default="mild=0.5,strong=0.5")
    gs.add_argument("--generator-seed", type=int, default=0)
    gs.add_argument("--workers", type=int, default=1)
    co = sub.add_parser("contamination")
    co.add_argument("--out", required=True)
    co.add_argument("--rows", type=int, default=2000, help="rows per suite")
    co.add_argument(
        "--rung-mix",
        default="reach_above=0.2,reach=0.2,touch=0.15,grasp_lift=0.15,carry_to=0.15,full=0.15",
    )
    q = sub.add_parser("perception")
    q.add_argument("--out", required=True)
    q.add_argument(
        "--grpo-config", default=None, help="take environment_kwargs and max_turns from it"
    )
    q.add_argument("--max-turns", type=int, default=8)
    q.add_argument("--image-root", default=None)
    q.add_argument("--per-turn", type=int, default=2, help="questions per observation")
    q.add_argument("--max-episodes", type=int, default=0, help="0 = every valid episode")
    q.add_argument("--workers", type=int, default=1, help="replay processes")
    q.add_argument(
        "--kinds",
        default="",
        help="comma-separated question kinds (default all); teacher-v5 leaves out offset",
    )
    q.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    {
        "generate": generate,
        "report": report,
        "check": check,
        "rows": rows,
        "states": states,
        "student": student,
        "select": select,
        "perception": perception,
        "contamination": contamination,
        "goal-starts": goal_starts,
        "select-rows": select_rows,
        "midtask-starts": midtask_starts,
        "replay": replay,
        "recontract": recontract,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    main()
