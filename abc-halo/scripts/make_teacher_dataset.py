#!/usr/bin/env python
"""Generate privileged-teacher demonstrations on training seeds and turn them into SFT rows.

Subcommands, run in order (``generate`` and ``check`` need the simulator; ``rows``
needs Halo importable, e.g. ``abc-halo/.venv-halo``):

    uv run python scripts/make_teacher_dataset.py generate --out data/teacher-v1 --episodes 400 --workers 4
    uv run python scripts/make_teacher_dataset.py check --out data/teacher-v1 --causal-sample 20
    .venv-halo/bin/python scripts/make_teacher_dataset.py rows --out data/teacher-v1 \
        --halo-config configs/sft-teacher-qwen3.5-9b.yaml
    uv run python scripts/make_teacher_dataset.py report --out data/teacher-v1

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

from abc_rl.tasks import rung_tasks

TRAIN_SEEDS = (0, 10_000)
#: Held-out material the teacher never touches (abc-halo/scripts/make_dataset.py).
HELDOUT_TASK_PREFIXES = ("sort_lego", "dish_rack", "spell_bair", "spell_xdof", "spell_agi")
HELDOUT_PERTURBATION = "heldout"
_GOAL_PHASES = ("go", "check", "low", "grasp", "lifted")


def _parse_mix(text: str) -> dict[str, float]:
    out = {}
    for item in text.split(","):
        name, _, weight = item.partition("=")
        out[name.strip()] = float(weight)
    return out


def _draw(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Episode specs: family-balanced rung tasks, weighted rungs, weighted presets, train seeds."""
    rng = random.Random(args.generator_seed)
    rungs = _parse_mix(args.rungs)
    presets = _parse_mix(args.perturbations)
    pool = [t for t in rung_tasks("core", rungs=tuple(rungs))]
    if any(t.name.startswith(HELDOUT_TASK_PREFIXES) for t in pool):
        raise RuntimeError("held-out task in the teacher pool")
    families = sorted({t.family for t in pool})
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
        choices = [t for t in pool if t.family == family and t.rung == rung]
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
                "aided": iface != unaided,
                "task": task.name,
                "family": task.family,
                "rung": task.rung,
                "seed": seed,
                "perturbation": preset,
            }
        )
    return specs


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
    teacher = TeacherConfig(interface=interface, noise=noise, offset_readings=offset_readings)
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
        )
    )
    limits = EpisodeLimits(
        max_turns=max_turns,
        max_physics_steps=task.default_limits.max_physics_steps,
        session=task.default_limits.session,
    )
    policy = TeacherPolicy(env, seed=spec["seed"], config=teacher)
    run_dir = Path(out) / "episodes" / spec["id"]
    summary = run_episode(env, policy, spec["task"], spec["seed"], limits, run_dir)
    record = {**spec, "summary": summary.to_dict(), "wall_s": round(time.time() - t0, 1)}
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
            }
        )
    return record


def generate(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = _draw(args)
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
        if s.get("success") and phases[-1] in _GOAL_PHASES:
            good.append({**r, "kind": "success"})
        elif not s.get("success") and "honest_stop" in (r.get("events") or []):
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
            cell[0] += bool(s.get("success"))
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
        "rows": stats["rows"],
        "images": stats["images"],
        "tokens_est": stats["tokens_est"],
        "assistant_turn_repetition": stats["assistant_turn_repetition"],
        "generated_episodes": len(recs),
        "generated_successes": sum(bool((r.get("summary") or {}).get("success")) for r in recs),
        "split": {
            "source_split": "train (abc-halo/scripts/make_dataset.py)",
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
    print(f"rows episodes={len(kept)} rows={stats['rows']} images={stats['images']} out={data}")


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
        "Generator: `abc-halo/scripts/make_teacher_dataset.py` (code in `abc_rl/teacher/` and",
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
        "(perception rows). Ablations: noised-only, true-only, mixed at a chosen ratio.",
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
        "(`abc-halo/infra/sft/relocate_rows.py` moves the root). Halo's SFT-VLM path reads them",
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
    w.add_argument(
        "--grpo-config", default=None, help="take environment_kwargs and max_turns from it"
    )
    w.add_argument("--max-turns", type=int, default=8)
    w.add_argument(
        "--image-root",
        default=None,
        help="prefix of image paths in rows (default: absolute sft dir)",
    )
    w.add_argument("--failure-share", type=float, default=0.1)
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
    q = sub.add_parser("perception")
    q.add_argument("--out", required=True)
    q.add_argument(
        "--grpo-config", default=None, help="take environment_kwargs and max_turns from it"
    )
    q.add_argument("--max-turns", type=int, default=8)
    q.add_argument("--image-root", default=None)
    q.add_argument("--per-turn", type=int, default=2, help="questions per observation")
    q.add_argument("--max-episodes", type=int, default=0, help="0 = every valid episode")
    q.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    {
        "generate": generate,
        "report": report,
        "check": check,
        "rows": rows,
        "states": states,
        "perception": perception,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    main()
