#!/usr/bin/env python
"""Code-as-policy demonstrations from ABC expert trajectories: fetch, chunk, verify, perturb, check, rows.

Each stage reads the previous stages' outputs under ``--out``, writes its own
directory there and appends one line per invocation to ``<stage>/stage.jsonl``
(arguments, seeds, repository and ABC commits, host, wall time, summary).
Simulator stages resume: a finished item is skipped on a rerun.

    python abc-halo/scripts/make_traj_dataset.py fetch   --out <out> [--tasks handover,bottles_place,...]
    python abc-halo/scripts/make_traj_dataset.py chunk   --out <out> --workers 40
    python abc-halo/scripts/make_traj_dataset.py verify  --out <out> --workers 40
    python abc-halo/scripts/make_traj_dataset.py perturb --out <out> --workers 40
    python abc-halo/scripts/make_traj_dataset.py check   --out <out>
    python abc-halo/scripts/make_traj_dataset.py rows    --out <out> --grpo-config <config.yaml>   # needs Halo

``fetch`` downloads the ABC sim_224 release tasks (SHA-256 checked) into
``<out>/abc_sim224``; ``chunk`` rebuilds every recording's scene, checks it at
the source, cuts it into segments and per-object scripts and builds start
states; ``verify`` replays the exact expert segments (stage A, the
abstraction's yield) and runs student-plausible demonstrations through
``AbcCodeEnv`` (stage B, the filter); ``perturb`` adds verified recovery
demonstrations from off-path starts; ``check`` selects episodes (successes and
a capped share of honest failures), runs the leak scan and a causal-replay
sample and assigns the validation split by source recording; ``rows`` builds
SFT rows through the environment's own message builder, the manifest and the
dataset card.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

#: Short names for the training families' dataset tasks.
TASKS = {
    "handover": "sim_inhand_transfer_the_item_to_other_side",
    "bottles_place": "sim_put_the_plastic_bottles_in_the_bin",
    "bottles_throw": "sim_throw_plastic_bottles_in_bin",
    "clutter": "grab_clutter",
    "relative": "put_relative",
}


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, cwd=Path(__file__).parent
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _record(out: Path, stage: str, args: argparse.Namespace, t0: float, **extra: Any) -> None:
    from abc_rl.upstream import abc_revision

    try:
        abc = {k: abc_revision().get(k) for k in ("short", "pinned", "matches_pin", "dirty")}
    except Exception as e:  # the record must not fail the stage
        abc = {"error": repr(e)}
    rec = {
        "stage": stage,
        "argv": sys.argv,
        "args": {k: v for k, v in vars(args).items() if k != "func"},
        "repo_commit": _git("rev-parse", "HEAD"),
        "repo_dirty": bool(_git("status", "--porcelain", "--", ".")),
        "abc": abc,
        "python": platform.python_version(),
        "host": {"cpus": os.cpu_count(), "machine": platform.machine()},
        "wall_s": round(time.time() - t0, 1),
        **extra,
    }
    (out / stage).mkdir(parents=True, exist_ok=True)
    # One line per invocation: a stage may run per task with different limits.
    with (out / stage / "stage.jsonl").open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def _merge_summary(path: Path, new: dict) -> dict:
    """Merge per-task summaries into ``path`` (a later run of a task replaces its entry)."""
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(new)
    path.write_text(json.dumps(old, indent=1))
    return old


def _limits(text: str) -> dict[str, int]:
    """``N`` for every task, or ``handover=N,bottles_place=M`` (tasks not named: 0)."""
    if "=" not in text:
        return {name: int(text) for name in TASKS}
    out = {}
    for item in text.split(","):
        name, _, n = item.partition("=")
        if name.strip() not in TASKS:
            raise argparse.ArgumentTypeError(f"unknown task {name!r}")
        out[name.strip()] = int(n)
    return out


def _cap(recs: list, args: argparse.Namespace, name: str) -> list:
    n = args.limit.get(name, 0)
    return recs[:n] if n else recs


def _task_names(text: str) -> list[str]:
    names = [t.strip() for t in text.split(",") if t.strip()]
    bad = [t for t in names if t not in TASKS]
    if bad:
        raise SystemExit(f"unknown task(s) {bad}; expected names from {sorted(TASKS)}")
    return names


def fetch(args: argparse.Namespace) -> None:
    from abc_rl.traj2code.source import fetch_task

    out = Path(args.out)
    t0 = time.time()
    records = {}
    for name in _task_names(args.tasks):
        rec = fetch_task(TASKS[name], out / "abc_sim224", max_episodes=args.max_episodes)
        records[name] = rec
        print(
            f"fetch task={name} episodes={rec['episodes']} verified={rec['verified']} s={rec['seconds']}",
            flush=True,
        )
    _record(out, "fetch", args, t0, tasks=records)


# --------------------------------------------------------------------------- pools
def _available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    return float("inf")


def _workers(task: str, requested: int) -> int:
    """At most ``requested`` simulators, and no more than 80 % of free memory holds."""
    from abc_rl.tasks import get_task

    peak = max(1.0, float(get_task(task).peak_memory_gb))
    return max(1, min(requested, int(_available_gb() * 0.8 // peak)))


def _run_pool(
    jobs: list[tuple[str, tuple, dict]], workers: int, index: Path, timeout_s: float
) -> list[dict]:
    """Run ``(key, args, kwargs)`` jobs of ``_dispatch`` in spawned processes; append each
    result (with its key) to ``index`` as it arrives. Jobs whose key is in ``index`` are skipped."""
    import multiprocessing as mp

    done = {}
    if index.exists():
        for line in index.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a line cut short by an interrupted run: redo it
                continue
            done[r["key"]] = r
    todo = [j for j in jobs if j[0] not in done]
    print(f"pool jobs={len(jobs)} todo={len(todo)} workers={workers}", flush=True)
    out = list(done.values())
    if not todo:
        return out
    index.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, maxtasksperchild=8) as pool, index.open("a") as f:
        handles = [
            (key, pool.apply_async(_dispatch, (args, kwargs, timeout_s)))
            for key, args, kwargs in todo
        ]
        for i, (key, h) in enumerate(handles):
            try:
                # The worker's own alarm fires first; this only covers a hang inside C code.
                r = h.get(timeout=timeout_s + 60)
            except Exception as e:  # one lost job, not the stage
                r = {"status": "error", "error": f"{type(e).__name__}: {e}"[:400]}
            r = {"key": key, **r}
            f.write(json.dumps(r, default=str) + "\n")
            f.flush()
            out.append(r)
            if (i + 1) % 25 == 0 or i + 1 == len(handles):
                print(
                    f"  {i + 1}/{len(handles)} last={key} status={r.get('status')} success={r.get('success')}",
                    flush=True,
                )
    return out


def _dispatch(args: tuple, kwargs: dict, timeout_s: float) -> dict:
    """Run one job in a pool worker; a job past ``timeout_s`` raises in the worker, which then
    takes the next job."""
    import signal

    from abc_rl.traj2code import stages

    def expire(signum: int, frame: Any) -> None:
        raise TimeoutError(f"job exceeded {timeout_s:.0f} s")

    fn, *rest = args
    signal.signal(signal.SIGALRM, expire)
    signal.alarm(max(1, int(timeout_s)))
    try:
        return getattr(stages, fn)(*rest, **kwargs)
    except TimeoutError as e:
        return {"status": "timeout", "error": str(e)}
    finally:
        signal.alarm(0)


# --------------------------------------------------------------------------- chunk
def chunk(args: argparse.Namespace) -> None:
    from abc_rl.traj2code.source import episode_dirs, get_source

    out = Path(args.out)
    t0 = time.time()
    (out / "chunk").mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in _task_names(args.tasks):
        ds = TASKS[name]
        paths = episode_dirs(out / "abc_sim224", ds, splits=tuple(args.splits.split(",")))
        paths = _cap(paths, args, name)
        task = get_source(ds).task
        jobs = [
            (
                Path(p).name,
                ("chunk_episode", str(p), str(out)),
                {"tol_m": args.tol, "script_tol_m": args.script_tol},
            )
            for p in paths
        ]
        res = _run_pool(
            jobs, _workers(task, args.workers), out / "chunk" / f"{task}.jsonl", args.timeout
        )
        summary[task] = _chunk_summary(res)
        print(f"chunk task={task} {json.dumps(summary[task])}", flush=True)
    _merge_summary(out / "chunk" / "summary.json", summary)
    _record(out, "chunk", args, t0, summary=summary)


def _chunk_summary(res: list[dict]) -> dict:
    from collections import Counter

    st = Counter(r.get("status") for r in res)
    ok = [r for r in res if r.get("status") == "ok"]
    verdicts = Counter((r.get("source") or {}).get("handover_verdict") for r in ok)
    return {
        "episodes": len(res),
        "status": dict(st),
        "source_success": sum(bool((r.get("source") or {}).get("success")) for r in ok),
        "source_verdicts": {str(k): v for k, v in verdicts.items()},
        "with_scripts": sum(r.get("scripts", 0) > 0 for r in ok),
        "scripts": sum(r.get("scripts", 0) for r in ok),
        "start_errors": sum(r.get("start_errors", 0) for r in ok),
    }


# --------------------------------------------------------------------------- verify
def _jsonl(path: Path) -> list[dict]:
    """Records of a pool index, without a line an interrupted run cut short."""
    out = []
    for line in path.open() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _chunk_records(out: Path, task: str) -> list[dict]:
    return _jsonl(out / "chunk" / f"{task}.jsonl")


def _keep_source(r: dict) -> bool:
    """A recording is used when it rebuilt exactly and succeeded at the source (and, for a
    handover, the contact diagnostics call it a completed transfer)."""
    src = r.get("source") or {}
    if r.get("status") != "ok" or not src.get("success"):
        return False
    return r["dataset_task"] != TASKS["handover"] or src.get("handover_verdict") == "completed"


def verify(args: argparse.Namespace) -> None:
    import random

    from abc_rl.traj2code.source import get_source

    out = Path(args.out)
    t0 = time.time()
    rng = random.Random(args.seed)
    scales = [float(x) for x in args.noise_scales.split(",")]
    summary = {}
    for name in _task_names(args.tasks):
        task = get_source(TASKS[name]).task
        recs = [r for r in _chunk_records(out, task) if _keep_source(r)]
        recs = _cap(recs, args, name)
        cdir = out / "chunk" / task
        jobs_a, jobs_b = [], []
        for r in recs:
            f = str(cdir / f"{r['episode']}.json")
            if "a" in args.parts.split(","):
                jobs_a.append(
                    (
                        r["episode"],
                        (
                            "oracle_episode",
                            f,
                            task,
                            r["seed"],
                            str(out / "verify" / "oracle" / r["episode"]),
                        ),
                        {},
                    )
                )
            for i in range(r.get("scripts", 0) if "b" in args.parts.split(",") else 0):
                for a in range(args.attempts.get(name, 0)):
                    iface = (
                        "minimal_v2_unaided" if rng.random() < args.unaided_share else "minimal_v2"
                    )
                    key = f"{r['episode']}-o{i}-a{a}-{iface}"
                    jobs_b.append(
                        (
                            key,
                            (
                                "demo_episode",
                                f,
                                task,
                                r["seed"],
                                i,
                                str(out / "verify" / "episodes" / key),
                            ),
                            {
                                "interface": iface,
                                "demo_seed": rng.randrange(1 << 30),
                                "noise_scale": rng.choice(scales),
                            },
                        )
                    )
        n = _workers(task, args.workers)
        res_a = (
            _run_pool(jobs_a, n, out / "verify" / f"{task}.oracle.jsonl", args.timeout)
            if jobs_a
            else []
        )
        res_b = (
            _run_pool(jobs_b, n, out / "verify" / f"{task}.demo.jsonl", args.timeout)
            if jobs_b
            else []
        )
        summary[task] = {"stage_a": _yield(res_a), "stage_b": _yield(res_b)}
        print(f"verify task={task} {json.dumps(summary[task])}", flush=True)
    _merge_summary(out / "verify" / "summary.json", summary)
    _record(out, "verify", args, t0, summary=summary)


# --------------------------------------------------------------------------- perturb
def perturb(args: argparse.Namespace) -> None:
    import random

    from abc_rl.traj2code.offpath import KINDS
    from abc_rl.traj2code.source import get_source

    out = Path(args.out)
    t0 = time.time()
    rng = random.Random(args.seed)
    kinds = [k for k in args.kinds.split(",") if k]
    if bad := [k for k in kinds if k not in KINDS]:
        raise SystemExit(f"unknown kind(s) {bad}; expected {KINDS}")
    presets = _mix(args.presets)
    if "heldout" in presets:
        raise SystemExit("the heldout perturbation band is never used for training data")
    summary = {}
    for name in _task_names(args.tasks):
        task = get_source(TASKS[name]).task
        recs = [r for r in _chunk_records(out, task) if _keep_source(r)]
        recs = _cap(recs, args, name)
        jobs = []
        for r in recs:
            f = str(out / "chunk" / task / f"{r['episode']}.json")
            for i in range(r.get("scripts", 0)):
                for a in range(args.per_script.get(name, 0)):
                    kind = kinds[(i + a) % len(kinds)] if args.cycle else rng.choice(kinds)
                    preset = rng.choices(list(presets), weights=list(presets.values()))[0]
                    iface = (
                        "minimal_v2_unaided" if rng.random() < args.unaided_share else "minimal_v2"
                    )
                    key = f"{r['episode']}-o{i}-{kind}-{preset}-{iface}-p{a}"
                    jobs.append(
                        (
                            key,
                            (
                                "perturb_episode",
                                f,
                                task,
                                r["seed"],
                                i,
                                str(out / "perturb" / "episodes" / key),
                            ),
                            {
                                "kind": kind,
                                "interface": iface,
                                "perturbation": preset,
                                "demo_seed": rng.randrange(1 << 30),
                            },
                        )
                    )
        res = (
            _run_pool(
                jobs, _workers(task, args.workers), out / "perturb" / f"{task}.jsonl", args.timeout
            )
            if jobs
            else []
        )
        summary[task] = {
            "all": _yield(res),
            "by_kind": {k: _yield([x for x in res if x.get("kind") == k]) for k in kinds},
        }
        print(f"perturb task={task} {json.dumps(summary[task]['all'])}", flush=True)
    _merge_summary(out / "perturb" / "summary.json", summary)
    _record(out, "perturb", args, t0, summary=summary)


def _mix(text: str) -> dict[str, float]:
    out = {}
    for item in text.split(","):
        k, _, w = item.partition("=")
        out[k.strip()] = float(w or 1.0)
    return out


# --------------------------------------------------------------------------- check
def _results(out: Path, task: str) -> list[dict]:
    """Every demonstration run of a task (stage B and perturb) with its trace directory."""
    rows = []
    for stage, name in (("verify", f"{task}.demo.jsonl"), ("perturb", f"{task}.jsonl")):
        path = out / stage / name
        if not path.exists():
            continue
        sub = "episodes"
        for r in _jsonl(path):
            if r.get("status") != "ok":
                continue
            r["stage"] = stage
            r["run_dir"] = str(out / stage / sub / r["key"])
            r["source_episode"] = r["key"].split("-o")[0]
            rows.append(r)
    return rows


def _cap_per_script(rows: list[dict], cap: int, rng: Any) -> list[dict]:
    """At most ``cap`` successes per (recording, object), spread over profiles and kinds."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(
            r["key"].split("-a")[0].split("-nudge")[0].split("-displaced")[0].split("-misread")[0],
            [],
        ).append(r)
    out = []
    for group in by.values():
        rng.shuffle(group)
        group.sort(key=lambda r: (r.get("kind") is not None, r.get("interface") == "minimal_v2"))
        seen, picked = set(), []
        for r in group:  # first one of each (stage, kind, interface), then the rest
            tag = (r["stage"], r.get("kind"), r.get("interface"))
            if tag not in seen:
                seen.add(tag)
                picked.append(r)
        picked += [r for r in group if r not in picked]
        out += picked[:cap] if cap else picked
    return out


def _val(source_episode: str, pct: float) -> bool:
    import zlib

    return zlib.crc32(source_episode.encode()) % 1000 < pct * 10


def check(args: argparse.Namespace) -> None:
    import random

    from abc_rl.traj2code import checks as tchecks
    from abc_rl.traj2code.source import get_source

    out = Path(args.out)
    t0 = time.time()
    rng = random.Random(args.seed)
    (out / "check").mkdir(parents=True, exist_ok=True)
    kept_all, summary = [], {}
    for name in _task_names(args.tasks):
        task = get_source(TASKS[name]).task
        res = _results(out, task)
        good = _cap_per_script([r for r in res if r.get("success")], args.max_per_script, rng)
        honest = [
            r for r in res if not r.get("success") and "honest_stop" in (r.get("events") or [])
        ]
        rng.shuffle(honest)
        n_fail = int(round(args.failure_share * len(good) / max(1e-9, 1.0 - args.failure_share)))
        cand = [{**r, "kind_row": "success"} for r in good] + [
            {**r, "kind_row": "honest_failure"} for r in honest[:n_fail]
        ]
        leaks, kept = 0, []
        for r in cand:
            ep = json.loads((Path(r["run_dir"]) / "episode.json").read_text())
            problems = tchecks.leak_scan(ep)
            if problems:
                leaks += 1
                continue
            r["split"] = "val" if _val(r["source_episode"], args.val_percent) else "train"
            kept.append(r)
        sample = rng.sample(kept, min(args.causal_sample, len(kept)))
        jobs = [
            (
                r["key"],
                (
                    "causal_episode",
                    r["run_dir"],
                    r["interface"],
                    r.get("perturbation") or "none",
                    args.seed,
                ),
                {},
            )
            for r in sample
        ]
        causal = _run_pool(
            jobs,
            _workers(task, args.workers),
            out / "check" / f"{task}.causal.jsonl",
            args.timeout * 4,
        )
        summary[task] = {
            "runs": len(res),
            "successes": len(good),
            "honest_failures_available": len(honest),
            "candidates": len(cand),
            "leak_flagged": leaks,
            "kept": len(kept),
            "causal_sample": len(causal),
            "causal_ok": sum(bool(c.get("causal")) for c in causal),
            "causal_turns": [
                sum(len(c.get("max_change_m_by_turn") or {}) for c in causal),
                sum(
                    sum(v > 0.005 for v in (c.get("max_change_m_by_turn") or {}).values())
                    for c in causal
                ),
            ],
        }
        kept_all += [{**r, "task": task} for r in kept]
        print(f"check task={task} {json.dumps(summary[task])}", flush=True)
    with (out / "check" / "kept.jsonl").open("w") as f:
        for r in kept_all:
            f.write(json.dumps(r) + "\n")
    _merge_summary(out / "check" / "summary.json", summary)
    _record(out, "check", args, t0, summary=summary)


# --------------------------------------------------------------------------- rows
def rows(args: argparse.Namespace) -> None:
    import shutil
    from collections import Counter

    import yaml
    from abc_rl.adapters.sft_abc_code import episode_rows
    from abc_rl.teacher.checks import diversity, load_episode
    from abc_rl.traj2code.checks import overlap_by_source

    out = Path(args.out)
    t0 = time.time()
    cfg = yaml.safe_load(Path(args.grpo_config).read_text())
    kwargs = dict(cfg["environment_kwargs"])
    kwargs.pop("max_length_cutoff_recoveries", None)
    max_turns = int(cfg["max_turns"])
    kept = [json.loads(line) for line in (out / "check" / "kept.jsonl").open()]
    data = out / "rows"
    (data / "images").mkdir(parents=True, exist_ok=True)
    # Absolute image paths like the teacher's rows; infra/sft/relocate_rows.py moves them.
    image_root = (args.image_root or str(data.resolve())).rstrip("/")
    stats: dict[str, Any] = {
        s: {"episodes": 0, "rows": 0, "images": 0, "tokens": []} for s in ("train", "val")
    }
    files = {s: (data / f"{s}.jsonl").open("w") for s in ("train", "val")}
    try:
        for r in kept:
            run = Path(r["run_dir"])
            name = run.name
            rws, used = episode_rows(
                run,
                environment_kwargs=kwargs,
                max_turns=max_turns,
                image_prefix=f"{image_root}/images/{name}",
            )
            ep = json.loads((run / "episode.json").read_text())
            meta = [((t.get("policy_output") or {}).get("teacher") or {}) for t in ep["turns"]]
            for rel in used:
                target = data / "images" / name / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(run / rel, target)
            for row in rws:
                row.update(
                    {
                        "sdk_profile": (ep.get("env_config") or {}).get("sdk_profile"),
                        "family": r.get("family"),
                        "phase": meta[row["turn"] - 1].get("phase"),
                        "phases": [m.get("phase") for m in meta[: row["turn"]]],
                        "source_episode": r["source_episode"],
                        "source_dataset": "ABC sim_224",
                        "stage": r["stage"],
                        "offpath": r.get("kind"),
                        "perturbation": r.get("perturbation"),
                        "row_kind": r["kind_row"],
                        "noise_scale": ((meta[0].get("episode") or {}).get("noise_scale")),
                    }
                )
                files[r["split"]].write(json.dumps(row) + "\n")
                stats[r["split"]]["tokens"].append(row["tokens_est"])
            stats[r["split"]]["episodes"] += 1
            stats[r["split"]]["rows"] += len(rws)
            stats[r["split"]]["images"] += len(used)
    finally:
        for f in files.values():
            f.close()
    for s in stats.values():
        t = s.pop("tokens")
        s["tokens_est"] = {
            "mean_row": int(sum(t) / len(t)) if t else 0,
            "max_row": max(t, default=0),
            "total": int(sum(t)),
        }
    episodes = [load_episode(Path(r["run_dir"])) for r in kept]
    div = diversity(episodes) if kept else None
    if kept:
        div["overlap"] = overlap_by_source(episodes, [r["source_episode"] for r in kept])
    count = lambda key: dict(sorted(Counter(str(r.get(key)) for r in kept).items()))  # noqa: E731
    checks = json.loads((out / "check" / "summary.json").read_text())
    stages = {
        s: json.loads((out / s / "summary.json").read_text())
        for s in ("chunk", "verify", "perturb")
        if (out / s / "summary.json").exists()
    }
    manifest = {
        "format": "abc-traj2code-sft/1",
        "purpose": "Supervised warm start for the abc_code environment (White Circle Halo Competition): "
        "code-as-policy demonstrations synthesised from ABC expert trajectories.",
        "files": {"train": "train.jsonl", "val": "val.jsonl", "images": "images/"},
        "conversation_field": "messages",
        "rows": stats,
        "episodes": len(kept),
        "by_task": count("task"),
        "by_family": count("family"),
        "by_interface": count("interface"),
        "by_stage": count("stage"),
        "by_offpath": count("kind"),
        "by_perturbation": count("perturbation"),
        "by_row_kind": count("kind_row"),
        "source_episodes": len({r["source_episode"] for r in kept}),
        "environment_kwargs": kwargs,
        "max_turns": max_turns,
        "grpo_config": args.grpo_config,
        "stages": stages,
        "checks": checks,
        "diversity": div,
        "source": _source_record(out),
        "revision": _git("rev-parse", "HEAD"),
    }
    (data / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    (data / "README.md").write_text(_card(manifest))
    _record(out, "rows", args, t0, rows=stats)
    print(f"rows {json.dumps(stats)}", flush=True)


def _source_record(out: Path) -> dict:
    path = out / "fetch" / "stage.jsonl"
    rec = {"tasks": {}}
    if path.exists():
        for line in path.open():
            rec["tasks"].update(json.loads(line).get("tasks") or {})
    return {
        "dataset": "ABC sim_224 release (https://abc-data.timehorizons.org/dataset/sim_224/manifest.json)",
        "project": "https://github.com/amazon-far/abc (code Apache-2.0)",
        "tasks": {
            k: {f: v.get(f) for f in ("dataset_task", "sha256", "episodes", "manifest_generated")}
            for k, v in (rec.get("tasks") or {}).items()
        },
    }


def _card(m: dict) -> str:
    tr, va = m["rows"]["train"], m["rows"]["val"]
    lines = [
        "# ABC trajectories as code-as-policy demonstrations (abc_code SFT rows)",
        "",
        "Made for the White Circle Halo Competition: a supervised warm start for a vision-language model that drives "
        "ABC-Sim's two YAM arms by writing one Python cell per turn (`abc_code` environment, `minimal_v2` aided and "
        "`minimal_v2_unaided` SDK profiles).",
        "",
        "## Source",
        "",
        f"- {m['source']['dataset']}; project {m['source']['project']}. The episode data's own licence is the "
        "publisher's; no separate data licence file is in the repository. Cite the ABC project when using this set.",
        "- Training families only: handover (`sim_inhand_transfer_the_item_to_other_side`), bottles "
        "(`sim_put_the_plastic_bottles_in_the_bin`, `sim_throw_plastic_bottles_in_bin`), clutter (`grab_clutter`), "
        "relative (`put_relative`). Never read: `lego_blocks_sorting`, `sim_load_the_plates_into_the_dish_rack`, "
        "`sim_spell_{agi,xdof}`, any `bair` word.",
        "",
        "## How it was made",
        "",
        "1. Each recording's scene is rebuilt in our backend from its randomizer seed (record compared field by field); "
        "the native evaluator on the posed last frame and contact diagnostics keep only successful recordings "
        "(handover: a completed transfer).",
        "2. The expert's joints become tool poses (our FK); gripper events cut the motion into named phases "
        "(approach, descend, close, lift, carry, exchange, release, retreat), RDP key poses per phase.",
        "3. A demonstrator writes the phases as turns a student could write: probe the uncalibrated camera with "
        "known gripper moves, read the grasp spot, the object's axis and heights by eye (true projection plus the "
        "teacher's measured Qwen3.5-9B reading noise, scaled 0.5-1.0x per episode), compute the targets in the cell, "
        "check and correct, then carry along the expert's displacements and release relative to the goal read off "
        "the image. Thrown bottles are dropped over the bin instead (the SDK's speed limit cannot throw).",
        "4. Off-path starts (after SimScale, arXiv 2511.23369): the object nudged with the script retargeted, the "
        "arm displaced, a gross first misread, and the `mild`/`strong` camera/physics presets.",
        "5. Every episode was executed in the simulator through `AbcCodeEnv`; only native successes (bottles: the "
        "episode's own bottle in the bin) are kept, plus a capped share of honest failures (`done('Not completed: ...')`).",
        "6. Checks: the teacher's leak scan (no cell constant within 1 mm of a privileged value) and causal replay "
        "(swapping a turn's readings changes the motion) on a sample.",
        "",
        "## Rows",
        "",
        f"- train: {tr['episodes']} episodes, {tr['rows']} rows, {tr['images']} images, mean ~{tr['tokens_est']['mean_row']} "
        f"tokens per row (max {tr['tokens_est']['max_row']}); val: {va['episodes']} episodes, {va['rows']} rows "
        "(held out by source recording).",
        "- One row per assistant turn, built by replaying each episode through `AbcCodeEnvironment` with the GRPO "
        f"config's environment settings (`{m['grpo_config']}`), so training and rollout prompts are identical; "
        "image parts are absolute paths ending in `images/<episode>/...`; "
        "`abc-halo/infra/sft/relocate_rows.py <rows> <new root>` moves them.",
        "- Fields: `messages`, `task`, `seed`, `turn`, `sdk_profile`, `family`, `phase`, `phases`, `source_episode`, "
        "`stage` (verify | perturb), `offpath`, `perturbation`, `row_kind` (success | honest_failure), `noise_scale`.",
        "",
        "## Intended use",
        "",
        "Supervised warm start (SFT) before GRPO in the `abc_code` environment, mixed with the privileged "
        "teacher's rows (same row format). Not an evaluation set: the eval and held-out suites use other seeds "
        "(catalogue seeds 10,000-29,999; these recordings' seeds lie above 30,000) and other families. `stage` "
        "separates demonstrations from recorded starts and off-path ones, so the mix can be set at training time "
        "(SimScale reports gains up to about 1:1 real to synthetic for one planner).",
        "",
        "## Noise model",
        "",
        "Readings are true projections plus `abc_rl.teacher.noise.ReadingNoise`: per-object and per-gripper "
        "errors drawn from Qwen3.5-9B's pointing probe (median 10.9 px objects, 19.7 px grippers at 640x480); "
        "persistence, misreads, offset readings (2 px + 12 %) and height judgements (20 % log-normal) are "
        "assumed, not measured; the object's axis angle is read with 8 degrees of assumed error. Each episode "
        "scales the model by 0.5, 0.75 or 1.0 (off-path episodes: 1.0), recorded as `noise_scale`.",
        "",
        "## Limits",
        "",
        "- Grasp heights come from a by-eye height judgement (assumed 20 % log-normal error) and are confirmed only "
        "by the finger gap; grasp directions are the expert's, expressed relative to the object's long axis read off "
        "the image; carry and hand-over poses are the expert's (chosen constants a student could not derive).",
        "- Keeping successes selects episodes whose reading errors were small.",
        "",
        "Generated by `abc-halo/scripts/make_traj_dataset.py` (fetch, chunk, verify, perturb, check, rows); counts, "
        "yields and checks are in `manifest.json`.",
        "",
    ]
    return "\n".join(lines)


def _yield(res: list[dict]) -> dict:
    from collections import Counter

    ok = [r for r in res if r.get("status") == "ok"]
    return {
        "runs": len(res),
        "status": dict(Counter(r.get("status") for r in res)),
        "success": sum(bool(r.get("success")) for r in ok),
        "verdicts": dict(Counter(str(r.get("handover_verdict")) for r in ok)),
        "by_interface": {
            i: [
                sum(bool(r.get("success")) for r in ok if r.get("interface") == i),
                sum(r.get("interface") == i for r in ok),
            ]
            for i in sorted({r.get("interface") for r in ok if r.get("interface")})
        },
        "failures": dict(Counter(_failure(r) for r in ok if not r.get("success"))),
    }


def _failure(r: dict) -> str:
    phases = r.get("phases") or []
    if "honest_stop" in (r.get("events") or []):
        return f"honest_stop_after_{phases[-2] if len(phases) > 1 else '?'}"
    return str(r.get("handover_verdict") or r.get("terminal_reason"))


# --------------------------------------------------------------------------- report
def report(args: argparse.Namespace) -> None:
    """Per-task yields of every stage as ``report.md`` and ``report.json`` under ``--out``."""
    out = Path(args.out)

    def read(stage: str) -> dict:
        path = out / stage / "summary.json"
        return json.loads(path.read_text()) if path.exists() else {}

    chunk_s, verify_s, perturb_s, check_s = (
        read("chunk"),
        read("verify"),
        read("perturb"),
        read("check"),
    )
    manifest = (
        json.loads((out / "rows" / "manifest.json").read_text())
        if (out / "rows" / "manifest.json").exists()
        else {}
    )
    rows_by_task: dict[str, int] = {}
    for split in ("train", "val"):
        path = out / "rows" / f"{split}.jsonl"
        for row in _jsonl(path):
            rows_by_task[row["task"]] = rows_by_task.get(row["task"], 0) + 1
    tasks = sorted(set(chunk_s) | set(verify_s))
    table = {}
    for t in tasks:
        c, v, p, k = (
            chunk_s.get(t, {}),
            verify_s.get(t, {}),
            perturb_s.get(t, {}),
            check_s.get(t, {}),
        )
        a, b = v.get("stage_a") or {}, v.get("stage_b") or {}
        pa = p.get("all") or {}
        table[t] = {
            "recordings": c.get("episodes"),
            "rebuilt": (c.get("status") or {}).get("ok"),
            "source_success": c.get("source_success"),
            "scripts": c.get("scripts"),
            "stage_a": [a.get("success"), (a.get("status") or {}).get("ok")],
            "stage_b": [b.get("success"), (b.get("status") or {}).get("ok")],
            "stage_b_by_interface": b.get("by_interface"),
            "stage_b_failures": b.get("failures"),
            "perturb": [pa.get("success"), (pa.get("status") or {}).get("ok")],
            "perturb_by_kind": {
                kk: [vv.get("success"), (vv.get("status") or {}).get("ok")]
                for kk, vv in (p.get("by_kind") or {}).items()
            },
            "kept": k.get("kept"),
            "leak_flagged": k.get("leak_flagged"),
            "causal": [k.get("causal_ok"), k.get("causal_sample")],
            "rows": rows_by_task.get(t),
        }
    lines = [
        "| task | recordings | rebuilt | source ok | scripts | stage A | stage B | perturb | kept | rows |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    frac = lambda x: f"{x[0]}/{x[1]}" if x and x[1] else "-"  # noqa: E731
    for t, r in table.items():
        lines.append(
            f"| {t} | {r['recordings']} | {r['rebuilt']} | {r['source_success']} | {r['scripts']} | "
            f"{frac(r['stage_a'])} | {frac(r['stage_b'])} | {frac(r['perturb'])} | {r['kept']} | {r['rows']} |"
        )
    rep = {
        "tasks": table,
        "rows": manifest.get("rows"),
        "diversity": manifest.get("diversity"),
        "by_row_kind": manifest.get("by_row_kind"),
    }
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download and verify ABC sim_224 tasks")
    f.add_argument("--out", required=True)
    f.add_argument("--tasks", default=",".join(TASKS))
    f.add_argument(
        "--max-episodes", type=int, default=None, help="stream only the first N episodes (dev)"
    )
    f.set_defaults(func=fetch)

    def common(q: argparse.ArgumentParser) -> None:
        q.add_argument("--out", required=True)
        q.add_argument("--tasks", default=",".join(TASKS))
        q.add_argument("--workers", type=int, default=8)
        q.add_argument(
            "--limit",
            type=_limits,
            default={},
            help="first N recordings per task: N for every task, or name=N,... (default: all)",
        )
        q.add_argument("--timeout", type=float, default=300.0, help="seconds per episode job")

    c = sub.add_parser("chunk", help="source checks, phases, scripts and start states")
    common(c)
    c.add_argument("--splits", default="train,val")
    c.add_argument(
        "--tol", type=float, default=0.015, help="RDP tolerance of the expert segments (m)"
    )
    c.add_argument(
        "--script-tol", type=float, default=0.015, help="RDP tolerance of the demonstrations (m)"
    )
    c.set_defaults(func=chunk)
    v = sub.add_parser(
        "verify", help="stage A (exact expert segments) and stage B (demonstrations)"
    )
    common(v)
    v.add_argument(
        "--seed", type=int, default=0, help="draws the interface and the noise seed per demo"
    )
    v.add_argument("--unaided-share", type=float, default=0.6)
    v.add_argument(
        "--noise-scales", default="0.5,0.75,1.0", help="reading-noise scale drawn per demonstration"
    )
    v.add_argument("--parts", default="a,b", help="a: exact expert segments, b: demonstrations")
    v.add_argument(
        "--attempts",
        type=_limits,
        default="4",
        help="demonstrations per script (fresh noise and style): N, or name=N,...",
    )
    v.set_defaults(func=verify)
    q = sub.add_parser(
        "perturb", help="off-path starts labelled by the pseudo-expert, verified by running"
    )
    common(q)
    q.add_argument("--seed", type=int, default=1)
    q.add_argument("--kinds", default="nudge,displaced,misread")
    q.add_argument("--presets", default="none=0.2,mild=0.4,strong=0.4")
    q.add_argument("--per-script", type=_limits, default="3", help="N, or name=N,...")
    q.add_argument("--cycle", action="store_true", help="cycle the kinds instead of drawing them")
    q.add_argument("--unaided-share", type=float, default=0.6)
    q.set_defaults(func=perturb)
    k = sub.add_parser("check", help="select episodes, leak scan, causal replay sample, val split")
    k.add_argument("--out", required=True)
    k.add_argument("--tasks", default=",".join(TASKS))
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--failure-share", type=float, default=0.1)
    k.add_argument(
        "--max-per-script",
        type=int,
        default=3,
        help="successes kept per (recording, object); 0: all",
    )
    k.add_argument(
        "--causal-sample",
        type=int,
        default=20,
        help="episodes per task replayed with swapped readings",
    )
    k.add_argument(
        "--val-percent", type=float, default=5.0, help="share of source recordings held out"
    )
    k.add_argument("--workers", type=int, default=20, help="parallel causal replays")
    k.add_argument("--timeout", type=float, default=300.0, help="seconds per episode")
    k.set_defaults(func=check)
    w = sub.add_parser(
        "rows", help="SFT rows through AbcCodeEnvironment (needs Halo), manifest, card"
    )
    w.add_argument("--out", required=True)
    w.add_argument("--grpo-config", required=True)
    w.add_argument(
        "--image-root", default=None, help="root written into image paths (default: <out>/rows)"
    )
    w.set_defaults(func=rows)
    o = sub.add_parser("report", help="per-task yields of every stage (report.md, report.json)")
    o.add_argument("--out", required=True)
    o.set_defaults(func=report)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
