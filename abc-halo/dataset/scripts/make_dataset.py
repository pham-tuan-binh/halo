#!/usr/bin/env python
"""Write the ABC-Sim GRPO dataset: train / eval / heldout JSONL rows plus a dataset card.

Rows are ``{"prompt", "task", "seed", "perturbation", "sdk_profile", "max_physics_steps",
"tier", "family", "split", "id"}``; the Halo environment reads ``task``, ``seed``,
``perturbation``, ``sdk_profile`` and ``max_physics_steps`` (``context_fields``).

Splits and seed ranges are disjoint by construction:

| Split | Tasks | Seeds | Perturbation |
| --- | --- | --- | --- |
| train | core (+ stretch with --stretch) | 0 .. 9,999 | mix of none/mild/strong (--train-mix) |
| eval | core | 10,000 .. 19,999 | --eval-perturbation (default mild) |
| heldout | heldout tier (lego sorting, dish rack, spell bair/xdof/agi) + core under the heldout band | 20,000 .. 29,999 | heldout |

Train rows use --sdk-profile; eval and held-out rows use --eval-sdk-profile (default
``minimal_v2_unaided``). The held-out split refuses a profile with a training-only aid
(finger markers, ``marker_position``): every reported result is unaided.

Rows are balanced per family (each family gets the same number of rows, split evenly
over its tasks) or per task (--balance task). Seeds a task lists in ``excluded_seeds``
are never drawn. With --screen every drawn seed is reset in the simulator (one process
per task, one at a time) and replaced when the scene loses an object at reset or
already succeeds; the row prompt then carries the episode's real instruction.

With --rung-mix (e.g. ``reach_above=0.3,reach=0.3,grasp_lift=0.2,full=0.2``) the rows are
rung tasks instead (``abc_rl.rungs``): each family's rows are split over the listed
rungs by weight, ``full`` meaning the family's catalogue tasks. train and eval use the
core families; heldout uses the held-out families' rungs and catalogue tasks plus the
core rungs under the heldout band. Rows carry ``rung`` (``full`` for catalogue tasks).
--screen also installs the rung and drops seeds without a valid target.

Everything is a function of --generator-seed, so the same command writes the same
files, and a new seed writes fresh items:

    uv run python dataset/scripts/make_dataset.py --out data/abc-v1 --generator-seed 0
    uv run python dataset/scripts/make_dataset.py --out /tmp/abc-fresh --generator-seed 7 --splits eval --screen
    uv run python dataset/scripts/make_dataset.py --out data/abc-rungs --rung-mix reach_above=0.4,reach=0.3,touch=0.3
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from abc_harness.profiles import PROFILES, UNAIDED_PROFILES
from abc_rl.tasks import RUNG_TASKS, TaskSpec, rung_tasks, tasks_in

_SEED_RANGES = {"train": (0, 10_000), "eval": (10_000, 20_000), "heldout": (20_000, 30_000)}
_GENERIC_DIRECTIVE = "(the exact object and goal are stated when the episode starts)"
_MEMORY_MARGIN_GB = 1.0


@dataclass(frozen=True)
class _Plan:
    split: str
    task: TaskSpec
    count: int
    perturbations: tuple[str, ...]  # one per row, or a single value for all


def _parse_mix(text: str) -> dict[str, float]:
    mix = {}
    for item in text.split(","):
        name, _, weight = item.partition("=")
        mix[name.strip()] = float(weight)
    if not mix or min(mix.values()) < 0 or sum(mix.values()) <= 0:
        raise ValueError(f"Expected --train-mix like 'none=0.2,mild=0.4,strong=0.4', got {text!r}")
    return mix


def _allocate(tasks: tuple[TaskSpec, ...], total: int, balance: str) -> dict[str, int]:
    """Rows per task: equal per family (split evenly inside it) or equal per task."""
    groups: dict[str, list[TaskSpec]] = {}
    for t in tasks:
        groups.setdefault(t.family if balance == "family" else t.name, []).append(t)
    per_group, extra = divmod(total, len(groups))
    out: dict[str, int] = {}
    for i, members in enumerate(groups.values()):
        n = per_group + (1 if i < extra else 0)
        each, rest = divmod(n, len(members))
        for j, t in enumerate(members):
            out[t.name] = each + (1 if j < rest else 0)
    return out


def _rung_pool(tiers: tuple[str, ...], mix: dict[str, float]) -> dict[str, float]:
    """Rung (and catalogue) tasks of ``tiers`` with per-task weights: a family's weight
    for a rung is split evenly over that family's tasks for it."""
    unknown = sorted(set(mix) - {t.rung for t in RUNG_TASKS.values()} - {"full"})
    if unknown:
        raise ValueError(f"Unknown rungs in --rung-mix: {unknown}")
    by_family_rung: dict[tuple[str, str], list[TaskSpec]] = {}
    for t in rung_tasks(*tiers, rungs=tuple(mix)):
        by_family_rung.setdefault((t.family, t.rung), []).append(t)
    if "full" in mix:
        for t in tasks_in(*tiers):
            by_family_rung.setdefault((t.family, "full"), []).append(t)
    weights: dict[str, float] = {}
    for (_, rung), members in by_family_rung.items():
        for t in members:
            weights[t.name] = mix[rung] / len(members)
    return weights


def _allocate_weighted(
    tasks: tuple[TaskSpec, ...], weights: dict[str, float], total: int
) -> dict[str, int]:
    """Rows per task: equal per family, then by weight inside it (largest remainder)."""
    families: dict[str, list[TaskSpec]] = {}
    for t in tasks:
        families.setdefault(t.family, []).append(t)
    per_family, extra = divmod(total, len(families))
    out: dict[str, int] = {}
    for i, members in enumerate(families.values()):
        n = per_family + (1 if i < extra else 0)
        wsum = sum(weights[t.name] for t in members)
        exact = {t.name: n * weights[t.name] / wsum for t in members}
        counts = {k: int(v) for k, v in exact.items()}
        for k in sorted(exact, key=lambda k: counts[k] - exact[k])[: n - sum(counts.values())]:
            counts[k] += 1
        out.update(counts)
    return out


def _rung_plans(args: argparse.Namespace, rng: random.Random) -> list[_Plan]:
    mix = _parse_mix(args.rung_mix)
    catalogue = {**{t.name: t for t in tasks_in("core", "heldout")}, **RUNG_TASKS}
    core = _rung_pool(("core",), mix)
    held = _rung_pool(("heldout",), mix)
    plans: list[_Plan] = []
    splits = (
        ("train", core, args.train_rows),
        ("eval", core, args.eval_rows),
        ("heldout", {**held, **core}, args.heldout_rows),
    )
    for split, weights, total in splits:
        if split not in args.splits:
            continue
        tasks = tuple(catalogue[n] for n in weights)
        counts = _allocate_weighted(tasks, weights, total)
        for name, n in counts.items():
            if split == "train":
                mix_p = _parse_mix(args.train_mix)
                perts = tuple(rng.choices(list(mix_p), weights=list(mix_p.values()), k=n))
            else:
                perts = ((args.eval_perturbation if split == "eval" else "heldout"),) * n
            plans.append(_Plan(split, catalogue[name], n, perts))
    return plans


def _plans(args: argparse.Namespace, rng: random.Random) -> list[_Plan]:
    if args.rung_mix:
        return _rung_plans(args, rng)
    training = tasks_in("core", "stretch") if args.stretch else tasks_in("core")
    plans: list[_Plan] = []
    if "train" in args.splits:
        mix = _parse_mix(args.train_mix)
        for name, n in _allocate(training, args.train_rows, args.balance).items():
            spec = next(t for t in training if t.name == name)
            draws = tuple(rng.choices(list(mix), weights=list(mix.values()), k=n))
            plans.append(_Plan("train", spec, n, draws))
    if "eval" in args.splits:
        for name, n in _allocate(tasks_in("core"), args.eval_rows, args.balance).items():
            spec = next(t for t in tasks_in("core") if t.name == name)
            plans.append(_Plan("eval", spec, n, (args.eval_perturbation,) * n))
    if "heldout" in args.splits:
        held = tasks_in("heldout") + tasks_in("core")
        for name, n in _allocate(held, args.heldout_rows, "task").items():
            spec = next(t for t in held if t.name == name)
            plans.append(_Plan("heldout", spec, n, ("heldout",) * n))
    return plans


def _candidate_seeds(spec: TaskSpec, split: str, n: int, rng: random.Random) -> list[int]:
    lo, hi = _SEED_RANGES[split]
    excluded = set(spec.excluded_seeds)
    pool = [s for s in rng.sample(range(lo, hi), min(hi - lo, 4 * n + 32)) if s not in excluded]
    return pool


def _available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    return float("inf")


def _screen_task(task: str, seeds: list[int], need: int) -> list[dict[str, Any]]:
    """Child process: reset ``seeds`` in order until ``need`` usable scenes are found."""
    from abc_rl.backend import AbcBackend
    from abc_rl.rung_scene import RungUnavailable, install_rung
    from abc_rl.tasks import get_task, resolve_randomization

    spec = get_task(task)
    kept: list[dict[str, Any]] = []
    for seed in seeds:
        try:
            backend = AbcBackend(
                task=spec.abc_task,
                seed=seed,
                image_size=(64, 64),
                enable_depth=False,
                randomization=resolve_randomization(spec, None) or None,
            )
        except RuntimeError as exc:
            # A seed whose randomizer cannot place the scene (put_relative's non-overlap sampler) is a broken
            # scene, which screening drops like any other.
            if "could not place" not in str(exc):
                raise
            continue
        try:
            if spec.rung is not None:
                try:
                    install_rung(backend, spec, seed)
                except RungUnavailable:
                    continue
            scene = backend.scene_config()
            native = backend.evaluate()
            prompt = backend.instruction
        finally:
            backend.close()
        lost = spec.screen_lost_objects and scene.get("object_lost_at_reset")
        if lost or native.get("success"):
            continue
        kept.append(
            {"seed": seed, "abc_prompt": prompt, "reset_reward": float(native.get("reward") or 0.0)}
        )
        if len(kept) >= need:
            break
    if len(kept) < need:
        raise RuntimeError(
            f"Only {len(kept)}/{need} usable seeds for {task!r} among {len(seeds)} candidates"
        )
    return kept


def _screen(spec: TaskSpec, seeds: list[int], need: int) -> list[dict[str, Any]]:
    # One task per process: a scene's peak memory goes back to the OS before the next one.
    while _available_gb() < spec.peak_memory_gb + _MEMORY_MARGIN_GB:
        print(f"screen wait task={spec.name} available_gb={_available_gb():.1f}", flush=True)
        time.sleep(10)
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        return pool.apply(_screen_task, (spec.name, seeds, need))


def _prompt(spec: TaskSpec, abc_prompt: str | None) -> str:
    if spec.rung is not None:
        # The rung scorer writes the instruction at reset; screened rows carry it verbatim.
        return abc_prompt or f"{spec.description} {_GENERIC_DIRECTIVE}"
    if abc_prompt:
        return spec.render_instruction(abc_prompt)
    return spec.instruction.replace("Task: {abc_prompt}", f"Task: {_GENERIC_DIRECTIVE}")


def build_rows(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    """All rows by split, a pure function of the arguments (and the simulator with --screen)."""
    eval_profile = getattr(args, "eval_sdk_profile", "minimal_v2_unaided")
    if "heldout" in args.splits and eval_profile not in UNAIDED_PROFILES:
        raise ValueError(
            f"Expected an unaided profile for held-out rows (one of {list(UNAIDED_PROFILES)}), "
            f"got {eval_profile!r}: training-only aids never reach the held-out suite"
        )
    args.eval_sdk_profile = eval_profile
    rng = random.Random(args.generator_seed)
    rows: dict[str, list[dict[str, Any]]] = {s: [] for s in args.splits}
    # Every plan's candidates come from rng in plan order before any screening, so screening plans side by side
    # (--screen-workers) writes the same rows.
    jobs = [
        (plan, _candidate_seeds(plan.task, plan.split, plan.count, rng))
        for plan in _plans(args, rng)
        if plan.count
    ]
    if args.screen:
        with ThreadPoolExecutor(args.screen_workers) as pool:
            picks = list(pool.map(lambda job: _screen(job[0].task, job[1], job[0].count), jobs))
    else:
        picks = [[{"seed": s} for s in candidates[: plan.count]] for plan, candidates in jobs]
    for (plan, _), picked in zip(jobs, picks, strict=True):
        for i, item in enumerate(picked):
            spec = plan.task
            rows[plan.split].append(
                {
                    "id": f"{plan.split}-{spec.name}-{item['seed']}",
                    "prompt": _prompt(spec, item.get("abc_prompt")),
                    "task": spec.name,
                    "seed": int(item["seed"]),
                    "perturbation": plan.perturbations[i],
                    "sdk_profile": (
                        args.sdk_profile if plan.split == "train" else args.eval_sdk_profile
                    ),
                    "max_physics_steps": spec.default_limits.max_physics_steps,
                    "tier": spec.tier,
                    "family": spec.family,
                    **({"rung": spec.rung or "full"} if args.rung_mix else {}),
                    "split": plan.split,
                    **({"reset_reward": item["reset_reward"]} if "reset_reward" in item else {}),
                }
            )
    for split_rows in rows.values():
        rng.shuffle(split_rows)
    if getattr(args, "sdk_profile_mix", "") and "train" in rows:
        _mix_profiles(rows["train"], args.sdk_profile_mix, args.generator_seed)
    return rows


def _mix_profiles(train_rows: list[dict[str, Any]], text: str, seed: int) -> None:
    """Give train rows profiles in the exact proportions of ``text`` (e.g. an aided and an
    unaided profile for a curriculum), assigned by a permutation of their own seed."""
    mix = _parse_mix(text)
    unknown = sorted(set(mix) - set(PROFILES))
    if unknown:
        raise ValueError(f"Expected --sdk-profile-mix names in {sorted(PROFILES)}, got {unknown}")
    total, n = sum(mix.values()), len(train_rows)
    counts = {name: int(n * w / total) for name, w in mix.items()}
    by_remainder = sorted(mix, key=lambda k: n * mix[k] / total - counts[k], reverse=True)
    for name in by_remainder[: n - sum(counts.values())]:
        counts[name] += 1
    order = list(range(n))
    random.Random(f"sdk-profile-mix-{seed}").shuffle(order)
    names = [name for name, c in counts.items() for _ in range(c)]
    for i, name in zip(order, names, strict=True):
        train_rows[i]["sdk_profile"] = name


def _git_revision() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _card(args: argparse.Namespace, rows: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "---",
        "license: apache-2.0",
        "tags: [robotics, reinforcement-learning, code-as-policy, abc-sim, halo]",
        "---",
        "",
        "# ABC-Sim code-as-policy GRPO rows",
        "",
        "Made for the White Circle Halo Competition. Each row names one ABC-Sim episode",
        "(task, seed, perturbation preset, SDK profile); the episode itself is built by",
        "the `abc_code` Halo environment in `abc-halo/` and scored by the task's native",
        "evaluator as improvement over the reset state. No trajectories are stored.",
        "",
        f"Generated by `abc-halo/dataset/scripts/make_dataset.py` with generator seed {args.generator_seed}"
        f"{' and simulator screening' if args.screen else ''}.",
        "",
        "| Split | Rows | Seeds | Tasks |",
        "| --- | --- | --- | --- |",
    ]
    for split, split_rows in rows.items():
        lo, hi = _SEED_RANGES[split]
        lines.append(
            f"| {split} | {len(split_rows)} | {lo}..{hi - 1} | {len({r['task'] for r in split_rows})} |"
        )
    lines += ["", "Rows per task:", ""]
    for split, split_rows in rows.items():
        counts = Counter(r["task"] for r in split_rows)
        lines.append(f"- {split}: " + ", ".join(f"{t} {n}" for t, n in sorted(counts.items())))
    lines += [
        "",
        "Train and eval share task families but never a seed; the heldout split adds task",
        "families never trained on (lego sorting, dish rack, spell words bair/xdof/agi) and a",
        "wider perturbation band. Upstream ABC at amazon-far/abc d0832d1.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, type=Path, help="Output directory.")
    p.add_argument("--generator-seed", type=int, default=0)
    p.add_argument(
        "--splits", nargs="+", default=["train", "eval", "heldout"], choices=list(_SEED_RANGES)
    )
    p.add_argument("--train-rows", type=int, default=2000)
    p.add_argument("--eval-rows", type=int, default=100)
    p.add_argument("--heldout-rows", type=int, default=100)
    p.add_argument("--stretch", action="store_true", help="Also train on the stretch tier.")
    p.add_argument("--balance", choices=["family", "task"], default="family")
    p.add_argument("--train-mix", default="none=0.2,mild=0.4,strong=0.4")
    p.add_argument("--eval-perturbation", default="mild")
    p.add_argument(
        "--sdk-profile", default="minimal", choices=sorted(PROFILES), help="Train rows' profile."
    )
    p.add_argument(
        "--sdk-profile-mix",
        default="",
        help="Train rows' profiles in proportion, e.g. 'minimal_v2=0.5,minimal_v2_unaided=0.5' "
        "(a curriculum anneals the aided share); overrides --sdk-profile for train rows.",
    )
    p.add_argument(
        "--eval-sdk-profile",
        default="minimal_v2_unaided",
        choices=sorted(PROFILES),
        help="Eval and held-out rows' profile. Held-out rows refuse a profile with a "
        "training-only aid (finger markers, marker_position).",
    )
    p.add_argument(
        "--rung-mix",
        default="",
        help="Rows are rung tasks, split per family by these weights, e.g. "
        "'reach_above=0.4,reach=0.3,touch=0.3' ('full' = the catalogue tasks).",
    )
    p.add_argument(
        "--screen",
        action="store_true",
        help="Reset each seed in the simulator and drop broken scenes.",
    )
    p.add_argument(
        "--screen-workers",
        type=int,
        default=1,
        help="Tasks screened side by side, one process each (the rows do not depend on it).",
    )
    args = p.parse_args()

    rows = build_rows(args)
    args.out.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        with open(args.out / f"{split}.jsonl", "w") as f:
            for row in split_rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        print(f"wrote split={split} rows={len(split_rows)} path={args.out / f'{split}.jsonl'}")
    (args.out / "README.md").write_text(_card(args, rows))
    manifest = {
        "args": {k: str(v) for k, v in vars(args).items() if k != "out"},
        "git_revision": _git_revision(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
