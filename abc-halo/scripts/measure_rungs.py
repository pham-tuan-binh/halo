#!/usr/bin/env python
"""Measure rung tasks: blind-policy baselines and reference-policy ceilings.

``blind``: one rollout per (scene, seed, blind policy) on the plain scene; every
rung of the scene's ladder is installed on the same backend after reset and
scored on the settled final state. A blind policy never reads the instruction,
so its trajectory is the one it would produce on each rung task.

``reference``: the reference policy runs each rung task as an episode (rung
instruction, rung scorer, the task's default limits) under a perturbation preset.

    uv run python scripts/measure_rungs.py blind --scene handover --seeds 0-11 --out runs/rungs/blind.jsonl
    uv run python scripts/measure_rungs.py reference --policy minimal --rung reach --scene put_relative \
        --seeds 0-9 --perturbation mild --out runs/rungs/ref.jsonl

Rows append to ``--out`` (one JSON object per line); ``summarize`` prints the
per-rung means. Run one scene per process: a scene's peak memory is in its spec.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from abc_rl.env import AbcCodeEnv, EnvConfig
from abc_rl.rung_policies import BLIND_CELLS, BlindPolicy
from abc_rl.rung_scene import InstalledRung, RungUnavailable, rung_backend_factory
from abc_rl.tasks import RUNG_LADDERS, get_task, rung_task_name


def _seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def _append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def blind(args: argparse.Namespace) -> None:
    base = get_task(args.scene)
    kinds = args.policies.split(",") if args.policies else list(BLIND_CELLS)
    env = AbcCodeEnv(
        EnvConfig(sdk_profile="minimal", record_video=False, sandbox="inprocess", auto_views=())
    )
    for seed in _seeds(args.seeds):
        if seed in base.excluded_seeds:
            continue
        for kind in kinds:
            t0 = time.perf_counter()
            obs, _ = env.reset(task=base.name, seed=seed)
            scorers: dict[str, InstalledRung] = {}
            for rung in RUNG_LADDERS[args.scene]:
                try:
                    scorers[rung] = InstalledRung(
                        get_task(rung_task_name(args.scene, rung)), env.backend, seed
                    )
                except RungUnavailable:
                    continue
                scorers[rung].evaluate()  # the reset score fixes the reach falloff radius
            policy = BlindPolicy(kind)
            policy.reset(obs)
            info: dict[str, Any] = {}
            while not env.episode_over:
                code = policy.act(obs)
                if code is None:
                    info = env.end_episode()
                    break
                obs, _, _, _, info = env.step(code)
            for rung, scorer in scorers.items():
                ev = scorer.evaluate()
                row = {
                    "mode": "blind",
                    "policy": kind,
                    "scene": args.scene,
                    "family": base.family,
                    "rung": rung,
                    "seed": seed,
                    "objective": ev["reward"],
                    "success": ev["success"],
                    "metrics": ev["rung_metrics"],
                    "wall_s": round(time.perf_counter() - t0, 2),
                }
                _append(args.out, row)
            print(
                f"blind scene={args.scene} seed={seed} policy={kind} rungs={len(scorers)}",
                flush=True,
            )
    env.close()


def _resolvable(instruction: str, n_objects: int) -> bool:
    """Whether a script can ground the designators: positions, or the label of a lone object."""
    from abc_rl.rung_policies import parse_instruction

    parsed = parse_instruction(instruction)
    if parsed is None:
        return False
    targets = parsed[1].values()
    return all(t is not None and (t["kind"] != "only" or n_objects == 1) for t in targets)


def reference(args: argparse.Namespace) -> None:
    from abc_rl.rung_policies import ReferencePolicy

    task = get_task(rung_task_name(args.scene, args.rung))
    policy = ReferencePolicy(profile=args.policy)
    env = AbcCodeEnv(
        EnvConfig(
            sdk_profile=args.policy,
            enable_depth=args.policy == "full",
            depth_source=args.depth_source,
            record_video=False,
            sandbox="subprocess",
            perturbation=args.perturbation,
            backend_factory=rung_backend_factory,
        )
    )
    for seed in _seeds(args.seeds):
        if seed in task.excluded_seeds:
            continue
        t0 = time.perf_counter()
        try:
            obs, _ = env.reset(task=task.name, seed=seed)
        except Exception as e:  # an unavailable rung or a broken scene is not a policy failure
            print(f"reference task={task.name} seed={seed} skipped={type(e).__name__}: {e}")
            continue
        policy.reset(obs)
        final: dict[str, Any] = {}
        log: list[str] = []
        while not env.episode_over:
            code = policy.act(obs)
            if code is None:
                final = env.end_episode().get("final", {})
                break
            obs, _, _, _, info = env.step(code)
            log.append(obs.feedback if args.keep_feedback else obs.feedback[-600:])
            final = info.get("final", final)
        native = final.get("settled_native") or {}
        row = {
            "mode": "reference",
            "policy": args.policy,
            "perturbation": args.perturbation,
            "depth_source": args.depth_source if args.policy == "minimal_depth" else None,
            "scene": args.scene,
            "family": task.family,
            "rung": args.rung,
            "seed": seed,
            "instruction": env.instruction,
            "designators": env.backend.rung.record()["designators"] if env.backend else None,
            "resolvable": _resolvable(env.instruction, len(env.backend.rung.reset_state.objects)),
            "objective": final.get("settled_reward"),
            "improvement": final.get("improvement"),
            "success": final.get("settled_success"),
            "turns": final.get("turns"),
            "physics_steps": final.get("physics_steps"),
            "terminal_reason": final.get("terminal_reason"),
            "metrics": native.get("rung_metrics"),
            "targets": native.get("rung_targets"),
            "feedback_tail": log[-2:] if args.keep_feedback else None,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        _append(args.out, row)
        print(
            f"reference task={task.name} seed={seed} objective={row['objective']} "
            f"success={row['success']} turns={row['turns']} steps={row['physics_steps']}",
            flush=True,
        )
    env.close()


def summarize(args: argparse.Namespace) -> None:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for line in open(args.out):
        row = json.loads(line)
        policy = row["policy"] + (f"/{row['depth_source']}" if row.get("depth_source") else "")
        key = (row["mode"], policy, row.get("perturbation", ""), row["scene"], row["rung"])
        groups[key].append(row)
    for key, rows in sorted(groups.items()):
        objective = sum(float(r["objective"] or 0.0) for r in rows) / len(rows)
        success = sum(bool(r["success"]) for r in rows)
        turns = [r["turns"] for r in rows if r.get("turns") is not None]
        extra = f" mean_turns={sum(turns) / len(turns):.1f}" if turns else ""
        print(
            f"{' '.join(map(str, key))} n={len(rows)} mean_objective={objective:.3f} "
            f"success={success}/{len(rows)}{extra}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("blind")
    b.add_argument("--scene", required=True, choices=sorted(RUNG_LADDERS))
    b.add_argument("--seeds", default="0-11")
    b.add_argument("--policies", default="", help=f"comma list of {sorted(BLIND_CELLS)}")
    r = sub.add_parser("reference")
    r.add_argument("--scene", required=True, choices=sorted(RUNG_LADDERS))
    r.add_argument("--rung", required=True)
    r.add_argument("--policy", choices=["full", "minimal", "minimal_depth"], required=True)
    r.add_argument("--depth-source", default="estimated", choices=["sim", "sim_noisy", "estimated"])
    r.add_argument("--seeds", default="0-9")
    r.add_argument("--perturbation", default="none")
    r.add_argument("--keep-feedback", action="store_true")
    s = sub.add_parser("summarize")
    for q in (b, r, s):
        q.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    {"blind": blind, "reference": reference, "summarize": summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
