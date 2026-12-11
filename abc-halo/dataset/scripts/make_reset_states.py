#!/usr/bin/env python
"""Build diverse reset states (``abc_rl.resets``) and the dataset rows that start from them.

For every (task, seed) of the train split it builds the scene once (backend, then the
perturbation preset), draws ``--per-type`` states of each ``--types`` entry, validates
them, and writes:

- ``<out>/states.jsonl``: one ``ResetState`` per line (with its encoded snapshot);
- ``<out>/rows.jsonl``: one dataset row per state, the usual row fields plus ``reset``
  (name ``reset`` in ``context_fields``);
- ``<out>/yield.json``: kept / tried per task and type, and the rejection reasons.

Seeds must lie in the train split (0-9,999); held-out tasks and the ``heldout``
perturbation band are refused. One process per (task, seed) at a time, ``--processes``
in parallel; bottle_placement peaks near 5.6 GB per process.

    ABC_ROOT=... uv run python dataset/scripts/make_reset_states.py --out runs/resets/v1 \\
        --tasks handover bottle_throw --seeds 0-49 --per-type 6 --processes 8
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from abc_rl.resets.generate import RESET_TYPES, TRAIN_SEEDS, Rejection, ResetGenerator
from abc_rl.resets.goals import FAMILY_OF_TASK
from abc_rl.tasks import get_task

#: Default SDK profile of the rows: the profile the GRPO baseline runs use.
_SDK_PROFILE = "minimal"


def _seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    bad = [s for s in out if not TRAIN_SEEDS[0] <= s < TRAIN_SEEDS[1]]
    if bad:
        raise SystemExit(
            f"Expected train seeds in [{TRAIN_SEEDS[0]}, {TRAIN_SEEDS[1]}), got {bad[:5]}"
        )
    return out


def _scene(job: tuple[str, int, str, tuple[str, ...], int, str]) -> dict[str, Any]:
    task, seed, preset, types, per_type, profile = job
    spec = get_task(task)
    started = time.perf_counter()
    kept, rejected = [], []
    with ResetGenerator(task, seed, preset) as g:
        instruction = spec.render_instruction(g.backend.instruction)
        for reset_type in types:
            for index in range(per_type):
                r = g.generate(reset_type, index)
                if isinstance(r, Rejection):
                    rejected.append(r.__dict__)
                else:
                    kept.append(r.to_dict())
    rows = [
        {
            "id": f"reset-{task}-{seed}-{s['type']}-{s['index']}",
            "split": "train",
            "task": task,
            "family": spec.family,
            "tier": spec.tier,
            "rung": "full",
            "seed": seed,
            "perturbation": preset,
            "sdk_profile": profile,
            "max_physics_steps": spec.default_limits.max_physics_steps,
            "prompt": f"{instruction} Start: {s['situation']}",
            "reset_type": s["type"],
            "reset_bin": f"{s['type']}:{s['difficulty']}",
            "reset": s,
        }
        for s in kept
    ]
    return {
        "task": task,
        "seed": seed,
        "kept": kept,
        "rejected": rejected,
        "rows": rows,
        "wall_s": time.perf_counter() - started,
    }


def _guarded(job: tuple) -> dict[str, Any]:
    try:
        return _scene(job)
    except Exception as exc:  # one broken scene must not stop the batch; it is reported
        return {
            "task": job[0],
            "seed": job[1],
            "error": f"{type(exc).__name__}: {exc}"[:400],
            "traceback": traceback.format_exc()[-2000:],
        }


def _results(jobs: list[tuple], processes: int):
    """Scene results as they finish; in this process when ``processes`` is 1. A worker that
    dies raises ``BrokenProcessPool`` instead of hanging the batch."""
    if processes <= 1:
        yield from map(_guarded, jobs)
        return
    with ProcessPoolExecutor(
        processes, mp_context=mp.get_context("spawn"), max_tasks_per_child=4
    ) as pool:
        for future in as_completed([pool.submit(_guarded, job) for job in jobs]):
            yield future.result()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--tasks", nargs="+", default=sorted(FAMILY_OF_TASK), choices=sorted(FAMILY_OF_TASK)
    )
    p.add_argument("--seeds", default="0-19", help="train seeds, e.g. 0-49 or 3,5,10-20")
    p.add_argument("--types", nargs="+", default=list(RESET_TYPES), choices=list(RESET_TYPES))
    p.add_argument("--per-type", type=int, default=6, help="indices 0..N-1 per type and scene")
    p.add_argument("--perturbation", default="mild", choices=["none", "mild", "strong"])
    p.add_argument("--sdk-profile", default=_SDK_PROFILE)
    p.add_argument("--processes", type=int, default=1)
    args = p.parse_args()
    seeds = _seeds(args.seeds)
    jobs = [
        (task, s, args.perturbation, tuple(args.types), args.per_type, args.sdk_profile)
        for task in args.tasks
        for s in seeds
        if s not in set(get_task(task).excluded_seeds)
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    tried = collections.defaultdict(lambda: collections.Counter())
    reasons = collections.defaultdict(lambda: collections.Counter())
    failed = []
    with (
        open(args.out / "states.jsonl", "w") as states,
        open(args.out / "rows.jsonl", "w") as rows,
    ):
        for res in _results(jobs, args.processes):
            if "error" in res:
                failed.append(res)
                print(
                    f"scene task={res['task']} seed={res['seed']} FAILED {res['error']}", flush=True
                )
                continue
            for s in res["kept"]:
                states.write(json.dumps(s) + "\n")
                tried[(res["task"], s["type"])]["kept"] += 1
                tried[(res["task"], s["type"])][f"kept:{s['difficulty']}"] += 1
                if s["release_success"]:
                    tried[(res["task"], s["type"])]["release_success"] += 1
            for r in res["rejected"]:
                tried[(res["task"], r["type"])]["rejected"] += 1
                reasons[(res["task"], r["type"])].update(r["reasons"])
            for row in res["rows"]:
                rows.write(json.dumps(row) + "\n")
            states.flush()
            rows.flush()
            print(
                f"scene task={res['task']} seed={res['seed']} kept={len(res['kept'])} "
                f"rejected={len(res['rejected'])} wall_s={res['wall_s']:.1f}",
                flush=True,
            )
    summary = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "yield": {f"{t}/{ty}": dict(c) for (t, ty), c in sorted(tried.items())},
        "rejection_reasons": {f"{t}/{ty}": dict(c) for (t, ty), c in sorted(reasons.items())},
        "failed_scenes": failed,
    }
    (args.out / "yield.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["yield"], indent=1))


if __name__ == "__main__":
    main()
