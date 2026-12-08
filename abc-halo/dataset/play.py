"""Steps 2-5, peek / decide / write the turn / run it: the teacher plays each spec through the harness.

One process per episode (seeded by its spec alone); results append to ``episodes.jsonl`` and the run resumes from
the ids already there. Each turn the teacher reads the image truth (peek), picks its phase (decide), writes a plan
and a cell (``abc_rl.teacher``), and the harness executes the cell in the simulator (run it for real).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def teacher_settings(spec: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """The episode runner's spec: the drawn spec plus the teacher settings the config fixes."""
    starts = {"goal": "goal", "offnominal": "offnominal", "midtask": "midtask"}
    return {
        "id": spec["id"],
        "task": spec["task"],
        "family": spec["family"],
        "rung": spec["rung"],
        "seed": spec["seed"],
        "perturbation": spec["perturbation"],
        "split": spec["split"],
        "start_kind_name": spec["start_kind"],
        "start_index_draw": spec["index"],
        **(
            {
                "start_kind": starts[spec["start"]],
                "start_sub": spec["start_sub"] or "",
                "start_index": spec["index"],
            }
            if spec["start"]
            else {}
        ),
        "interface": "minimal_v2_unaided",
        "aided": False,
        "reading_source": "true",
        "noise_scale": 0.0,
        "explicit_check_readings": True,
        "offset_readings": False,
        "keep_occluded_target": True,
        "hidden_turns": True,
        "verify_stop": True,
        "end_on_success": False,
        "verify_reread_target": True,
        "goal_nominal_check": not cfg["goal_measured_map"],
        "wrist_moments": bool(cfg["wrist"]["moments"]),
        "wrist_correction": "top",
        "target_mode": spec["target_mode"],
        "first_read_error_units": spec["stale_read_units"],
        "stale_read_beside": bool(cfg["stale_first_read"].get("beside")),
        "record_timeline": bool(cfg.get("viewer_timeline")),
        "execution_offset_m": spec["landing_offset_m"],
        "tags": {
            "dataset": "teacher-one",
            "start_kind": spec["start_kind"],
            "offset_mode": "subtract",
            "stop": "evidence",
            "split": spec["split"],
            "target_mode": spec["target_mode"],
        },
    }


#: Causes that belong to the drawn scene, not to the teacher: the spec gets another seed.
SCENE_UNAVAILABLE = (
    "RungUnavailable",
    "Reset failed",
    "placed bottles rest in the bin",
    "unreachable",
)
#: Seeds tried per spec (the drawn one, then re-drawn ones) before it counts as not played; handover
#: scenes reset on about 43 % of seeds, so 8 tries leave about 1 % unplayed.
SEED_ATTEMPTS = 8


def scene_unavailable(rec: dict[str, Any]) -> str | None:
    """Why this record's scene or start state could not be made, or None if it was played."""
    s = rec.get("summary") or {}
    why = (
        rec.get("skipped")
        or rec.get("error")
        or (s.get("error") if s.get("infrastructure_failure") else None)
    )
    return why if why and any(k in why for k in SCENE_UNAVAILABLE) else None


def _play_one(job: tuple[dict[str, Any], str, int, dict[str, Any]]) -> dict[str, Any]:
    """One spec: play it; when its scene cannot be made, re-draw the seed (from the spec's index alone)."""
    spec, out, max_turns, seeds = job
    import make_teacher_dataset as runner

    attempts, rec = [], {}
    for k in range(SEED_ATTEMPTS):
        s = dict(spec)
        if k:
            seed = random.Random(
                f"{seeds['generator_seed']}:{spec['start_index_draw']}:{k}"
            ).randrange(*seeds["train"])
            # a re-drawn seed can repeat another spec's task and seed: the attempt suffix keeps ids unique
            s["id"] = spec["id"].replace(f"-s{spec['seed']}-", f"-s{seed}-") + f"-r{k}"
            s["seed"] = seed
            s["split"] = "validation" if seed % int(seeds["validation_every"]) == 0 else "train"
            s["tags"] = {**s["tags"], "split": s["split"]}
        try:
            rec = runner._run_one(dict(s), out, 0.0, max_turns, False)
        except Exception as e:  # one lost episode, not the run
            rec = {**s, "error": f"{type(e).__name__}: {e}"[:500]}
        why = scene_unavailable(rec)
        if why is None:
            break
        attempts.append({"seed": s["seed"], "cause": why[:200]})
    return {**rec, "spec_id": spec["id"], "seed_attempts": attempts}


def play_episodes(
    specs: list[dict[str, Any]], cfg: dict[str, Any], out: Path, workers: int
) -> None:
    """Play every spec not yet in ``out/episodes.jsonl``."""
    out.mkdir(parents=True, exist_ok=True)
    results = out / "episodes.jsonl"
    done = {json.loads(line)["spec_id"] for line in results.open()} if results.exists() else set()
    seeds = {
        "generator_seed": cfg["generator_seed"],
        "train": cfg["seeds"]["train"],
        "validation_every": cfg["seeds"]["validation_every"],
    }
    jobs = [
        (teacher_settings(s, cfg), str(out), int(cfg["max_turns"]), seeds)
        for s in specs
        if s["id"] not in done
    ]
    print(f"play specs={len(specs)} todo={len(jobs)} workers={workers}", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool, results.open("a") as f:
        for i, rec in enumerate(pool.imap_unordered(_play_one, jobs), start=1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 100 == 0 or i == len(jobs):
                print(f"play {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
