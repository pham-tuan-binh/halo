"""Steps 2-5, peek / decide / write the turn / run it: the teacher plays each spec through the harness.

One process per episode (seeded by its spec alone); results append to ``episodes.jsonl`` and the run resumes from
the ids already there. Each turn the teacher reads the image truth (peek), picks its phase (decide), writes a plan
and a cell (``abc_rl.teacher``), and the harness executes the cell in the simulator (run it for real).
"""

from __future__ import annotations

import json
import multiprocessing as mp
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


def _play_one(job: tuple[dict[str, Any], str, int]) -> dict[str, Any]:
    spec, out, max_turns = job
    import make_teacher_dataset as runner

    try:
        return runner._run_one(dict(spec), out, 0.0, max_turns, False)
    except Exception as e:  # one lost episode, not the run
        return {**spec, "error": f"{type(e).__name__}: {e}"[:500]}


def play_episodes(
    specs: list[dict[str, Any]], cfg: dict[str, Any], out: Path, workers: int
) -> None:
    """Play every spec not yet in ``out/episodes.jsonl``."""
    out.mkdir(parents=True, exist_ok=True)
    results = out / "episodes.jsonl"
    done = {json.loads(line)["id"] for line in results.open()} if results.exists() else set()
    jobs = [
        (teacher_settings(s, cfg), str(out), int(cfg["max_turns"]))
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
