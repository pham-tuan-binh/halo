"""Run one ``eval_abc.py`` scoring as N processes over shards of its rows, then merge the results.

Halo's ``eval_env.py`` runs every episode as a thread of one process; with CPU rendering
(OSMesa) that process, not the model server, sets the pace. Splitting the rows over
processes keeps each episode exactly as ``eval_env.py`` runs it and only changes how many
run side by side. The merged ``results.json`` is the concatenation of the shards' lists, in
row order, so it reads like one unsharded run.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from pipeline.record import REPO_ROOT, RunRecord


def score_sharded(
    build_argv: Callable[[Path, Path, Path, int], list[str]],
    dataset: Path,
    res: Path,
    *,
    processes: int,
    workers: int,
    env: dict[str, str],
    record: RunRecord,
    log_dir: Path,
    log_name: str,
) -> None:
    """Score ``dataset`` into ``res/{results.json,trajectories.jsonl}`` with up to ``processes`` shards.

    ``build_argv(rows, results_path, trajectories_path, max_workers)`` returns one
    ``eval_abc.py`` command line. Raises ``RuntimeError`` with the failed shard's log tail.
    """
    rows = [line for line in dataset.read_text().splitlines() if line.strip()]
    n = max(1, min(processes, len(rows)))
    shards = res / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(n):
        part = shards / f"rows-{i}.jsonl"
        # Round-robin keeps each shard's task mix like the whole file's.
        part.write_text("".join(r + "\n" for r in rows[i::n]))
        argv = build_argv(
            part,
            shards / f"results-{i}.json",
            shards / f"trajectories-{i}.jsonl",
            max(1, workers // n),
        )
        log = log_dir / (f"{log_name}.log" if n == 1 else f"{log_name}-shard{i}.log")
        jobs.append((argv, log, open(log, "w")))  # noqa: SIM115  closed below
    t0 = time.monotonic()
    procs = [
        subprocess.Popen(argv, cwd=REPO_ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        for argv, _, f in jobs
    ]
    codes = [p.wait() for p in procs]
    wall = time.monotonic() - t0
    for (argv, log, f), code in zip(jobs, codes, strict=True):
        f.close()
        record.add_command(argv, returncode=code, wall_s=wall, log=log)
    failed = [(log, code) for (_, log, _), code in zip(jobs, codes, strict=True) if code]
    if failed:
        log, code = failed[0]
        tail = "\n".join(log.read_text().splitlines()[-25:])
        raise RuntimeError(f"{len(failed)}/{n} eval shards failed; {log} exited {code}:\n{tail}")
    merged = [e for i in range(n) for e in json.loads((shards / f"results-{i}.json").read_text())]
    # File order by row id where every entry carries one (eval_env.py may write in completion order).
    position = {json.loads(r).get("id"): k for k, r in enumerate(rows)}
    if all(e.get("id") in position for e in merged):
        merged.sort(key=lambda e: position[e["id"]])
    (res / "results.json").write_text(json.dumps(merged, indent=1) + "\n")
    with open(res / "trajectories.jsonl", "w") as out:
        for i in range(n):
            path = shards / f"trajectories-{i}.jsonl"
            if path.exists():
                out.write(path.read_text())
    print(f"scored rows={len(rows)} shards={n} wall_s={wall:.0f} out={res}", flush=True)
