#!/usr/bin/env python
"""Where the start policy leaves something for GRPO to learn: per task, the share of groups (one row, its samples) with
reward variance, and the curriculum drawn by it. Standard library only (runs on the host).

    python variance.py probe <pool.jsonl> --per-cell 6 --out <probe.jsonl>      # K rows per curriculum task
    python variance.py report <rollouts dir> --json <variance.json>             # per task: groups with variance, pass, reward
    python variance.py mix <pool.jsonl> --cells "task=w,..." --n 800 --exclude <probe.jsonl> --out <train.jsonl>
    python variance.py cells <variance.json>                                   # the mix weights a table gives

Curriculum tasks: the reach, touch and grasp_lift rungs of every family, and the full put_relative, grab_from_clutter
and handover tasks. A group has reward variance when its rewards (the settled improvement GRPO trains on) are not all
equal; Halo's ``drop_degenerate_groups`` drops the others. Also reported: groups whose reward spread is at least 0.1,
and groups whose pass/fail differs.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import statistics
import time
from pathlib import Path

RUNGS = ("reach", "reach_above", "touch", "grasp_lift", "carry_to")
FULL = ("put_relative", "grab_from_clutter", "handover")


def in_curriculum(task: str) -> bool:
    return task in FULL or task.rsplit(".", 1)[-1] in RUNGS and "." in task


def probe(args: argparse.Namespace) -> None:
    by_task = collections.defaultdict(list)
    for row in map(json.loads, args.pool.open()):
        if in_curriculum(row["task"]):
            by_task[row["task"]].append(row)
    rng = random.Random(0)
    chosen = []
    for task in sorted(by_task):
        chosen += rng.sample(by_task[task], min(args.per_cell, len(by_task[task])))
    args.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in chosen))
    print(
        "probe",
        json.dumps(
            {
                "tasks": len(by_task),
                "rows": len(chosen),
                "pool_rows_per_task": {t: len(v) for t, v in sorted(by_task.items())},
            }
        ),
    )


def report(args: argparse.Namespace) -> None:
    groups = collections.defaultdict(list)
    for path in sorted(args.res.rglob("episodes*.jsonl")):
        for e in map(json.loads, path.open()):
            if e.get("invalid") or e.get("generation_error"):
                continue
            groups[(e["task"], e["group"])].append(e)
    table = {}
    for task in sorted({t for t, _ in groups}):
        gs = [g for (t, _), g in groups.items() if t == task]
        rewards = [[float(e.get("improvement") or 0.0) for e in g] for g in gs]
        passes = [[bool(e.get("success")) for e in g] for g in gs]
        table[task] = {
            "groups": len(gs),
            "episodes": sum(map(len, gs)),
            "pass": round(statistics.mean(p for g in passes for p in g), 3),
            "reward": round(statistics.mean(r for g in rewards for r in g), 3),
            "var_groups": round(statistics.mean(len(set(g)) > 1 for g in rewards), 3),
            "spread_groups": round(statistics.mean(max(g) - min(g) >= 0.1 for g in rewards), 3),
            "pass_var_groups": round(statistics.mean(len(set(g)) > 1 for g in passes), 3),
            "within_std": round(statistics.mean(statistics.pstdev(g) for g in rewards), 3),
            "turns": round(statistics.mean(e.get("turns") or 0 for g in gs for e in g), 2),
            # Episodes the silent turn cap ended (not done(), not the physics budget).
            "cap_share": round(
                statistics.mean(e.get("terminal_reason") == "turn_budget" for g in gs for e in g), 3
            ),
        }
    keys = [
        "groups",
        "pass",
        "reward",
        "var_groups",
        "spread_groups",
        "pass_var_groups",
        "within_std",
        "turns",
        "cap_share",
    ]
    print("| task | " + " | ".join(keys) + " |")
    print("|---" * (len(keys) + 1) + "|")
    for task, row in table.items():
        print(f"| {task} | " + " | ".join(str(row[k]) for k in keys) + " |")
    if args.json:
        args.json.write_text(json.dumps(table, indent=1))


def mix(args: argparse.Namespace) -> None:
    excluded = {json.loads(line)["id"] for line in args.exclude.open()} if args.exclude else set()
    pool = collections.defaultdict(list)
    for row in map(json.loads, args.pool.open()):
        if row["id"] not in excluded:
            pool[row["task"]].append(row)
    weights = {}
    for item in args.cells.split(","):
        task, w = item.split("=")
        if task not in pool:
            raise SystemExit(f"no pool rows for task {task}")
        weights[task] = float(w)
    total = sum(weights.values())
    rng = random.Random(args.seed)
    rows = []
    for task, w in sorted(weights.items()):
        k = round(args.n * w / total)
        # Each pool row once before any repeats (a row is a scene; its samples differ every visit).
        picked = []
        while len(picked) < k:
            batch = pool[task][:]
            rng.shuffle(batch)
            picked += batch[: k - len(picked)]
        rows += picked
    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    counts = collections.Counter(r["task"] for r in rows)
    print(
        "mix",
        json.dumps(
            {
                "rows": len(rows),
                "distinct": len({r["id"] for r in rows}),
                "per_task": dict(sorted(counts.items())),
            }
        ),
    )


def cells(args: argparse.Namespace) -> None:
    """The mix weights: each task's share of groups with reward variance. Tasks with none are left out, and so are
    tasks whose episodes the turn cap ends more often than MIX_CAP_SHARE_MAX (unset: no limit): training on rows
    that nearly all end at the cap rewards hurrying. With MIX_OVERRIDE_WAIT seconds set, a ~/cells.override written
    within them replaces the computed weights (a reviewed mix)."""
    override = Path.home() / "cells.override"
    deadline = time.time() + float(os.environ.get("MIX_OVERRIDE_WAIT") or 0)
    while time.time() < deadline and not override.exists():
        time.sleep(10)
    if override.exists():
        print(override.read_text().strip())
        return
    table = json.loads(args.table.read_text())
    cap_max = (
        float(os.environ["MIX_CAP_SHARE_MAX"]) if os.environ.get("MIX_CAP_SHARE_MAX") else None
    )
    # A task is kept only if some group's rewards spread by at least 0.1 (one whose rows all score alike trains
    # nothing, e.g. the bottle full tasks).
    weights = {
        task: row["var_groups"]
        for task, row in sorted(table.items())
        if row["var_groups"] > 0
        and row.get("spread_groups", 1) > 0
        and (cap_max is None or row.get("cap_share", 0.0) <= cap_max)
    }
    # MIX_RUNG_SHARES "reach=0.2,reach_above=0.2": those rungs take exactly these shares of the rows (spread over
    # their tasks by weight); every other task shares the rest by weight.
    shares = dict(
        (k, float(x))
        for k, x in (
            item.split("=") for item in os.environ.get("MIX_RUNG_SHARES", "").split(",") if item
        )
    )
    if shares:

        def rung_of(task: str) -> str:
            return task.rsplit(".", 1)[-1] if "." in task else "full"

        fixed = {r: sum(w for t, w in weights.items() if rung_of(t) == r) for r in shares}
        missing = [r for r, total in fixed.items() if total == 0]
        if missing:
            raise SystemExit(f"MIX_RUNG_SHARES names rungs with no kept task: {missing}")
        rest = sum(w for t, w in weights.items() if rung_of(t) not in shares)
        free = 1.0 - sum(shares.values())
        weights = {
            t: (
                w * shares[rung_of(t)] / fixed[rung_of(t)]
                if rung_of(t) in shares
                else w * free / rest
            )
            for t, w in weights.items()
        }
    print(",".join(f"{task}={round(w, 4)}" for task, w in weights.items()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("probe")
    a.add_argument("pool", type=Path)
    a.add_argument("--per-cell", type=int, default=6)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("report")
    b.add_argument("res", type=Path)
    b.add_argument("--json", type=Path)
    c = sub.add_parser("mix")
    c.add_argument("pool", type=Path)
    c.add_argument("--cells", required=True)
    c.add_argument("--n", type=int, default=800)
    c.add_argument("--exclude", type=Path)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("cells")
    d.add_argument("table", type=Path)
    args = p.parse_args()
    {"probe": probe, "report": report, "mix": mix, "cells": cells}[args.cmd](args)


if __name__ == "__main__":
    main()
