#!/usr/bin/env python
"""Per reset bin: pass rate, mean objective and the share of GRPO groups with reward variance.

Reads ``rollouts.py`` output (``episodes.*.jsonl``) of one or more runs; a group is one row
(``group``), its episodes the row's samples. Invalid episodes (infrastructure failures)
are left out, as Halo leaves them out of the group baseline. Prints a markdown table and
writes ``<out>`` JSON with the same numbers, per bin and per (bin, task).

    python baseline-sample/resets/analyze.py runs/resets-study --out baseline-sample/resets/results.json
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path


def _load(dirs: list[Path]) -> list[dict]:
    out = []
    for d in dirs:
        for path in sorted(d.glob("episodes*.jsonl")):
            out += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return out


def _stats(episodes: list[dict]) -> dict:
    valid = [e for e in episodes if not e.get("invalid") and e.get("objective") is not None]
    groups: dict[str, list[float]] = collections.defaultdict(list)
    for e in valid:
        groups[e["group"]].append(float(e["objective"]))
    n = len(valid)
    return {
        "episodes": n,
        "invalid": len(episodes) - n,
        "groups": len(groups),
        "pass_rate": sum(bool(e["success"]) for e in valid) / n if n else None,
        "passes": sum(bool(e["success"]) for e in valid),
        "mean_objective": statistics.fmean(e["objective"] for e in valid) if n else None,
        "groups_with_variance": sum(1 for v in groups.values() if len(v) > 1 and max(v) > min(v)),
        "groups_with_a_pass": len({e["group"] for e in valid if e["success"]}),
        "group_pass_rates": sorted(
            round(sum(1 for e in valid if e["group"] == g and e["success"]) / len(v), 3)
            for g, v in groups.items()
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--rows", type=Path, help="study rows: also split bins by whether a bare release solves"
    )
    args = p.parse_args()
    episodes = _load(args.runs)
    release = {}
    if args.rows:
        for line in args.rows.read_text().splitlines():
            r = json.loads(line)
            if r.get("reset"):
                release[r["id"]] = bool(r["reset"]["release_success"])
    by_bin: dict[str, list[dict]] = collections.defaultdict(list)
    by_bin_task: dict[str, list[dict]] = collections.defaultdict(list)
    for e in episodes:
        b = e.get("reset_bin") or "none"
        by_bin[b].append(e)
        if e["group"] in release:
            by_bin[f"{b} [{'release solves' if release[e['group']] else 'release fails'}]"].append(
                e
            )
        by_bin_task[f"{b} | {e['task']}"].append(e)
    table = {b: _stats(v) for b, v in sorted(by_bin.items())}
    detail = {b: _stats(v) for b, v in sorted(by_bin_task.items())}
    print(
        "| bin | episodes (groups) | pass rate | mean objective | groups with variance | groups with a pass |"
    )
    print("| --- | --- | --- | --- | --- | --- |")
    for b, s in table.items():
        if not s["episodes"]:
            continue
        print(
            f"| {b} | {s['episodes']} ({s['groups']}) | {s['passes']}/{s['episodes']} = "
            f"{s['pass_rate']:.2f} | {s['mean_objective']:.3f} | "
            f"{s['groups_with_variance']}/{s['groups']} | {s['groups_with_a_pass']}/{s['groups']} |"
        )
    if args.out:
        args.out.write_text(json.dumps({"by_bin": table, "by_bin_task": detail}, indent=1) + "\n")


if __name__ == "__main__":
    main()
