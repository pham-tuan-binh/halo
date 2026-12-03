"""Markdown tables for docs/abc_perf.md from bench_sim.py JSON lines.

python benchmarks/report.py tasks benchmarks/results/tasks_baseline.jsonl benchmarks/results/tasks_default.jsonl
python benchmarks/report.py scaling benchmarks/results/scaling.jsonl
python benchmarks/report.py episodes benchmarks/results/episodes.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict


def _rows(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _median(values) -> float:
    return statistics.median(values) if values else float("nan")


def _short(task: str) -> str:
    return (
        task.replace("_item_to_other_side", "").replace("_from_table", "").replace("_on_board", "")
    )


def tasks(before_path: str, after_path: str) -> None:
    before = {r["task"]: r for r in _rows(before_path)}
    after = {r["task"]: r for r in _rows(after_path)}
    print(
        "| Task | Peak RSS MB | RSS after 5 more episodes MB | Construct s (first) | Next episode s | Physics steps/s | + eval, probe, 10 Hz video | Top 640x480 RGB ms | RGB-D ms |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for task, a in after.items():
        b = before.get(task, {})
        if "error" in a:
            print(f"| {_short(task)} | error: {a['error'][-80:]} |")
            continue

        def pair(key, fmt="{:.0f}", src=None, a=a, b=b):
            get = src or (lambda r: r.get(key))
            bv = get(b) if b and "error" not in b else None
            left = fmt.format(bv) if bv is not None else "n/a"
            return f"{left} → {fmt.format(get(a))}"

        print(
            "| "
            + " | ".join(
                [
                    _short(task),
                    pair("peak_mb"),
                    pair("", src=lambda r: r["rss_cycles_mb"][-1]),
                    pair("construct_first_s", "{:.2f}"),
                    pair("", "{:.2f}", src=lambda r: _median(r["construct_repeat_s"])),
                    pair("steps_per_s"),
                    pair("steps_per_s_eval_probe_video"),
                    pair("render_top_640_rgb_ms"),
                    pair("render_top_640_rgbd_ms"),
                ]
            )
            + " |"
        )


def scaling(path: str) -> None:
    rows = _rows(path)
    by = defaultdict(dict)
    for r in rows:
        by[(r["task"], r["label"])][r["procs"]] = r
    procs = sorted({r["procs"] for r in rows})
    print("| Task | Code | " + " | ".join(f"{n} proc" for n in procs) + " | Peak RSS per proc MB |")
    print("|---|---|" + "---|" * len(procs) + "---|")
    for (task, label), cells in sorted(by.items()):
        vals = [
            f"{cells[n]['steps_per_s_total']:,} ({cells[n]['steps_per_s_per_proc']:,})"
            if n in cells
            else ""
            for n in procs
        ]
        peak = max((c["peak_mb_max"] or 0) for c in cells.values())
        print(f"| {_short(task)} | {label} | " + " | ".join(vals) + f" | {peak:.0f} |")


def episodes(path: str) -> None:
    groups = defaultdict(list)
    for r in _rows(path):
        groups[(r["label"], r["config"])].append(r)
    print("| Code | Env config | Wall s (median) | Episodes/hour/process | Peak RSS MB | Outcome |")
    print("|---|---|---|---|---|---|")
    for (label, config), rs in groups.items():
        ok = [r for r in rs if "error" not in r]
        wall = _median([r["wall_s"] for r in ok])
        outcome = sorted(
            {f"{r['terminal_reason']}, {r['turns']} turns, {r['physics_steps']} steps" for r in ok}
        )
        print(
            f"| {label} | {config} | {wall:.1f} | {3600 / wall:.0f} | "
            f"{max(r['peak_mb'] for r in ok):.0f} | {'; '.join(outcome)} |"
        )


def concurrency(path: str) -> None:
    print(
        "| Code | Profile | Workers | LP_NUM_THREADS | Episodes/hour (node) | Wall s per episode (worker median) | Peak RSS per worker MB |"
    )
    print("|---|---|---|---|---|---|---|")
    for r in _rows(path):
        print(
            f"| {r['label']} | {r['profile']} | {r['parallel']} | {r['lp_num_threads'] or 'all'} | "
            f"{r['episodes_per_hour']:,} | {_median(r['walls_s']):.1f} | {r['peak_mb']:.0f} |"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks")
    t.add_argument("before")
    t.add_argument("after")
    sub.add_parser("scaling").add_argument("path")
    sub.add_parser("episodes").add_argument("path")
    sub.add_parser("concurrency").add_argument("path")
    a = p.parse_args()
    if a.cmd == "tasks":
        tasks(a.before, a.after)
    elif a.cmd == "scaling":
        scaling(a.path)
    elif a.cmd == "concurrency":
        concurrency(a.path)
    else:
        episodes(a.path)


if __name__ == "__main__":
    main()
