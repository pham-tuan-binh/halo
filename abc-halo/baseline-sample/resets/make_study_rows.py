#!/usr/bin/env python
"""Pick the study's rollout rows from a ``make_reset_states.py`` run: ``--per-bin`` rows per
(reset type, difficulty bin), round-robin over tasks, plus ``--controls`` plain rows per task
on the same scenes (no reset). Deterministic: rows are taken in (task, seed, index) order.

    python baseline-sample/resets/make_study_rows.py --rows runs/resets/local-yield/rows.jsonl \\
        --per-bin 6 --controls 1 --out baseline-sample/resets/rows/study.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--per-bin", type=int, default=6)
    p.add_argument("--controls", type=int, default=1, help="plain rows per task, no reset")
    p.add_argument("--sdk-profile", default=None, help="override every row's sdk_profile")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    by_bin: dict[str, dict[str, list[dict]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for r in rows:
        by_bin[r["reset_bin"]][r["task"]].append(r)
    picked = []
    for _, tasks in sorted(by_bin.items()):
        # Distinct scenes first: every seed's index 0, then index 1, ...
        queues = {
            t: sorted(rs, key=lambda r: (r["reset"]["index"], r["seed"])) for t, rs in tasks.items()
        }
        chosen: list[dict] = []
        while len(chosen) < args.per_bin and any(queues.values()):
            for t in sorted(queues):
                if queues[t] and len(chosen) < args.per_bin:
                    chosen.append(queues[t].pop(0))
        picked += chosen
    seen: dict[str, int] = collections.Counter()
    controls = []
    for r in sorted(rows, key=lambda r: (r["task"], r["seed"])):
        if seen[r["task"]] < args.controls and r["reset"]["type"] == "near_goal":
            seen[r["task"]] += 1
            plain = {k: v for k, v in r.items() if k not in ("reset", "reset_type", "reset_bin")}
            plain["prompt"] = plain["prompt"].split(" Start: ")[0]
            plain.update(id=f"plain-{r['task']}-{r['seed']}", reset_type="none", reset_bin="none")
            controls.append(plain)
    out = picked + controls
    if args.sdk_profile:
        for r in out:
            r["sdk_profile"] = args.sdk_profile
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(collections.Counter(r["reset_bin"] for r in out))


if __name__ == "__main__":
    main()
