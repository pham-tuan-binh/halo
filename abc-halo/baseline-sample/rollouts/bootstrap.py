#!/usr/bin/env python
"""Eval noise of the held-out suite: bootstrap standard error versus episode count, and the size needed
to detect a gain.

    python baseline-sample/rollouts/bootstrap.py rollouts/results/heldout-image-qwen3.5-9b --json q6.json

Resamples rows (a row is one held-out scene; its samples stay together) with replacement,
``--draws`` times per size, and reports the standard error of the mean objective and of the
success rate. The detectable-gain table uses a two-sided paired comparison at alpha 0.05 and
power 0.9 (z 1.96 + 1.28), with the per-row standard deviation of the base model as the
spread of the tuned-minus-base difference: an assumption that holds when the tuned model's
per-row spread is no larger than the base's and the two are uncorrelated (conservative when
they are positively correlated). A base model that never succeeds has a success spread of
zero, so the success column there is computed for a tuned rate equal to the gain instead
(binomial variance p(1-p)).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

_Z = 1.96 + 1.2816  # two-sided alpha 0.05, power 0.9


def _rows(path: Path) -> dict[str, list[dict]]:
    file = path / "episodes.jsonl" if path.is_dir() else path
    rows: dict[str, list[dict]] = defaultdict(list)
    for line in file.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("invalid") or e.get("objective") is None:
            continue
        rows[e["group"]].append(e)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200, 400])
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args()
    rows = _rows(args.run)
    keys = sorted(rows)
    obj = {k: statistics.mean(float(e["objective"]) for e in rows[k]) for k in keys}
    suc = {k: statistics.mean(float(bool(e["success"])) for e in rows[k]) for k in keys}
    n_eps = sum(len(v) for v in rows.values())
    rng = random.Random(0)
    per_row = n_eps / max(1, len(keys))
    out: dict = {
        "rows": len(keys),
        "episodes": n_eps,
        "samples_per_row": round(per_row, 2),
        "mean_objective": round(statistics.mean(obj.values()), 4),
        "success_rate": round(statistics.mean(suc.values()), 4),
        "row_sd_objective": round(statistics.pstdev(obj.values()), 4),
        "row_sd_success": round(statistics.pstdev(suc.values()), 4),
        "bootstrap": [],
        "episodes_needed": {},
    }
    for n in args.sizes:
        rows_n = max(1, round(n / per_row))
        mo, ms = [], []
        for _ in range(args.draws):
            pick = [rng.choice(keys) for _ in range(rows_n)]
            mo.append(statistics.mean(obj[k] for k in pick))
            ms.append(statistics.mean(suc[k] for k in pick))
        out["bootstrap"].append(
            {
                "episodes": n,
                "rows": rows_n,
                "se_objective": round(statistics.pstdev(mo), 4),
                "se_success": round(statistics.pstdev(ms), 4),
            }
        )
    sd_o = out["row_sd_objective"]
    p0 = out["success_rate"]
    for gain in (0.05, 0.10):
        # Rows needed for the difference of two independent means: 2 * (z * sd / gain)^2.
        rows_obj = math.ceil(2 * (_Z * sd_o / gain) ** 2) if sd_o > 0 else None
        p1 = min(1.0, p0 + gain)
        var = p0 * (1 - p0) + p1 * (1 - p1)
        rows_suc = math.ceil(_Z**2 * var / gain**2)
        out["episodes_needed"][f"+{gain:.2f}"] = {
            "objective_rows": rows_obj,
            "success_episodes_per_arm": rows_suc,
            "note": "success: binomial, base rate as measured"
            if p0 > 0
            else "success: base rate 0, binomial at the tuned rate",
        }
    print(json.dumps(out, indent=1))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
