#!/usr/bin/env python
"""Percept's check-turn probe, OFF vs ON paired on the same states (percept/score.py's parser and statistics).

    python abc-halo/baseline-sample/reasoning/probe_paired.py --replies <dir>/replies-*-o*.jsonl --json probe.json

percept/score.py scores each variant on the replies it can parse, and reasoning ON leaves many check cells
unparsed (a turn cut inside its reasoning has no content), so its per-variant numbers compare different states.
Here, per model and variant: the share of replies cut at the token cap and parsed, then rank correlation of |offset|,
share within 60° of the true direction and median error on the states BOTH modes answered, with a 95 % bootstrap
of ON − OFF (states resampled). The swap read, per mode: on states where h-full and h-donor (or h-prev) both parsed,
direction accuracy with the real image minus with the swapped one, and the median move of the answer.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "percept_score", Path(__file__).resolve().parents[1] / "percept" / "score.py"
)
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)


def _right(est: list[float], tru: list[float]) -> float:
    e, t = np.asarray(est, float), np.asarray(tru, float)
    return float((e @ t) / max(np.hypot(*e) * np.hypot(*t), 1e-9) > 0.5)


def _boot(on: list[float], off: list[float], rng: random.Random, n: int = 2000, stat=np.mean) -> list[float]:
    idx = range(len(on))
    d = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        d.append(stat([on[i] for i in s]) - stat([off[i] for i in s]))
    return [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--replies", type=Path, nargs="+", required=True)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    # by[model][mode][variant][state] = (estimate or None, truth, cut)
    by: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for f in args.replies:
        for line in f.read_text().splitlines():
            r = json.loads(line)
            model, mode = r["model"].rsplit("-", 1)
            est, _ = score._estimate(r) if not r.get("error") else (None, None)
            by[model][mode][r["variant"]][f"{r['scene']}/{r['state']}"] = (
                est, score._truth_offset(r), r.get("finish_reason") == "length")
    rng = random.Random(0)
    out: dict = {}
    for model, modes in by.items():
        out[model] = {"variants": {}, "swap": {}}
        print(f"\n## {model}\n")
        print("| variant | cut OFF / ON | parsed OFF / ON | matched | rank OFF → ON | right dir OFF → ON [Δ 95 %] | "
              "median err OFF → ON [Δ 95 %] |")
        print("|---|---|---|---|---|---|---|")
        for v in sorted(set(modes.get("off", {})) | set(modes.get("on", {}))):
            off, on = modes.get("off", {}).get(v, {}), modes.get("on", {}).get(v, {})
            keys = sorted(k for k in off if k in on and off[k][0] is not None and on[k][0] is not None)
            row = {
                "asked": [len(off), len(on)],
                "cut_share": [round(float(np.mean([x[2] for x in d.values()])), 3) if d else None for d in (off, on)],
                "parsed": [sum(x[0] is not None for x in d.values()) for d in (off, on)],
                "matched": len(keys),
            }
            if keys:
                s_off = score.stats([(off[k][0], off[k][1]) for k in keys])
                s_on = score.stats([(on[k][0], on[k][1]) for k in keys])
                r_off = [_right(off[k][0], off[k][1]) for k in keys]
                r_on = [_right(on[k][0], on[k][1]) for k in keys]
                e_off = [float(np.hypot(*np.subtract(off[k][0], off[k][1]))) for k in keys]
                e_on = [float(np.hypot(*np.subtract(on[k][0], on[k][1]))) for k in keys]
                row.update({"off": s_off, "on": s_on, "right_direction_delta_ci": _boot(r_on, r_off, rng),
                            "err_median_delta_ci": _boot(e_on, e_off, rng, stat=np.median)})
                print(f"| {v} | {row['cut_share'][0]} / {row['cut_share'][1]} | {row['parsed'][0]} / {row['parsed'][1]} "
                      f"| {len(keys)} | {s_off['spearman_dist']} → {s_on['spearman_dist']} | {s_off['right_direction']} → "
                      f"{s_on['right_direction']} [{row['right_direction_delta_ci'][0]:+.3f}, "
                      f"{row['right_direction_delta_ci'][1]:+.3f}] | {s_off['err_median']} → {s_on['err_median']} "
                      f"[{row['err_median_delta_ci'][0]:+.1f}, {row['err_median_delta_ci'][1]:+.1f}] |")
            out[model]["variants"][v] = row
        print("\n| swap (per mode, states where both variants parsed) | n | right dir real → swapped | answer moves (median) |")
        print("|---|---|---|---|")
        for mode, vs in sorted(modes.items()):
            for sw in ("h-donor", "h-prev"):
                a, b = vs.get("h-full", {}), vs.get(sw, {})
                keys = sorted(k for k in a if k in b and a[k][0] is not None and b[k][0] is not None)
                if not keys:
                    continue
                real = float(np.mean([_right(a[k][0], a[k][1]) for k in keys]))
                swapped = float(np.mean([_right(b[k][0], a[k][1]) for k in keys]))  # scored against the real truth
                move = float(np.median([np.hypot(*(np.subtract(a[k][0], b[k][0]))) for k in keys]))
                out[model]["swap"][f"{mode}:{sw}"] = {"n": len(keys), "right_real": round(real, 3),
                                                      "right_swapped": round(swapped, 3), "move_median": round(move, 1)}
                print(f"| {mode}: h-full vs {sw} | {len(keys)} | {real:.3f} → {swapped:.3f} | {move:.1f} |")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
