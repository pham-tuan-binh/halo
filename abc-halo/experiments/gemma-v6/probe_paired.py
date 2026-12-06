#!/usr/bin/env python
"""Paired comparison of two models on percept's check-turn probe (same states), with a state bootstrap.

    python3 abc-halo/experiments/gemma-v6/probe_paired.py --a <replies.jsonl of model A> --b <replies.jsonl of model B> \
        [--json out.json]

Per state answered by both: grasp-point error single turn (q-grip) and in history (h-grip), target error (q-tgt,
h-tgt), the check cell's offset (h-full): error and right direction (cosine > 0.5, score.py's definition), and the
swap tests: how far the offset answer moves with the previous turn's image (h-prev) and another scene's (h-donor).
Parsers are percept's (score.py). Medians, B − A on the shared states, 95 % intervals from 2,000 state resamples.
"""

import argparse
import importlib.util
import json
import random
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "percept_score", Path(__file__).resolve().parents[2] / "baseline-sample" / "percept" / "score.py")
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)


def _per_state(path: Path) -> dict:
    out: dict = {}
    for line in open(path):
        r = json.loads(line)
        key = (r["scene"], r["state"])
        s = out.setdefault(key, {})
        v, t = r["variant"], r["truth"]
        if v in ("q-grip", "h-grip"):
            g = score.parse_grippers(r["reply"], r["arm"])
            if g is not None:
                s[v] = float(np.hypot(g[0] - t["gripper"][0], g[1] - t["gripper"][1]))
        elif v in ("q-tgt", "h-tgt"):
            g = score.parse_target(r["reply"])
            if g is not None:
                s[v] = float(np.hypot(g[0] - t["target"][0], g[1] - t["target"][1]))
        elif v in ("h-full", "h-prev", "h-donor"):
            est, _ = score._estimate(r)
            if est is not None:
                s[v + ":est"] = est
                if v == "h-full":
                    tru = score._truth_offset(r)
                    s["h-full"] = float(np.hypot(est[0] - tru[0], est[1] - tru[1]))
                    cos = (est[0] * tru[0] + est[1] * tru[1]) / max(np.hypot(*est) * np.hypot(*tru), 1e-9)
                    s["h-full:dir"] = float(cos > 0.5)
    for s in out.values():
        for v in ("h-prev", "h-donor"):
            if v + ":est" in s and "h-full:est" in s:
                s["swap " + v] = float(np.hypot(*(np.array(s[v + ":est"]) - np.array(s["h-full:est"]))))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--a", required=True, type=Path)
    p.add_argument("--b", required=True, type=Path)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    A, B = _per_state(a.a), _per_state(a.b)
    rng = random.Random(0)
    res = {}
    metrics = ["q-grip", "h-grip", "q-tgt", "h-tgt", "h-full", "h-full:dir", "swap h-prev", "swap h-donor"]
    print("| metric | shared states | A median | B median | B − A [95 %] |")
    print("|---|---|---|---|---|")
    for m in metrics:
        keys = sorted(k for k in A if m in A[k] and k in B and m in B[k])
        if not keys:
            continue
        agg = np.mean if m.endswith(":dir") else np.median
        va, vb = np.array([A[k][m] for k in keys]), np.array([B[k][m] for k in keys])
        idx = np.arange(len(keys))
        draws = []
        for _ in range(2000):
            pick = np.array(rng.choices(idx, k=len(idx)))
            draws.append(agg(vb[pick]) - agg(va[pick]))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        res[m] = {"n": len(keys), "a": float(agg(va)), "b": float(agg(vb)), "delta": float(agg(vb) - agg(va)),
                  "ci": [float(lo), float(hi)]}
        print(f"| {m}{' (share)' if m.endswith(':dir') else ''} | {len(keys)} | {agg(va):.2f} | {agg(vb):.2f} | "
              f"{agg(vb) - agg(va):+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
