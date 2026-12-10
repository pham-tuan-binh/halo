#!/usr/bin/env python
"""The judged eval at three seeds per model: scores, spread, and paired differences on the same items.

    python3 abc-halo/experiments/one/judged3_report.py base=<dir> one-3980=<dir> [rl-70=<dir> ...] [--json out.json]

Each <dir> holds seed<N>/ folders (or a NAME=seed1:<dir>,seed2:<dir>,... list), each a `run.py judged-eval --out`
folder (judged.json, run.json, results/model/g*/<part>/results.json). Per model and seed: success (the judged metric),
mean reward, episodes, invalid, success per part (eval = the 100 fixed items, fresh-eval, fresh-heldout), wall time.
Paired differences between models are over the same (seed, item): at a seed both models see the same 200 items. The
95 % interval resamples items within each seed (2,000 draws), so a seed keeps its 200 items.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

PARTS = ("eval", "fresh-eval", "fresh-heldout")
BOOT = 2000


def seeds_of(spec: str) -> dict[int, Path]:
    if ":" in spec.split(",")[0]:
        return {int(k.removeprefix("seed")): Path(v) for k, v in (x.split(":", 1) for x in spec.split(","))}
    return {int(p.name.removeprefix("seed")): p for p in sorted(Path(spec).glob("seed*")) if (p / "judged.json").exists()}


def items(run: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(run.glob("results/model/g*/*/results.json")):
        for it in json.load(open(f)):
            s = it["samples"][0] if it.get("samples") else {}
            out[f"{f.parent.name}/{it['id']}"] = {"pass": float(bool(s.get("success"))), "part": f.parent.name,
                                                  "invalid": bool(s.get("invalid"))}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("models", nargs="+", help="NAME=DIR or NAME=seed1:DIR,seed2:DIR")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    models = {m.split("=", 1)[0]: seeds_of(m.split("=", 1)[1]) for m in a.models}
    data = {n: {s: items(d) for s, d in runs.items()} for n, runs in models.items()}
    out: dict = {"models": {}, "paired": {}}
    print("| model | seed | success | mean reward | episodes | invalid | eval (100) | fresh-eval (50) | fresh-heldout (50) "
          "| wall s | run record |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for n, runs in models.items():
        rows = []
        for s, d in sorted(runs.items()):
            j, r = json.load(open(d / "judged.json")), json.load(open(d / "run.json"))
            parts = {k: j["parts"][k]["success_rate"] for k in PARTS if k in j["parts"]}
            rows.append({"seed": s, "success": j["success_rate"], "mean_reward": j["mean_reward"], "episodes": j["episodes"],
                         "invalid": j["invalid"], "parts": parts, "wall_s": r.get("wall_s"), "contract": j.get("contract"),
                         "record": str(d)})
            print(f"| {n} | {s} | {j['success_rate']:.3f} | {j['mean_reward']:.4f} | {j['episodes']} | {j['invalid']} | "
                  + " | ".join(f"{parts.get(k, float('nan')):.2f}" for k in PARTS) + f" | {r.get('wall_s')} | `{d}` |")
        sc = [x["success"] for x in rows]
        out["models"][n] = {"seeds": rows, "mean": statistics.mean(sc), "min": min(sc), "max": max(sc),
                            "sd": statistics.stdev(sc) if len(sc) > 1 else 0.0}
    print("\n| model | seeds | mean success | min - max | sd across seeds |")
    print("|---|---|---|---|---|")
    for n, m in out["models"].items():
        print(f"| {n} | {len(m['seeds'])} | {m['mean']:.4f} | {m['min']:.3f} - {m['max']:.3f} | {m['sd']:.4f} |")

    names = list(models)
    rng = random.Random(0)
    print("\n| paired (same seed, same item) | seeds | items | part | difference | 95 % interval |")
    print("|---|---|---|---|---|---|")
    for i, x in enumerate(names):
        for y in names[:i]:
            seeds = sorted(set(data[x]) & set(data[y]))
            for part in (None, *PARTS):
                keys = {s: sorted(k for k in set(data[x][s]) & set(data[y][s]) if part is None or data[x][s][k]["part"] == part)
                        for s in seeds}
                n = sum(len(v) for v in keys.values())
                if not n:
                    continue
                diff = lambda pick: sum(data[x][s][k]["pass"] - data[y][s][k]["pass"] for s, ks in pick.items() for k in ks) / n  # noqa: E731
                d0 = diff(keys)
                draws = sorted(diff({s: rng.choices(ks, k=len(ks)) for s, ks in keys.items()}) for _ in range(BOOT))
                lo, hi = draws[int(0.025 * BOOT)], draws[int(0.975 * BOOT) - 1]
                label = part or "all"
                out["paired"][f"{x}-{y}/{label}"] = {"seeds": seeds, "items": n, "diff": d0, "ci": [lo, hi]}
                print(f"| {x} − {y} | {','.join(map(str, seeds))} | {n} | {label} | {d0:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
