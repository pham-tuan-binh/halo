#!/usr/bin/env python
"""Reasoning on vs off for one model on the judged eval: per-turn behaviour from the runs' own episode records.

    python3 abc-halo/experiments/one/think_report.py off=<run>[,<run>...] on8192=<run>,... [on1536=<run>] [--read 5]

Each <run> is a `run.py judged-eval --out` folder; runs of one arm are listed in seed order and are paired with the
other arms' runs of the same seed (same items). Per arm: episodes, turns per episode (`stats.generations`),
completion tokens per turn (`stats.completion_tokens` / generations, thinking included), answer tokens per turn (the
visible content counted with Gemma's tokenizer), thinking tokens per turn (the difference), episodes with a
length-capped turn (`stats.length_capped`), turns with no complete ```python cell, turns whose plan states image
coordinates "(x, y)", and wall time per run. `--read N` prints N episodes each way where the arms disagree.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path

CELL = re.compile(r"```python\n.*?```", re.S)
COORD = re.compile(r"\(\s*\d{1,4}(?:\.\d+)?\s*,\s*\d{1,4}(?:\.\d+)?\s*\)")


def episodes(run: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(run.glob("results/model/g*/*/results.json")):
        for it in json.load(open(f)):
            s = it["samples"][0]
            msgs = s["trajectory"]["messages"]
            out[f"{f.parent.name}/{it['id']}"] = {
                "part": f.parent.name, "pass": bool(s.get("success")), "stats": s.get("stats") or {},
                "turns": [m["content"] if isinstance(m["content"], str) else "" for m in msgs if m["role"] == "assistant"],
            }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("arms", nargs="+")
    p.add_argument("--read", type=int, default=0)
    p.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    p.add_argument("--revision", default="4d7ae4984b7db7de8f8457170b3f1a419ee76d52")
    a = p.parse_args()
    from transformers import AutoTokenizer  # noqa: PLC0415  only for counting answer tokens
    tok = AutoTokenizer.from_pretrained(a.tokenizer, revision=a.revision)
    arms = {x.split("=", 1)[0]: [Path(r) for r in x.split("=", 1)[1].split(",")] for x in a.arms}
    print("| arm | runs | episodes | success | turns / episode | completion tokens / turn | answer tokens / turn | "
          "thinking tokens / turn | episodes with a length-capped turn | turns with no complete cell | "
          "turns whose plan states (x, y) | wall s per run |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    data = {}
    for name, runs in arms.items():
        eps = [episodes(r) for r in runs]
        data[name] = eps
        allep = [e for d in eps for e in d.values()]
        turns = sum(e["stats"].get("generations", len(e["turns"])) for e in allep)
        comp = sum(e["stats"].get("completion_tokens", 0) for e in allep)
        texts = [t for e in allep for t in e["turns"]]
        ans = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
        nocell = sum(not CELL.search(t) for t in texts)
        coords = sum(bool(COORD.search(t.split("```")[0])) for t in texts)
        capped = sum(bool(e["stats"].get("length_capped")) for e in allep)
        walls = [json.load(open(r / "run.json")).get("wall_s") for r in runs]
        print(f"| {name} | {len(runs)} | {len(allep)} | {sum(e['pass'] for e in allep) / len(allep):.3f} | "
              f"{turns / len(allep):.2f} | {comp / turns:.0f} | {ans / len(texts):.0f} | {(comp - ans) / turns:.0f} | "
              f"{capped} ({capped / len(allep):.3f}) | {nocell} of {len(texts)} ({nocell / len(texts):.3f}) | "
              f"{coords / len(texts):.3f} | {', '.join(f'{w:.0f}' for w in walls)} |")
    if a.read and "off" in data:
        rng = random.Random(0)
        for name in data:
            if name == "off":
                continue
            pairs = [(i, k) for i, (d_on, d_off) in enumerate(zip(data[name], data["off"])) for k in set(d_on) & set(d_off)]
            for want_on, label in ((True, f"{name} passed, off failed"), (False, f"{name} failed, off passed")):
                picks = [(i, k) for i, k in pairs if data[name][i][k]["pass"] == want_on and data["off"][i][k]["pass"] != want_on]
                print(f"\n### {label}: {len(picks)} items")
                for i, k in rng.sample(picks, min(a.read, len(picks))):
                    for arm in (name, "off"):
                        e = data[arm][i][k]
                        print(f"- [{arm}] run {i + 1} {k}: pass={e['pass']} turns={len(e['turns'])}")
                        for j, t in enumerate(e["turns"]):
                            print(f"    {j + 1}: {t.split('```')[0].strip()[:220].replace(chr(10), ' ')}"
                                  f"{'' if CELL.search(t) else '  [NO COMPLETE CELL]'}")


if __name__ == "__main__":
    main()
