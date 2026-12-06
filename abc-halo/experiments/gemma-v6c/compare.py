#!/usr/bin/env python
"""One table, three Gemma adapters (w1 = first run step 2678, v6 = step 2644, v6c), paired on the same rows/items.

    python3 abc-halo/experiments/gemma-v6c/compare.py --v6c-step 2675 [--json out.json] > results/compare.md

Metrics (each adapter's value with a 95 % interval, and paired differences v6c − w1, v6c − v6, v6 − w1, from 2,000
resamples of eval rows / judged items; a row's 8 samples stay together):
- standard pass (detector on, cap 7) per suite: reach (100 rows), touch + grasp_lift (32), full tasks (42);
- deployment mode, silent cap 20: final pass per suite, and success-claim precision (of done() stops whose message
  does not admit failure, the share whose final state passes; deploy_table.py's definition);
- full-task pass by family, standard and deployment cap 20;
- judged eval (run.py judged-eval --seed 1, 200 items, 1 sample each): all items, and the held-out part.
Episode files come from pull.sh's copies under abc-halo/runs/; judged per-item outcomes from each run's
results/model/g*/<part>/results.json (also written compactly to --items-out).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

import numpy as np

R = Path("abc-halo/runs")
_spec = importlib.util.spec_from_file_location("deploy_table", Path(__file__).resolve().parents[1] / "gemma-warm" / "deploy_table.py")
dt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dt)
BOOT = 2000
SUITES = ("main", "rungs2", "full")
SUITE_NAME = {"main": "reach", "rungs2": "touch + grasp_lift", "full": "full tasks"}


def runs(v6c_step: int) -> dict:
    w1, v6, v6c = R / "gemma-warm/abc-smoke27/eval", R / "gemma-v6/abc-gv6/eval", R / "gemma-v6c/abc-gv6c/eval"
    return {
        "w1": {"std": {s: w1 / "step2678" / s for s in SUITES},
               "dep7": {s: w1 / "step2678-deploy7" / s for s in SUITES},
               "dep20": {"main": w1 / "step2678-deploy20/main", "rungs2": w1 / "step2678-deploy20/rungs2",
                         "full": w1 / "step2678-deploy20b/full"}},
        "v6": {"std": {s: v6 / "step2644" / s for s in SUITES}, "dep7": {s: v6 / "step2644-deploy7" / s for s in SUITES},
               "dep20": {s: v6 / "step2644-deploy20" / s for s in SUITES}},
        # v6c's full-task deployment runs were redone on two one-GPU VMs after a preemption (abc-gv6c-a / -b).
        "v6c": {"std": {s: v6c / f"step{v6c_step}" / s for s in SUITES},
                "dep7": {**{s: v6c / f"step{v6c_step}-deploy7" / s for s in SUITES},
                         "full": R / f"gemma-v6c/abc-gv6c-b/eval/step{v6c_step}-deploy7/full"},
                "dep20": {**{s: v6c / f"step{v6c_step}-deploy20" / s for s in SUITES},
                          "full": R / f"gemma-v6c/abc-gv6c-a/eval/step{v6c_step}-deploy20/full"}},
    }


def episodes(path: Path) -> list[dict]:
    f = path / "episodes.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def by_row(eps: list[dict], family: str | None = None) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for e in eps:
        if e.get("invalid"):
            continue
        if family and e["task"].split(".")[0] != family:
            continue
        out.setdefault(e["group"], []).append(dt._record(e))
    return out


def m_pass(recs):
    return sum(r["pass"] for r in recs) / len(recs) if recs else float("nan")


def m_claim(recs):
    c = sum(r["claim"] for r in recs)
    return sum(r["claim_and_pass"] for r in recs) / c if c else float("nan")


def compare(data: dict[str, dict], metric, rng: random.Random) -> dict:
    """data: adapter -> {key: [records]}; paired over keys all adapters share."""
    names = [n for n in ("w1", "v6", "v6c") if n in data and data[n]]
    keys = sorted(set.intersection(*(set(data[n]) for n in names))) if names else []
    if not keys:
        return {}
    flat = {n: metric([r for k in keys for r in data[n][k]]) for n in names}
    draws = {n: [] for n in names}
    pairs = [("v6c", "w1"), ("v6c", "v6"), ("v6", "w1")]
    diffs = {f"{a}-{b}": [] for a, b in pairs if a in names and b in names}
    for _ in range(BOOT):
        pick = rng.choices(keys, k=len(keys))
        vals = {n: metric([r for k in pick for r in data[n][k]]) for n in names}
        for n in names:
            draws[n].append(vals[n])
        for a, b in pairs:
            if a in names and b in names:
                diffs[f"{a}-{b}"].append(vals[a] - vals[b])
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    return {"keys": len(keys), "value": flat, "ci": {n: ci(draws[n]) for n in names},
            "diff": {k: {"delta": flat[k.split("-")[0]] - flat[k.split("-")[1]], "ci": ci(v)} for k, v in diffs.items()}}


def judged_items(root: Path) -> dict[str, dict]:
    """Per-item outcomes of one judged run: {part/id: {"pass": .., "reward": ..}}."""
    out = {}
    for f in sorted(root.glob("results/model/g*/*/results.json")):
        part = f.parent.name
        for item in json.load(open(f)):
            s = item["samples"][0] if item.get("samples") else {}
            out[f"{part}/{item['id']}"] = {"pass": float(bool(s.get("success"))), "reward": float(s.get("reward") or 0.0),
                                           "part": part}
    return out


def fmt(res: dict, name: str, pct: bool = False) -> str:
    if not res or name not in res["value"]:
        return "-"
    v, (lo, hi) = res["value"][name], res["ci"][name]
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def fmtd(res: dict, key: str) -> str:
    if not res or key not in res["diff"]:
        return "-"
    d = res["diff"][key]
    return f"{d['delta']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--v6c-step", type=int, required=True)
    p.add_argument("--json", type=Path)
    p.add_argument("--items-out", type=Path, help="compact per-item judged outcomes (jsonl)")
    a = p.parse_args()
    rng = random.Random(0)
    rr = runs(a.v6c_step)
    rows, out = [], {}

    def add(label, res, n_label):
        out[label] = res
        rows.append(f"| {label} | {res.get('keys', '-') if res else '-'} {n_label} | {fmt(res, 'w1')} | {fmt(res, 'v6')} | "
                    f"{fmt(res, 'v6c')} | {fmtd(res, 'v6c-w1')} | {fmtd(res, 'v6c-v6')} | {fmtd(res, 'v6-w1')} |")

    modes = (("dep20", "cap 20 deploy"), ("dep7", "cap 7 deploy"), ("std", "cap 7 standard"))
    for s_ in SUITES:   # headline first within each group: deployment cap 20, then cap 7 deploy, then standard
        for mode, mlabel in modes:
            data = {n: by_row(episodes(rr[n][mode][s_])) for n in rr}
            add(f"{SUITE_NAME[s_]}: final pass, {mlabel}", compare(data, m_pass, rng), "rows")
        for mode, mlabel in modes[:2]:
            data = {n: by_row(episodes(rr[n][mode][s_])) for n in rr}
            add(f"{SUITE_NAME[s_]}: claim precision, {mlabel}", compare(data, m_claim, rng), "rows")
    fams = sorted({e["task"].split(".")[0] for e in episodes(rr["w1"]["std"]["full"])})
    for fam in fams:
        for mode, mlabel in modes:
            data = {n: by_row(episodes(rr[n][mode]["full"]), fam) for n in rr}
            add(f"full {fam}: pass, {mlabel}", compare(data, m_pass, rng), "rows")
    judged_roots = {"w1": R / "gemma-v6c/judged-w1/judged/step2678-merged",
                    "v6": R / "gemma-v6c/judged-v6/judged/step2644-merged",
                    "v6c": R / f"gemma-v6c/abc-gv6c-b/judged/step{a.v6c_step}-merged"}
    items = {n: judged_items(p) for n, p in judged_roots.items() if p.exists()}
    if a.items_out:
        with open(a.items_out, "w") as f:
            for n, its in items.items():
                for k, v in sorted(its.items()):
                    f.write(json.dumps({"adapter": n, "item": k, **v}) + "\n")
    for label, part in (("judged eval (pilot contract), all 200 items", None), ("judged eval (pilot contract), held-out items", "fresh-heldout")):
        data = {n: {k: [v] for k, v in its.items() if part is None or v["part"] == part} for n, its in items.items()}
        add(label, compare(data, m_pass, rng), "items")
    print("| metric | paired on | w1 (step 2678) | v6 (step 2644) | v6c | v6c − w1 | v6c − v6 | v6 − w1 |")
    print("|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    # Full tasks at cap 20 per family: when passing episodes finished, and how many ran out all 20 turns.
    print("\n| full task, deploy cap 20 | adapter | episodes | passes | turns of passing episodes (sorted) | ran all 20 turns |")
    print("|---|---|---|---|---|---|")
    extra = {}
    for fam in fams:
        for n in rr:
            eps = [e for e in episodes(rr[n]["dep20"]["full"]) if e["task"].split(".")[0] == fam and not e.get("invalid")]
            if not eps:
                continue
            turns = sorted(e["turns"] for e in eps if e["success"])
            capped = sum(e.get("terminal_reason") == "turn_budget" for e in eps)
            extra[f"{fam}/{n}"] = {"episodes": len(eps), "passes": len(turns), "pass_turns": turns, "ran_20": capped}
            print(f"| {fam} | {n} | {len(eps)} | {len(turns)} | {turns if turns else '-'} | {capped} |")
    # Longest prompt and context cuts at cap 20.
    print("\n| deploy cap 20 | adapter | longest prompt (tokens) | generation errors | episodes ended by a context error |")
    print("|---|---|---|---|---|")
    for n in rr:
        eps = [e for s_ in SUITES for e in episodes(rr[n]["dep20"][s_])]
        if not eps:
            continue
        longest = max((u.get("prompt_tokens") or 0 for e in eps for u in (e.get("usage") or [])), default=0)
        errs = [str(e.get("generation_error")) for e in eps if e.get("generation_error")]
        ctx = sum(("context" in x.lower() or "max_model_len" in x.lower() or "maximum" in x.lower()) for x in errs)
        extra[f"prompt/{n}"] = {"longest_prompt": longest, "generation_errors": len(errs), "context_errors": ctx,
                                "episodes": len(eps)}
        print(f"| cap 20 | {n} | {longest} | {len(errs)} of {len(eps)} | {ctx} |")
    out["full_family_cap20"] = extra
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
