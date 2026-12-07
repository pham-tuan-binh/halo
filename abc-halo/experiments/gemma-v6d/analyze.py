#!/usr/bin/env python
"""v6d against v6c and w1 (step 2678), paired on the fixed eval rows, plus the assert-concern metrics.

    python3 abc-halo/experiments/gemma-v6d/analyze.py --v6d-step 2673 [--json out.json] > results/analysis.md

Pass tables reuse ``../gemma-v6c/compare.py``'s run layout, records and row bootstrap. The extra metrics, per adapter,
deployment cap 20 (and cap 7), from each suite's trajectory files (the episodes the runner kept turn by turn):
- share of assistant turns whose cell result reports an ``AssertionError``;
- what the next turn does: same code again, code changed, done() called, or no next turn (the episode ended);
- full-task episodes that ran out all 20 turns; false success claims (a done() that does not admit failure, final
  state fails) and bare ``done('Holding …')`` stops;
- settled pass and false done() claims per task.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("cmp", Path(__file__).resolve().parents[1] / "gemma-v6c" / "compare.py")
cmp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cmp)
R = cmp.R
SUITES = cmp.SUITES
BOOT = 2000
NAMES = ("w1", "v6c", "v6d")
PAIRS = (("v6d", "v6c"), ("v6d", "w1"))
_CODE = re.compile(r"```(?:python)?\n(.*?)```", re.S)
_DONE = re.compile(r"\bdone\(")


def runs(v6d_step: int, v6c_step: int) -> dict:
    rr = cmp.runs(v6c_step)
    d = R / "gemma-v6d/abc-gv6d/eval"
    return {"w1": rr["w1"], "v6c": rr["v6c"],
            "v6d": {"std": {s: d / f"step{v6d_step}" / s for s in SUITES},
                    "dep7": {s: d / f"step{v6d_step}-deploy7" / s for s in SUITES},
                    "dep20": {s: d / f"step{v6d_step}-deploy20" / s for s in SUITES}}}


def compare(data: dict, metric, rng: random.Random, order=NAMES, pairs=PAIRS) -> dict:
    """Each adapter's value and interval, and the paired differences ``pairs``, over the keys all adapters share."""
    names = [n for n in order if data.get(n)]
    keys = sorted(set.intersection(*(set(data[n]) for n in names))) if names else []
    if not keys:
        return {}
    flat = {n: metric([r for k in keys for r in data[n][k]]) for n in names}
    draws = {n: [] for n in names}
    diffs = {f"{a}-{b}": [] for a, b in pairs if a in names and b in names}
    for _ in range(BOOT):
        pick = rng.choices(keys, k=len(keys))
        vals = {n: metric([r for k in pick for r in data[n][k]]) for n in names}
        for n in names:
            draws[n].append(vals[n])
        for a, b in pairs:
            if f"{a}-{b}" in diffs:
                diffs[f"{a}-{b}"].append(vals[a] - vals[b])
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    return {"keys": len(keys), "value": flat, "ci": {n: ci(draws[n]) for n in names},
            "diff": {k: {"delta": flat[k.split("-")[0]] - flat[k.split("-")[1]], "ci": ci(v)} for k, v in diffs.items()}}


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content if isinstance(p, dict))


def trajectories(path: Path) -> list[dict]:
    f = path / "trajectories.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def assert_turns(trs: list[dict]) -> dict:
    """AssertionError turns and the turn after each one."""
    turns = asserts = 0
    after = Counter()
    for t in trs:
        msgs = t["messages"]
        acts = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        for j, i in enumerate(acts):
            turns += 1
            res = _text(msgs[i + 1]["content"]) if i + 1 < len(msgs) and msgs[i + 1]["role"] != "assistant" else ""
            if "AssertionError" not in res:
                continue
            asserts += 1
            if j + 1 >= len(acts):
                after["episode ended"] += 1
                continue
            nxt = _text(msgs[acts[j + 1]]["content"])
            code_now = "\n".join(_CODE.findall(_text(msgs[i]["content"]))).strip()
            code_next = "\n".join(_CODE.findall(nxt)).strip()
            if _DONE.search(code_next):
                after["calls done()"] += 1
            elif code_next == code_now:
                after["same cell again"] += 1
            elif "assert" in code_next:
                after["changed cell, still asserts"] += 1
            else:
                after["changed cell, no assert"] += 1
    return {"trajectories": len(trs), "turns": turns, "assert_error_turns": asserts,
            "share": asserts / turns if turns else float("nan"), "next_turn": dict(after)}


def report(rr: dict, judged: dict, names=NAMES, pairs=PAIRS) -> dict:
    """Print the paired tables for adapters ``names`` (runs ``rr``; judged roots ``judged``, cap-20 contract) and
    return them as a dict."""
    rng = random.Random(0)
    out, rows = {}, []
    modes = (("dep20", "cap 20 deploy"), ("dep7", "cap 7 deploy"), ("std", "cap 7 standard"))
    diff_keys = [f"{a}-{b}" for a, b in pairs]

    def add(label, res, unit):
        out[label] = res
        f = lambda n: (f"{res['value'][n]:.3f} [{res['ci'][n][0]:.3f}, {res['ci'][n][1]:.3f}]"  # noqa: E731
                       if res and n in res["value"] else "-")
        d = lambda k: (f"{res['diff'][k]['delta']:+.3f} [{res['diff'][k]['ci'][0]:+.3f}, {res['diff'][k]['ci'][1]:+.3f}]"  # noqa: E731
                       if res and k in res["diff"] else "-")
        rows.append(f"| {label} | {res.get('keys', '-') if res else '-'} {unit} | " + " | ".join(f(n) for n in names)
                    + " | " + " | ".join(d(k) for k in diff_keys) + " |")

    def cmp_(data, metric):
        return compare(data, metric, rng, names, pairs)

    for s_ in SUITES:
        for mode, ml in modes:
            add(f"{cmp.SUITE_NAME[s_]}: final pass, {ml}", cmp_({n: cmp.by_row(cmp.episodes(rr[n][mode][s_]))
                                                                for n in names}, cmp.m_pass), "rows")
        for mode, ml in modes[:2]:
            add(f"{cmp.SUITE_NAME[s_]}: claim precision, {ml}", cmp_({n: cmp.by_row(cmp.episodes(rr[n][mode][s_]))
                                                                     for n in names}, cmp.m_claim), "rows")
    items = {n: cmp.judged_items(p) for n, p in judged.items() if p.exists()}
    for label, part in (("judged eval (cap-20 contract), all 200 items", None),
                        ("judged eval (cap-20 contract), held-out items", "fresh-heldout")):
        add(label, cmp_({n: {k: [v] for k, v in its.items() if part is None or v["part"] == part}
                         for n, its in items.items()}, cmp.m_pass), "items")
    tasks = sorted({e["task"] for s_ in SUITES for e in cmp.episodes(rr["w1"]["std"][s_])})
    print("| metric | paired on | " + " | ".join(names) + " | " + " | ".join(k.replace("-", " − ") for k in diff_keys) + " |")
    print("|---|---|" + "---|" * (len(names) + len(diff_keys)))
    print("\n".join(rows))

    print("\n| deploy cap 20, by task | adapter | episodes | settled pass | done() claims | false claims | "
          "bare done('Holding …') | ran all 20 turns |")
    print("|---|---|---|---|---|---|---|---|")
    by_task = {}
    for task in tasks:
        for n in names:
            eps = [e for s_ in SUITES for e in cmp.episodes(rr[n]["dep20"][s_]) if e["task"] == task and not e.get("invalid")]
            if not eps:
                continue
            recs = [cmp.dt._record(e) for e in eps]
            hold = sum((e.get("done_message") or "").lstrip().startswith("Holding") for e in eps)
            row = {"episodes": len(eps), "pass": sum(r["pass"] for r in recs) / len(eps),
                   "claims": int(sum(r["claim"] for r in recs)),
                   "false_claims": int(sum(r["claim"] and not r["pass"] for r in recs)), "holding": hold,
                   "ran_20": sum(e.get("terminal_reason") == "turn_budget" for e in eps)}
            by_task[f"{task}/{n}"] = row
            print(f"| {task} | {n} | {row['episodes']} | {row['pass']:.3f} | {row['claims']} | {row['false_claims']} | "
                  f"{row['holding']} | {row['ran_20']} |")
    out["by_task_cap20"] = by_task

    print("\n| AssertionError turns (trajectory files) | adapter | trajectories | assistant turns | AssertionError turns "
          "(share) | the next turn |")
    print("|---|---|---|---|---|---|")
    asserts = {}
    for mode, ml in modes[:2]:
        for n in names:
            trs = [t for s_ in SUITES for t in trajectories(rr[n][mode][s_])]
            if not trs:
                continue
            r = assert_turns(trs)
            asserts[f"{mode}/{n}"] = r
            nxt = ", ".join(f"{k} {v}" for k, v in sorted(r["next_turn"].items(), key=lambda x: -x[1])) or "-"
            print(f"| {ml} | {n} | {r['trajectories']} | {r['turns']} | {r['assert_error_turns']} ({r['share']:.3f}) | {nxt} |")
    out["assert_errors"] = asserts
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--v6d-step", type=int, required=True)
    p.add_argument("--v6c-step", type=int, default=2675)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    # Judged eval, seed 1, 200 items, on the cap-20 default contract (configs/signal-v3-cap20.yaml). v6c was judged
    # only on the pilot contract, so it has no entry here.
    judged = {"w1": R / "gemma-v6c/judged-cap20/judged/step2678-merged",
              "v6d": R / f"gemma-v6d/abc-gv6d/judged/step{a.v6d_step}-merged"}
    out = report(runs(a.v6d_step, a.v6c_step), judged)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
