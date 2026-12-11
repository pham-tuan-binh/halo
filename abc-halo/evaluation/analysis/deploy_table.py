#!/usr/bin/env python
"""Deployment-mode table: the success check does not end an episode (``end_on_success: false``), only done() or the
silent turn cap does. From the runs ``run.sh`` wrote (TAG=-deploy7 / -deploy20, DEPLOY=1), pulled to this host:

    python3 abc-halo/experiments/gemma-warm/deploy_table.py abc-halo/runs/gemma-warm/eval \
        --runs step2678-deploy7 step2678-deploy20 --standard step2678 --json <out.json>

Per suite and run: final pass (settled success at the end, the warm-start metric), pass at any point (``ever_success``:
the goal state held at some control step), done() rate, stop precision (of the episodes the model ended with done(),
the share whose final state passes; also with done() messages that admit failure left out), reached-then-left (passed
at some point, final state fails), mean turns, how episodes ended. 95 % intervals resample eval rows (a row's samples
together); paired differences on shared rows: the first run against ``--standard``, the second against the first.
``--alias NAME=DIR`` reads a run's suite from another directory (a suite rerun under another tag). Metric helpers are grpo-pilot's,
through ``baseline-sample/warmstart/analyze.py``.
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

_WARM = Path(__file__).resolve().parents[2] / "baseline-sample" / "warmstart" / "analyze.py"
_spec = importlib.util.spec_from_file_location("warm_analyze", _WARM)
warm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(warm)
pilot = warm.pilot
BOOT = 2000
#: A done() message that says the task was not finished; such a stop is not a claim of success.
_ADMITS_FAILURE = re.compile(r"\b(fail|failed|could not|couldn't|unable|not (?:reached|reach|completed|complete|finished|"
                             r"finish|grasped|grasp)|gave up|abort|no luck|did not)\b", re.I)


def _record(e: dict) -> dict:
    final = bool(e["success"])
    if "done_called" in e:
        done, ever = bool(e["done_called"]), bool(e.get("ever_success")) or final
    else:  # a record from before deployment mode: done() is the agent_done ending; ever unknown, final stands in
        done, ever = e.get("terminal_reason") == "agent_done", final
    claim = done and not _ADMITS_FAILURE.search(e.get("done_message") or "")
    return {
        "row": e["group"], "pass": float(final), "ever": float(ever), "done": float(done), "claim": float(claim),
        "done_and_pass": float(done and final), "claim_and_pass": float(claim and final),
        "left": float(ever and not final), "turns": float(e.get("turns") or 0),
        "end": e.get("terminal_reason") or "none",
    }


def _stats(recs: list[dict]) -> dict:
    n = len(recs)
    s = {k: sum(r[k] for r in recs) for k in ("pass", "ever", "done", "claim", "done_and_pass", "claim_and_pass",
                                               "left", "turns")}
    return {
        "pass": s["pass"] / n, "ever": s["ever"] / n, "done_rate": s["done"] / n,
        "stop_precision": s["done_and_pass"] / s["done"] if s["done"] else float("nan"),
        "claim_precision": s["claim_and_pass"] / s["claim"] if s["claim"] else float("nan"),
        "left_share": s["left"] / n, "left_of_ever": s["left"] / s["ever"] if s["ever"] else float("nan"),
        "turns": s["turns"] / n,
    }


def _rows(recs: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in recs:
        out.setdefault(r["row"], []).append(r)
    return out


def _ci(rows: dict, rng: random.Random) -> dict:
    keys = sorted(rows)
    draws: dict[str, list[float]] = {}
    for _ in range(BOOT):
        for k, v in _stats([r for key in rng.choices(keys, k=len(keys)) for r in rows[key]]).items():
            draws.setdefault(k, []).append(v)
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in draws.items()}


def _paired(a: dict, b: dict, rng: random.Random) -> dict:
    keys = sorted(set(a) & set(b))
    diffs: dict[str, list[float]] = {}
    for _ in range(BOOT):
        pick = rng.choices(keys, k=len(keys))
        sa, sb = _stats([r for k in pick for r in a[k]]), _stats([r for k in pick for r in b[k]])
        for k in ("pass", "ever", "done_rate"):
            diffs.setdefault(k, []).append(sb[k] - sa[k])
    sa, sb = _stats([r for k in keys for r in a[k]]), _stats([r for k in keys for r in b[k]])
    return {k: {"delta": sb[k] - sa[k], "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
            for k, v in diffs.items()} | {"rows": len(keys)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("eval_root", type=Path)
    p.add_argument("--runs", nargs=2, required=True, help="two deployment runs; the second is compared to the first")
    p.add_argument("--standard", default=None, help="the same model's standard run (the detector ends episodes)")
    p.add_argument("--suites", nargs="*", default=["main", "rungs2", "full"])
    p.add_argument("--json", type=Path)
    p.add_argument("--alias", nargs="*", default=[], help="RUN/SUITE=DIR: read that suite from DIR instead")
    a = p.parse_args()
    alias = dict(x.split("=", 1) for x in a.alias)
    rng = random.Random(0)
    out, lines = {}, []
    head = ("| suite | run | episodes | final pass [95 %] | pass at any point [95 %] | done() rate | stop precision | "
            "success-claim precision | reached then left (of all / of reached) | mean turns | ended by |")
    lines += [head, "|---" * 11 + "|"]
    for suite in a.suites:
        names = ([a.standard] if a.standard else []) + list(a.runs)
        rows = {}
        for name in names:
            path = Path(alias[f"{name}/{suite}"]) if f"{name}/{suite}" in alias else a.eval_root / name / suite
            if not (path / "episodes.jsonl").exists():
                continue
            eps = [e for e in pilot._episodes(path) if not e.get("invalid")]
            recs = [_record(e) for e in eps]
            rows[name] = _rows(recs)
            st, ci = _stats(recs), _ci(rows[name], rng)
            ends = Counter(r["end"] for r in recs)
            out.setdefault(suite, {})[name] = {"episodes": len(recs), "invalid": sum(bool(e.get("invalid"))
                                               for e in pilot._episodes(path)), **st, "ci": ci, "ended_by": dict(ends)}
            lines.append(
                f"| {suite} | {name} | {len(recs)} | {st['pass']:.3f} [{ci['pass'][0]:.3f}, {ci['pass'][1]:.3f}] | "
                f"{st['ever']:.3f} [{ci['ever'][0]:.3f}, {ci['ever'][1]:.3f}] | {st['done_rate']:.2f} | "
                f"{st['stop_precision']:.2f} | {st['claim_precision']:.2f} | "
                f"{st['left_share']:.2f} / {st['left_of_ever']:.2f} | {st['turns']:.1f} | "
                + ", ".join(f"{k} {v}" for k, v in ends.most_common()) + " |"
            )
        if a.standard in rows and a.runs[0] in rows:
            d = _paired(rows[a.standard], rows[a.runs[0]], rng)
            out[suite]["paired_vs_standard"] = d
            lines.append(
                f"| {suite} | {a.runs[0]} − {a.standard} (paired, {d['rows']} rows) | | "
                f"{d['pass']['delta']:+.3f} [{d['pass']['ci'][0]:+.3f}, {d['pass']['ci'][1]:+.3f}] | | | | | | | |"
            )
        if all(n in rows for n in a.runs):
            d = _paired(rows[a.runs[0]], rows[a.runs[1]], rng)
            out[suite]["paired"] = d
            lines.append(
                f"| {suite} | {a.runs[1]} − {a.runs[0]} (paired, {d['rows']} rows) | | "
                f"{d['pass']['delta']:+.3f} [{d['pass']['ci'][0]:+.3f}, {d['pass']['ci'][1]:+.3f}] | "
                f"{d['ever']['delta']:+.3f} [{d['ever']['ci'][0]:+.3f}, {d['ever']['ci'][1]:+.3f}] | "
                f"{d['done_rate']['delta']:+.2f} | | | | | |"
            )
    print("\n".join(lines))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
