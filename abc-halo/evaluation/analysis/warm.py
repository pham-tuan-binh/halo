#!/usr/bin/env python
"""Before/after tables of the warm-start study from ``rollouts.py`` runs (``run.sh`` layout <out>/eval/<model>/<suite>).

    python abc-halo/baseline-sample/warmstart/analyze.py <out>/eval --suite main --ref base \
        --slice rung --json abc-halo/baseline-sample/warmstart/results/main.json

Metrics are grpo-pilot's (``experiments/grpo-pilot/analyze.py``, imported, so the numbers line up with its
table): pass rate, mean objective, non-zero share, final distance of the best grasp point (cm), valid-cell
rate, each with a 95 % interval that resamples eval rows (a row's samples stay together). Added here: the
share of rows (groups) whose samples' objectives differ (a GRPO group with signal), mean turns used, the
share of episodes the model ended itself with done(), and a paired bootstrap of pass and objective against
``--ref`` on the shared rows. ``--slice`` groups by rung, family, reset_bin or perturbation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

_PILOT = Path(__file__).resolve().parents[2] / "experiments" / "grpo-pilot" / "analyze.py"
_spec = importlib.util.spec_from_file_location("pilot_analyze", _PILOT)
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def _episode(e: dict) -> dict:
    out = pilot._per_episode(e)
    out["turns"] = e.get("turns") or 0
    out["agent_done"] = float(e.get("terminal_reason") == "agent_done")
    out["reset_bin"] = e.get("reset_bin") or "none"
    out["perturbation"] = e.get("perturbation") or "?"
    return out


def _group_var(rows: dict[str, list[dict]]) -> float:
    return float(np.mean([len({round(e["objective"], 6) for e in eps}) > 1 for eps in rows.values()]))


def table(runs: dict[str, Path], ref: str, slice_key: str, rng: random.Random) -> list[dict]:
    data, invalid = {}, {}
    for name, path in runs.items():
        raw = pilot._episodes(path)
        data[name] = [_episode(e) for e in raw if not e.get("invalid")]
        invalid[name] = sum(bool(e.get("invalid")) for e in raw)
    slices = sorted({e[slice_key] for eps in data.values() for e in eps}) + ["all"]
    out = []
    for s in slices:
        for name, eps in data.items():
            sel = [e for e in eps if s == "all" or e[slice_key] == s]
            if not sel:
                continue
            rows = pilot._by_row(sel)
            keys = sorted(rows)
            entry = {
                "run": name,
                "slice": s,
                "episodes": len(sel),
                "rows": len(keys),
                "invalid": invalid[name],
                **{k: float(v) for k, v in pilot._stats(sel).items()},
                "group_var": _group_var(rows),
                "turns": float(np.mean([e["turns"] for e in sel])),
                "agent_done": float(np.mean([e["agent_done"] for e in sel])),
                "ci": pilot._boot(rows, keys, rng),
            }
            if name != ref and ref in data:
                base_rows = pilot._by_row([e for e in data[ref] if s == "all" or e[slice_key] == s])
                shared = sorted(set(keys) & set(base_rows))
                if shared:
                    entry["vs_ref"] = pilot._paired(base_rows, rows, shared, rng)
            out.append(entry)
    return out


def render(rows: list[dict], ref: str) -> str:
    def ci(e: dict, k: str, fmt: str = "{:.3f}") -> str:
        lo, hi = e["ci"][k]
        return f"{fmt.format(e[k])} [{fmt.format(lo)}, {fmt.format(hi)}]"

    lines = [
        f"| model | slice | episodes | pass [95 %] | objective [95 %] | non-zero | groups with variance | "
        f"final dist cm [95 %] | valid-cell | turns | done() | Δpass vs {ref} [95 %] |",
        "|---" * 12 + "|",
    ]
    for e in rows:
        d = e.get("vs_ref")
        dpass = f"{d['pass']['delta']:+.3f} [{d['pass']['ci'][0]:+.3f}, {d['pass']['ci'][1]:+.3f}]" if d else "-"
        lines.append(
            f"| {e['run']} | {e['slice']} | {e['episodes']} | {ci(e, 'pass')} | {ci(e, 'objective')} | "
            f"{e['nonzero']:.2f} | {e['group_var']:.2f} | {ci(e, 'dist_mean_cm', '{:.1f}')} | "
            f"{e['valid_cell_rate']:.2f} | {e['turns']:.1f} | {e['agent_done']:.2f} | {dpass} |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("eval_root", type=Path, help="<out>/eval: one directory per model")
    p.add_argument("--suite", default="main")
    p.add_argument("--ref", default="base")
    p.add_argument("--models", nargs="*", default=None, help="model directories in table order")
    p.add_argument("--slice", default="rung", choices=["rung", "family", "reset_bin", "perturbation"])
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    names = args.models or sorted(
        (d.name for d in args.eval_root.iterdir() if (d / args.suite / "episodes.jsonl").exists()),
        key=lambda n: (n != "base", int(n[4:]) if n.startswith("step") else 0),
    )
    runs = {n: args.eval_root / n / args.suite for n in names if (args.eval_root / n / args.suite).exists()}
    rows = table(runs, args.ref, args.slice, random.Random(0))
    print(render(rows, args.ref))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
