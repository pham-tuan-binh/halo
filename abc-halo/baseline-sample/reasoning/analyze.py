#!/usr/bin/env python
"""Reasoning OFF vs ON tables: closed loop (rollouts.py runs) and percept's check-turn probe, per model.

    python abc-halo/baseline-sample/reasoning/analyze.py --json abc-halo/baseline-sample/reasoning/results/tables.json

Runs: ``abc-halo/runs/reasoning/eval/<model>-<off|on>/<suite>`` (pull.sh links each VM's runs there). Closed-loop metrics
and their row bootstrap are warmstart/analyze.py's (grpo-pilot's): pass, objective, final distance, valid-cell rate,
turns, and the paired ON − OFF difference on the same rows (a row's samples stay together). Added here: the share of
episodes that call ``done()``, stop precision (the share of those that succeed), completion and prompt tokens per
episode, wall seconds per episode, the share of turns cut at the token cap, and reasoning tokens (count_tokens.py's
files, the model's own tokenizer). Probe: percept/score.py's ``probe.json`` (rank correlation of |offset|, share within
60° of the true direction, median error, per variant) plus each reply file's cut share.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ABC = _HERE.parents[1]
_spec = importlib.util.spec_from_file_location("warm_analyze", _HERE.parent / "warmstart" / "analyze.py")
warm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(warm)
pilot = warm.pilot
RUNS = _ABC / "runs" / "reasoning"


def _extra(path: Path) -> dict[str, float | int | None]:
    eps = [e for e in pilot._episodes(path) if not e.get("invalid")]
    turns = [u for e in eps for u in e.get("usage") or []]
    done = [e for e in eps if e.get("done_called")]
    return {
        "episodes_valid": len(eps),
        "done_rate": float(np.mean([bool(e.get("done_called")) for e in eps])) if eps else None,
        "stop_precision": float(np.mean([bool(e.get("success")) for e in done])) if done else None,
        "done_episodes": len(done),
        "completion_tokens_per_episode": float(np.mean([sum(u["completion_tokens"] for u in e.get("usage") or [])
                                                        for e in eps])) if eps else None,
        "prompt_tokens_per_episode": float(np.mean([sum(u["prompt_tokens"] for u in e.get("usage") or [])
                                                    for e in eps])) if eps else None,
        "completion_tokens_per_turn": float(np.mean([u["completion_tokens"] for u in turns])) if turns else None,
        "turn_cut_share": float(np.mean([u.get("finish_reason") == "length" for u in turns])) if turns else None,
        "wall_s_per_episode_mean": float(np.mean([e["wall_s"] for e in eps])) if eps else None,
        "wall_s_per_episode_median": float(np.median([e["wall_s"] for e in eps])) if eps else None,
        "episodes_with_reasoning": sum(bool(e.get("reasoning")) for e in eps),
    }


def _tokens(runs_dir: Path) -> dict[str, dict]:
    """count_tokens.py output by episodes / replies file name relative to the run tree."""
    out: dict[str, dict] = {}
    for f in runs_dir.glob("*/tokens-*.json"):
        d = json.loads(f.read_text())
        for kind in ("episodes", "replies"):
            for path, stats in d.get(kind, {}).items():
                key = "/".join(Path(path).parts[-3:]) if kind == "episodes" else Path(path).name
                out[key] = stats
    return out


def closed_loop(rng: random.Random, toks: dict) -> dict:
    out = {}
    models = sorted({d.name.rsplit("-", 1)[0] for d in (RUNS / "eval").glob("*-o*")})
    for model in models:
        for suite in ("main", "rungs2"):
            runs = {f"{model}-{m}": RUNS / "eval" / f"{model}-{m}" / suite for m in ("off", "on")}
            runs = {k: v for k, v in runs.items() if (v / "episodes.jsonl").exists()}
            if not runs:
                continue
            rows = warm.table(runs, f"{model}-off", "rung", random.Random(rng.random()))
            for e in rows:
                if e["slice"] == "all":
                    e.update(_extra(runs[e["run"]]))
                    e["reasoning_tokens"] = toks.get(f"{e['run']}/{suite}/episodes.jsonl")
            out[f"{model}/{suite}"] = rows
            print(f"\n## {model} {suite}\n")
            print(warm.render(rows, f"{model}-off"))
    return out


def probe() -> dict:
    out = {}
    for f in sorted(RUNS.glob("*/probe/probe.json")):
        d = json.loads(f.read_text())
        cut = {}
        for r in sorted(f.parent.glob("replies-*-o*.jsonl")):
            recs = [json.loads(x) for x in r.read_text().splitlines()]
            cut[r.stem.removeprefix("replies-")] = {
                "n": len(recs),
                "cut_share": float(np.mean([x.get("finish_reason") == "length" for x in recs])) if recs else None,
                "errors": sum(bool(x.get("error")) for x in recs),
            }
        out[f.parent.parent.name] = {"offset": d["offset"], "implied": d.get("implied"), "swap": d.get("swap"),
                                     "replies": cut}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    toks = _tokens(RUNS)
    res = {"closed_loop": closed_loop(random.Random(0), toks), "probe": probe(), "tokens": toks}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
