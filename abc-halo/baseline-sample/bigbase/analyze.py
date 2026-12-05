#!/usr/bin/env python
"""Tables of the bigger-base-model study: every model's suites beside base Qwen3.5-9B and the best SFT adapter.

    python abc-halo/baseline-sample/bigbase/analyze.py --json abc-halo/baseline-sample/bigbase/results/tables.json

Runs: ``abc-halo/runs/bigbase/eval/<key>/<suite>`` (this study, pulled from the VMs) and the warm-start study's
episode files on this host as references: base Qwen3.5-9B (``vm/eval/base``, its full suite ``vm-mix/eval/base``)
and arm (b), teacher-v3 true readings, checkpoint 726 (``warmstart-v3-true/eval/step726``). Metrics and their row
bootstrap are warmstart/analyze.py's (grpo-pilot's): pass, objective, valid-cell rate, final distance (cm); added
here: median final distance, completion and prompt tokens per turn, and paired differences of pass and objective
against both references on shared rows. Track and trainability come from ``candidates.json``.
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

WS = _ABC / "runs" / "warmstart"
REFS = {
    "qwen35-9b-ref": {"main": WS / "vm/eval/base/main", "rungs2": WS / "vm/eval/base/rungs2",
                      "full": WS / "vm-mix/eval/base/full"},
    "sft-armb-726": {"main": WS / "warmstart-v3-true/eval/step726/main",
                     "rungs2": WS / "warmstart-v3-true/eval/step726/rungs2"},
}
HUB = {
    "qwen35-9b-ref": "Qwen/Qwen3.5-9B", "qwen35-9b": "Qwen/Qwen3.5-9B", "sft-armb-726": "Qwen/Qwen3.5-9B",
    "gemma4-26b": "google/gemma-4-26B-A4B-it", "qwen38-27b": "Qwen/Qwen3.8-27B",
    "qwen36-35b": "Qwen/Qwen3.6-35B-A3B", "qwen36-35b-fp8": "Qwen/Qwen3.6-35B-A3B",
    "inkling2-mini": "thinkingmachines/Inkling-2-Mini", "inkling2-small": "thinkingmachines/Inkling-2-Small",
    "flash-next": "Qwen/Qwen3.8-Flash-Next", "flash-next-fp8": "Qwen/Qwen3.8-Flash-Next",
}
ORDER = ["qwen35-9b-ref", "sft-armb-726", "qwen35-9b", "gemma4-26b", "qwen38-27b", "qwen36-35b", "qwen36-35b-fp8",
         "inkling2-mini", "flash-next", "flash-next-fp8", "inkling2-small"]
SLICE = {"main": "rung", "rungs2": "rung", "full": "family", "main-c3": "rung"}


def _tokens(path: Path) -> dict[str, float]:
    turns = [u for e in pilot._episodes(path) if not e.get("invalid") for u in e.get("usage") or []]
    if not turns:
        return {}
    return {
        "completion_tokens_per_turn": float(np.mean([u["completion_tokens"] for u in turns])),
        "prompt_tokens_per_turn": float(np.mean([u["prompt_tokens"] for u in turns])),
        "turn_cutoff_share": float(np.mean([u.get("finish_reason") == "length" for u in turns])),
        "latency_s_per_turn": float(np.median([u["latency_s"] for u in turns])),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", type=Path, default=_ABC / "runs" / "bigbase" / "eval")
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    cands = {c["hub_id"]: c for c in json.loads((_HERE.parent / "candidates.json").read_text())}
    out: dict = {"models": {}, "suites": {}}
    for suite in ("main", "rungs2", "full", "main-c3"):
        runs = {k: v[suite] for k, v in REFS.items() if suite in v and (v[suite] / "episodes.jsonl").exists()}
        if args.runs.exists():
            for d in args.runs.iterdir():
                if (d / suite / "episodes.jsonl").exists():
                    runs[d.name] = d / suite
        runs = {k: runs[k] for k in sorted(runs, key=lambda k: ORDER.index(k) if k in ORDER else 99)}
        rows = warm.table(runs, "qwen35-9b-ref", SLICE[suite], random.Random(0))
        rng = random.Random(1)
        for e in rows:
            if e["slice"] != "all":
                continue
            e.update(_tokens(runs[e["run"]]))
            mine = pilot._by_row([warm._episode(x) for x in pilot._episodes(runs[e["run"]]) if not x.get("invalid")])
            if "sft-armb-726" in runs and e["run"] != "sft-armb-726":
                ref = pilot._by_row([warm._episode(x) for x in pilot._episodes(runs["sft-armb-726"])
                                     if not x.get("invalid")])
                shared = sorted(set(mine) & set(ref))
                e["vs_sft"] = pilot._paired(ref, mine, shared, rng) if shared else None
            v2 = runs[e["run"]].parent / "main"
            if suite == "main-c3" and (v2 / "episodes.jsonl").exists():
                ref = pilot._by_row([warm._episode(x) for x in pilot._episodes(v2) if not x.get("invalid")])
                shared = sorted(set(mine) & set(ref))
                e["vs_own_v2"] = pilot._paired(ref, mine, shared, rng) if shared else None
        out["suites"][suite] = rows
        print(f"\n## {suite}\n")
        print(warm.render(rows, "qwen35-9b-ref"))
    for k in ORDER:
        c = cands.get(HUB.get(k, ""), {})
        out["models"][k] = {"hub_id": HUB.get(k), "track": c.get("track"), "trainable_2xH100": c.get("verdict_2xH100"),
                            "env_grpo": c.get("env_grpo")}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
