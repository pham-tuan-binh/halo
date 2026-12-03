#!/usr/bin/env python
"""Summarise rollout runs: per condition and task, the numbers GRPO and the recipe questions need.

    python baseline-sample/rollouts/analyze.py runs/q1-4b runs/q1-2b --by model task --json q1/summary.json

A condition is the tuple of ``--by`` fields (default: model, observation, sdk_profile,
perturbation, task). Per condition:

- ``signal``: fraction of groups whose valid episodes have non-zero objective variance
  (at least two valid episodes, max > min). This is the share of groups GRPO learns from
  with ``drop_degenerate_groups: true``.
- ``objective``, ``success``: means over valid episodes; ``nonzero``: share of valid
  episodes with objective > 0. ``invalid``: episodes Halo drops from the baseline.
- ``cells_ok``: ok cells / all cells; ``cells_error``, ``cells_rejected`` likewise;
  ``no_code``: turns without a code block per episode.
- ``tok_out_turn``: completion tokens per turn; ``tok_in_last``: prompt tokens of the
  last turn; ``tok_episode``: last prompt + last completion, the trainer's row length
  (the last prompt already holds every earlier turn); ``tok_out_episode``: all completions;
  ``capped``: share of turns cut at ``max_tokens``.
- ``wall_s``: episode wall time; ``sim_cpu_s``: simulator thread CPU (reset + cells).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

_DEFAULT_BY = ("model", "observation", "sdk_profile", "depth_source", "perturbation", "task")


def load(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        file = path / "episodes.jsonl" if path.is_dir() else path
        for line in file.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                family, _, rung = e["task"].partition(".")
                rows.append({**e, "_run": str(path), "family": family, "rung": rung or "full"})
    return rows


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 2)


def summarise(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [e for e in episodes if not e.get("invalid") and e.get("objective") is not None]
    groups: dict[tuple, list[float]] = defaultdict(list)
    for e in valid:
        groups[(e["_run"], e["group"])].append(float(e["objective"]))
    scored = [v for v in groups.values() if len(v) >= 2]
    cells: dict[str, int] = defaultdict(int)
    for e in valid:
        for status, n in (e.get("cells") or {}).items():
            cells[status] += n
    total_cells = sum(cells.values()) or 1
    turns = [u for e in valid for u in e.get("usage") or []]
    last_in = [e["usage"][-1]["prompt_tokens"] for e in valid if e.get("usage")]
    out_ep = [sum(u["completion_tokens"] for u in e["usage"]) for e in valid if e.get("usage")]
    last_out = [e["usage"][-1]["completion_tokens"] for e in valid if e.get("usage")]
    sim_cpu = [
        (e["sim"].get("reset_cpu_s", 0) + e["sim"].get("step_cpu_s", 0))
        for e in valid
        if e.get("sim")
    ]
    return {
        "episodes": len(episodes),
        "valid": len(valid),
        "invalid": len(episodes) - len(valid),
        "groups": len(scored),
        "signal": _mean([float(max(v) > min(v)) for v in scored]),
        "objective": _mean([float(e["objective"]) for e in valid]),
        "success": _mean([float(bool(e["success"])) for e in valid]),
        "nonzero": _mean([float(e["objective"] > 0) for e in valid]),
        "max_objective": max((float(e["objective"]) for e in valid), default=None),
        "turns": _mean([float(e["turns"]) for e in valid]),
        "cells_ok": round(cells["ok"] / total_cells, 3),
        "cells_error": round(cells["error"] / total_cells, 3),
        "cells_rejected": round(cells["rejected"] / total_cells, 3),
        "cells_unreachable": round(cells["unreachable"] / total_cells, 3),
        "cells_timeout": round(cells["timeout"] / total_cells, 3),
        "no_code": _mean([float(e.get("no_code_turns") or 0) for e in valid]),
        "done_called": _mean([float(e.get("terminal_reason") == "agent_done") for e in valid]),
        "tok_out_turn": _mean([float(u["completion_tokens"]) for u in turns]),
        "tok_in_last": _mean([float(x) for x in last_in]),
        "tok_episode": _mean([float(a + b) for a, b in zip(last_in, last_out, strict=False)]),
        "tok_out_episode": _mean([float(x) for x in out_ep]),
        "capped": _mean([float(u["finish_reason"] == "length") for u in turns]),
        "wall_s": _mean([float(e["wall_s"]) for e in valid]),
        "wall_s_p90": _pct([float(e["wall_s"]) for e in valid], 0.9),
        "sim_cpu_s": _mean(sim_cpu),
        "invalid_reasons": sorted(
            {str(e.get("invalid"))[:120] for e in episodes if e.get("invalid")}
        )[:5],
    }


def table(summary: dict[str, dict[str, Any]], columns: tuple[str, ...]) -> str:
    head = ["condition", *columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key, row in summary.items():
        lines.append("| " + " | ".join([key, *(str(row.get(c)) for c in columns)]) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--by", nargs="+", default=list(_DEFAULT_BY))
    p.add_argument("--json", type=Path, default=None)
    p.add_argument(
        "--columns",
        nargs="+",
        default=[
            "valid",
            "invalid",
            "groups",
            "signal",
            "objective",
            "success",
            "nonzero",
            "cells_ok",
            "cells_error",
            "cells_rejected",
            "no_code",
            "tok_out_turn",
            "tok_episode",
            "capped",
            "wall_s",
        ],
    )
    args = p.parse_args()
    episodes = load(args.runs)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in episodes:
        buckets[" / ".join(str(e.get(k)) for k in args.by)].append(e)
        if "task" in args.by:
            buckets[" / ".join(str(e.get(k)) if k != "task" else "ALL" for k in args.by)].append(e)
    summary = {k: summarise(v) for k, v in sorted(buckets.items())}
    print(table(summary, tuple(args.columns)))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
