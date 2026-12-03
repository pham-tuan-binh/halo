"""Tables from result files: eval metrics per model, split and seed, and what produced each stage.

    python abc-halo/run.py report --out ~/abc-runs/full

The eval score is ``eval_env.py``'s per-sample ``reward`` (the settled improvement over
the reset state) and ``success`` (the native success flag). A sample that carries an
``error`` is an infrastructure failure (simulator, sandbox, renderer): it is scored 0 by
``eval_env.py`` and counted here as ``invalid`` so a score is never read without it.
Standard library only.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from pipeline.record import REPO_ROOT

_STAGE_ORDER = (
    "setup",
    "data",
    "reset-states",
    "teacher-data",
    "sft",
    "grpo",
    "eval",
    "judged-eval",
)


def _cell(results: list[dict[str, Any]]) -> dict[str, Any]:
    samples = [s for row in results for s in row["samples"]]
    n = len(samples)
    invalid = sum(1 for s in samples if s.get("error"))
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        by_task.setdefault(row.get("group") or "all", []).extend(row["samples"])
    return {
        "n": n,
        "mean_reward": round(sum(s["reward"] for s in samples) / n, 4) if n else None,
        "success_rate": round(sum(bool(s["success"]) for s in samples) / n, 4) if n else None,
        "invalid": invalid,
        "by_task": {
            task: {
                "n": len(ss),
                "mean_reward": round(sum(s["reward"] for s in ss) / len(ss), 4),
                "success_rate": round(sum(bool(s["success"]) for s in ss) / len(ss), 4),
            }
            for task, ss in sorted(by_task.items())
        },
    }


def summarize_eval(results_dir: Path) -> dict[str, Any]:
    """``results/<role>/g<seed>/<split>/results.json`` -> per-seed cells and the mean over seeds."""
    cells: dict[str, dict[str, dict[str, Any]]] = {}
    for path in sorted(results_dir.glob("*/g*/*/results.json")):
        split, seed, role = (
            path.parent.name,
            path.parent.parent.name,
            path.parent.parent.parent.name,
        )
        cells.setdefault(role, {}).setdefault(split, {})[seed] = _cell(json.loads(path.read_text()))
    summary: dict[str, Any] = {"cells": cells, "aggregate": {}}
    for role, splits in cells.items():
        for split, seeds in splits.items():
            rewards = [c["mean_reward"] for c in seeds.values() if c["mean_reward"] is not None]
            successes = [c["success_rate"] for c in seeds.values() if c["success_rate"] is not None]
            summary["aggregate"].setdefault(role, {})[split] = {
                "seeds": sorted(seeds),
                "n": sum(c["n"] for c in seeds.values()),
                "invalid": sum(c["invalid"] for c in seeds.values()),
                "mean_reward": round(statistics.fmean(rewards), 4) if rewards else None,
                "mean_reward_sd": round(statistics.stdev(rewards), 4) if len(rewards) > 1 else None,
                "success_rate": round(statistics.fmean(successes), 4) if successes else None,
                "success_rate_sd": round(statistics.stdev(successes), 4)
                if len(successes) > 1
                else None,
            }
    return summary


def _fmt(v: Any) -> str:
    return "-" if v is None else str(v)


def build_report(out_root: Path) -> tuple[str, dict[str, Any]]:
    """Markdown and JSON for every stage under ``out_root`` that left a ``run.json``."""
    records = {}
    for path in sorted(out_root.glob("*/run.json")):
        records[path.parent.name] = json.loads(path.read_text())
    order = [s for s in _STAGE_ORDER if s in records]
    order += sorted(set(records) - set(_STAGE_ORDER) - {"report"})
    lines = [f"# Pipeline report: {out_root}", "", "## Stages", ""]
    lines += [
        "| Stage | Exit | Wall (s) | Repo commit | ABC commit | Model | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stage in order:
        r = records[stage]
        commit = (r["repo"]["commit"] or "?")[:8] + ("+dirty" if r["repo"].get("dirty") else "")
        model = (r.get("model") or {}).get("id", "-")
        notes = "; ".join(r.get("notes", []))[:120] or "-"
        lines.append(
            f"| {stage} | {_fmt(r['exit_status'])} | {_fmt(r['wall_s'])} | {commit} | "
            f"{(r['abc'].get('commit') or '-')[:8]} | {model} | {notes} |"
        )
    data: dict[str, Any] = {"stages": records, "eval": None}
    metrics = out_root / "eval" / "metrics.json"
    if metrics.exists():
        summary = json.loads(metrics.read_text())
        data["eval"] = summary
        lines += ["", "## Eval", ""]
        lines += [
            "| Model | Split | Seeds | Episodes | Invalid | Mean reward (sd) | Success (sd) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for role, splits in summary["aggregate"].items():
            for split, a in splits.items():
                lines.append(
                    f"| {role} | {split} | {','.join(a['seeds'])} | {a['n']} | {a['invalid']} | "
                    f"{_fmt(a['mean_reward'])} ({_fmt(a['mean_reward_sd'])}) | "
                    f"{_fmt(a['success_rate'])} ({_fmt(a['success_rate_sd'])}) |"
                )
    lines += ["", f"Run records: `<stage>/run.json` under {out_root} (repo {REPO_ROOT.name})."]
    return "\n".join(lines) + "\n", data
