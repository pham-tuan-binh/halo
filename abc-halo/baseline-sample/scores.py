#!/usr/bin/env python
"""One score row per model: perception probe, closed-loop rollouts, cost, trainability, rank.

Reads ``candidates.json`` (trainability on 2x H100 from Halo's docs), ``probe/results/*/summary.json``
and ``rollouts/results/*/episodes.jsonl``; writes ``scores.json`` and ``scores.md`` from the same rows.

    python baseline-sample/scores.py

Rank: trainability bucket first (fits, fits with LoRA or needs one smoke test < marginal < does not fit),
then capability: the probe's share of objects within 20 px, then the best image-mode mean objective.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from probe.table import row as probe_row  # noqa: E402

_TIERS = (
    ("does not fit", 4),
    ("marginal", 3),
    ("plausible", 2),
    ("unknown", 2),
    ("LoRA only", 1),
    ("fits", 0),
)


def _tier(verdict: str) -> int:
    for key, tier in _TIERS:
        if key in verdict:
            return tier
    return 2


def _hub_ids() -> dict[str, str]:
    """OpenRouter id -> Hub id."""
    return {m["id"]: m["hub_id"] for m in json.loads((HERE / "openrouter/models.json").read_text())}


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 3) if values else None


def _rollout_stats(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [e for e in episodes if not e.get("invalid") and e.get("objective") is not None]
    cells: dict[str, int] = defaultdict(int)
    for e in valid:
        for k, v in (e.get("cells") or {}).items():
            cells[k] += v
    groups: dict[tuple, list[float]] = defaultdict(list)
    for e in valid:
        groups[(e["task"], e["seed"], e["perturbation"])].append(float(e["objective"]))
    scored = [v for v in groups.values() if len(v) >= 2]
    turns = [u for e in valid for u in e.get("usage") or []]
    costs = [sum(u.get("cost_usd") or 0.0 for u in e["usage"]) for e in valid if e.get("usage")]
    per_task: dict[str, dict[str, Any]] = {}
    for task in sorted({e["task"] for e in valid}):
        sel = [e for e in valid if e["task"] == task]
        tg = [v for k, v in groups.items() if k[0] == task and len(v) >= 2]
        per_task[task] = {
            "n": len(sel),
            "objective": _mean([float(e["objective"]) for e in sel]),
            "success": _mean([float(bool(e["success"])) for e in sel]),
            "signal": _mean([float(max(v) > min(v)) for v in tg]),
        }
    return {
        "episodes": len(episodes),
        "valid": len(valid),
        "valid_cell_rate": round(cells["ok"] / max(1, sum(cells.values())), 3),
        "objective": _mean([float(e["objective"]) for e in valid]),
        "success": _mean([float(bool(e["success"])) for e in valid]),
        "nonzero": _mean([float(e["objective"] > 0) for e in valid]),
        "signal": _mean([float(max(v) > min(v)) for v in scored]),
        "groups": len(scored),
        "tokens_out_per_turn": _mean([float(u["completion_tokens"]) for u in turns]),
        "tokens_per_episode": _mean(
            [
                float(e["usage"][-1]["prompt_tokens"] + e["usage"][-1]["completion_tokens"])
                for e in valid
                if e.get("usage")
            ]
        ),
        "cost_usd_per_episode": _mean(costs) if any(costs) else None,
        "per_task": per_task,
    }


def build() -> list[dict[str, Any]]:
    hub = _hub_ids()
    candidates = {c["hub_id"]: c for c in json.loads((HERE / "candidates.json").read_text())}
    rows: dict[str, dict[str, Any]] = {}

    def entry(hub_id: str) -> dict[str, Any]:
        if hub_id not in rows:
            c = candidates.get(hub_id, {})
            rows[hub_id] = {
                "hub_id": hub_id,
                "track": c.get("track", "ft-hf"),
                "trainable_2xH100": c.get("verdict_2xH100", "not assessed"),
                "env_grpo_in_halo": c.get("env_grpo", "not assessed"),
                "served_by": set(),
            }
        return rows[hub_id]

    # Hub checkpoints served by us (hub_*) last, so they win over an API provider's numbers.
    paths = sorted((HERE / "probe/results").glob("*/summary.json"), key=lambda q: (q.parent.name.startswith("hub_"), q.parent.name))
    for path in paths:
        summary = json.loads(path.read_text())
        hub_id = summary.get("hub_id") or hub.get(summary["model"], summary["model"])
        e = entry(hub_id)
        p = probe_row(summary, "640x480")
        small = probe_row(summary, "320x240")
        e["probe"] = {
            k: p.get(k)
            for k in (
                "format",
                "obj_median_px",
                "obj_within20",
                "obj_hit",
                "grip_median_px",
                "grip_within20",
                "lr_correct",
                "far_correct",
                "image_tokens",
            )
        }
        e["probe_320x240_obj_within20"] = small.get("obj_within20")
        e["served_by"].add(f"probe: {p.get('provider')} {p.get('quantization')}")
    for run in sorted((HERE / "rollouts/results").glob("*/episodes.jsonl")):
        episodes = [json.loads(line) for line in run.read_text().splitlines() if line.strip()]
        if not episodes:
            continue
        model = episodes[0]["model"]
        hub_id = hub.get(model, model)
        e = entry(hub_id)
        obs = episodes[0]["observation"]
        if episodes[0].get("sdk_profile") == "minimal_depth":
            obs = f"{obs}+depth({episodes[0].get('depth_source') or 'estimated'})"
        providers = sorted(
            {
                str(u.get("provider"))
                for x in episodes
                for u in x.get("usage") or []
                if u.get("provider")
            }
        )
        e["served_by"].add(f"rollouts: {', '.join(providers) or 'local vLLM 0.34 bf16 on L4'}")
        stats = _rollout_stats(episodes)
        e.setdefault("rollouts", {})[f"{obs}:{run.parent.name}"] = stats
    out = []
    for e in rows.values():
        e["served_by"] = sorted(e["served_by"])
        image = [s for k, s in (e.get("rollouts") or {}).items() if k.startswith("image:")]
        tier = _tier(e["trainable_2xH100"])
        bucket = 0 if tier <= 2 else tier - 2  # fits / LoRA / smoke test, then marginal, then does not fit
        e["rank_key"] = [
            bucket,
            -((e.get("probe") or {}).get("obj_within20") or 0.0),
            -(max((s["objective"] or 0.0) for s in image) if image else 0.0),
        ]
        out.append(e)
    out.sort(key=lambda e: e["rank_key"])
    for i, e in enumerate(out, 1):
        e["rank"] = i
    return out


def markdown(rows: list[dict[str, Any]]) -> str:
    head = (
        "| rank | model (Hub id) | track | trainable on 2x H100 | probe obj median px | probe obj within 20 px | "
        "probe gripper within 20 px | rollouts (run: valid eps, valid-cell rate, objective, success, signal) | "
        "tokens out/turn | cost/episode USD |"
    )
    lines = [head, "|" + "---|" * 10]
    for e in rows:
        p = e.get("probe") or {}
        runs = []
        tok, cost = [], []
        for key, s in (e.get("rollouts") or {}).items():
            obs, run = key.split(":", 1)
            runs.append(
                f"{run} ({obs}): {s['valid']}, {s['valid_cell_rate']}, {s['objective']}, {s['success']}, {s['signal']}"
            )
            if s["tokens_out_per_turn"] is not None:
                tok.append(str(round(s["tokens_out_per_turn"])))
            if s["cost_usd_per_episode"] is not None:
                cost.append(f"{s['cost_usd_per_episode']:.4f}")
        lines.append(
            "| "
            + " | ".join(
                [
                    str(e["rank"]),
                    e["hub_id"],
                    e["track"],
                    e["trainable_2xH100"],
                    str(p.get("obj_median_px", "")),
                    str(p.get("obj_within20", "")),
                    str(p.get("grip_within20", "")),
                    "; ".join(runs) or "not run",
                    " / ".join(tok),
                    " / ".join(cost),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = build()
    (HERE / "scores.json").write_text(json.dumps(rows, indent=1) + "\n")
    (HERE / "scores.md").write_text(
        "# Baseline scores\n\nGenerated by `scores.py` from `candidates.json`, `probe/results/` and "
        "`rollouts/results/`; `scores.json` holds the same rows with per-task detail.\n\n"
        + markdown(rows)
    )
    print(markdown(rows))


if __name__ == "__main__":
    main()
