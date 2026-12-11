#!/usr/bin/env python
"""The one-version training set, as a pipeline: one config in, train / validation rows and a report out.

    python -m dataset.generate CONFIG OUT [--stage STAGE] [--n N] [--shard I/K] [--workers W]

Stages, in order (``--stage all`` runs them all; any one reruns from the files the previous one wrote):

    draw      config               -> OUT/specs.jsonl                   step 1  draw a scene
    play      specs.jsonl          -> OUT/episodes.jsonl, episodes/     steps 2-5  peek, decide, write, run
    check     episodes             -> OUT/checks/                       step 6  check for cheating
    select    episodes, checks     -> OUT/selected.jsonl                step 7  keep the good ones
    rows      selected episodes    -> OUT/data/{train,validation}.jsonl, OUT/data/report.json   step 8
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from .budget import apply_budget
from .draw import draw_specs
from .play import play_episodes
from .prefixes import make_prefix_dirs, pick_prefixes
from .report import wrist_counts, write_report
from .revise import revise_episodes
from .rows import count_tokens, make_perception, make_rows, split_by_seed
from .scans import SCANS, count_rows, episode_problems
from .select import outcome, select_episodes
from .wrist_questions import make_wrist_questions

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("draw", "play", "check", "select", "rows")


def _read(path: Path) -> list[dict[str, Any]]:
    """A jsonl file; for episodes, the last record of each id (a resumed run may repeat one)."""
    out: dict[str, dict] = {}
    for line in path.open():
        r = json.loads(line)
        out[r.get("id", str(len(out)))] = r
    return list(out.values())


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def stage_draw(cfg: dict, out: Path, n: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "specs.jsonl", draw_specs(cfg, n))


def stage_play(cfg: dict, out: Path, shard: tuple[int, int], workers: int) -> None:
    specs = [s for s in _read(out / "specs.jsonl") if s["index"] % shard[1] == shard[0]]
    play_episodes(specs, cfg, out, workers)


def stage_check(cfg: dict, out: Path, workers: int) -> None:
    """Leak scan and causal replay of a sample (``make_teacher_dataset.py check``), contamination against
    the eval and held-out bands (``make_teacher_dataset.py contamination``), and the wording scans."""
    tool = str(ROOT / "dataset/scripts/make_teacher_dataset.py")
    (out / "checks").mkdir(exist_ok=True)
    for name, args in (
        (
            "check",
            ["--causal-sample", str(cfg["checks"]["causal_sample"]), "--workers", str(workers)],
        ),
        ("contamination", []),
    ):
        with (out / "checks" / f"{name}.log").open("w") as log:
            subprocess.run(
                [sys.executable, tool, name, "--out", str(out), *args],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    # the plans as played: the rows stage revises what these count (its report has the counts after)
    (out / "checks" / "wording.log").write_text("wording " + json.dumps(wording_scan(out)) + "\n")


def wording_scan(out: Path) -> dict[str, int]:
    """Played episodes whose recorded plans fail each wording scan (``dataset/scans.py``), before revision."""
    counts = dict.fromkeys(SCANS, 0)
    for rec in _read(out / "episodes.jsonl"):
        doc_path = out / "episodes" / rec["id"] / "episode.json"
        if doc_path.exists():
            for p in set(episode_problems(json.loads(doc_path.read_text()))):
                counts[p] += 1
    return counts


def stage_select(cfg: dict, out: Path) -> None:
    _write(out / "selected.jsonl", select_episodes(_read(out / "episodes.jsonl"), cfg, out))


def stage_rows(cfg: dict, out: Path, workers: int) -> None:
    """Rows of the kept episodes, prefix rows, perception and wrist questions, the token budget, the split."""
    records = _read(out / "episodes.jsonl")
    verdicts = _read(out / "selected.jsonl")
    kept = [v["id"] for v in verdicts if v["keep"]]
    played = [r for r in records if outcome(r) != "not_played"]
    # Rows are rendered from the played plans with the wording fixes applied (``dataset/revise.py``).
    revisions = revise_episodes([r["id"] for r in played], out)
    rows, dropped = make_rows([out / "revised" / e for e in kept], out / "rows", cfg, workers)
    for r in rows:
        r["row_kind"] = "episode"

    # Prefix rows: the reaction to a miss, from episodes whose later grasp failed physically.
    pcfg = cfg["prefixes"]
    prefix_rows: list[dict] = []
    if pcfg["enabled"]:
        found = make_prefix_dirs(
            played,
            set(kept),
            out,
            float(pcfg["max_object_move_m"]),
            bool(pcfg.get("allow_stale_first_reading")),
            source="revised",
        )
        d = n = 0
        for r in rows:
            p_, n_, _ = wrist_counts(r)
            d, n = d + p_ + n_, n + n_
        picked = pick_prefixes(
            found,
            d,
            n,
            float(pcfg["target_negative_share"]),
            float(pcfg["empty_close_per_negative"]),
            int(cfg["generator_seed"]),
        )
        kinds = {p["id"]: p["kind"] for p in picked}
        _write(out / "prefixes.jsonl", found)
        prefix_rows, pdrop = make_rows(
            [out / "prefixes" / p["id"] for p in picked], out / "rows_prefix", cfg, workers
        )
        for r in prefix_rows:
            r["row_kind"] = kinds[r["episode"]]
        dropped.update({f"prefix: {k}": v for k, v in pdrop.items()})
    action = rows + prefix_rows

    sp = float(cfg["perception"]["share_of_rows"])
    sw = float(cfg["wrist_questions"]["share_of_rows"])
    total = len(action) / max(1e-9, 1 - sp - sw)
    perception = make_perception(kept, round(sp * total), cfg, out, workers)
    system = json.loads(rows[0]["messages"])[0]["content"] if rows else ""
    wrist_q = make_wrist_questions(
        played,
        round(sw * total),
        float(cfg["wrist_questions"]["negative_share"]),
        system,
        int(cfg["generator_seed"]),
        out,
    )
    if wrist_q:
        qfile = out / "wrist_questions" / "rows.jsonl"
        _write(qfile, wrist_q)
        tokens = count_tokens(cfg, qfile, out / "wrist_questions" / "tokens.json")
        for q in wrist_q:
            q["tokens_exact"] = tokens[q["id"]]

    # Everything selected, before the budget (a larger training run can use it), then the budgeted set.
    split_by_seed(action + perception + wrist_q, cfg, out / "data" / "all")
    kept_rows, kept_wq, budget = apply_budget(
        action + perception,
        wrist_q,
        int(cfg["budget_tokens"]),
        sw,
        float(cfg["wrist_questions"]["negative_share"]),
        int(cfg["generator_seed"]),
    )
    split = split_by_seed(kept_rows + kept_wq, cfg, out / "data")
    checks = {
        p.stem: p.read_text().strip().splitlines()[-1:]
        for p in sorted((out / "checks").glob("*.log"))
    }
    final_action = [r for r in kept_rows if r.get("row_kind") != "perception"]
    final_perception = [r for r in kept_rows if r.get("row_kind") == "perception"]
    rep = write_report(
        out,
        records,
        verdicts,
        final_action,
        final_perception,
        kept_wq,
        dropped,
        split,
        checks,
        before={"action": action, "perception": perception, "wrist": wrist_q},
        budget=budget,
        revisions=dict(revisions),
        scans={"before_budget": count_rows(action), "final": count_rows(final_action)},
    )
    print("report " + json.dumps(rep))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--stage", default="all", choices=["all", *STAGES])
    p.add_argument("--n", type=int, default=None, help="episodes (default: the config's)")
    p.add_argument("--shard", default="0/1", help="I/K: play only the specs with index %% K == I")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    n = a.n or int(cfg["episodes"])
    shard = tuple(int(v) for v in a.shard.split("/"))
    for stage in STAGES if a.stage == "all" else (a.stage,):
        print(f"stage {stage} start {time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)
        if stage == "draw":
            stage_draw(cfg, a.out, n)
        elif stage == "play":
            stage_play(cfg, a.out, shard, a.workers)
        elif stage == "check":
            stage_check(cfg, a.out, a.workers)
        elif stage == "select":
            stage_select(cfg, a.out)
        else:
            stage_rows(cfg, a.out, a.workers)


if __name__ == "__main__":
    main()
