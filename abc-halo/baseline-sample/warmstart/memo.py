#!/usr/bin/env python
"""Memorisation check: how close are a model's cells to the cells it was trained on?

    python abc-halo/baseline-sample/warmstart/memo.py --rows data/teacher-v2/sft/train.jsonl \
        --split <out>/split/split.json --runs <out>/eval/base/main <out>/eval/step363/main \
        --json abc-halo/baseline-sample/warmstart/results/memo.json

Cells are the code blocks of assistant turns. Normalised: comments kept, every number replaced by ``N``,
whitespace collapsed. Per source (each eval run's trajectories, and the teacher's own held-out validation
episodes as the reference for how alike two independent teacher episodes are):

- ``ngram8_in_train``: share of the cell's 8-token n-grams that occur anywhere in the training cells;
- ``exact_copy``: share of cells identical after normalisation to some training cell;
- ``exact_copy_with_numbers``: share identical to a training cell with its numbers (a replayed episode);
  ``_not_done`` leaves out cells that only call ``done(...)`` (the teacher's stop lines repeat verbatim);
- ``near_copy``: share whose nearest training cell (5-gram Jaccard) is at least 0.8;
- ``nearest_jaccard_median``.

A tuned model that only learned the teacher's style sits near the held-out teacher reference; one that
replays training episodes sits well above it on exact and near copies. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

_CODE = re.compile(r"```(?:python)?\n(.*?)```", re.S)
_NUM = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
_TOK = re.compile(r"[A-Za-z_]\w*|N|\S")


def normalise(code: str) -> str:
    return " ".join(_NUM.sub("N", code).split())


def _grams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _cells_of_text(text: str) -> list[tuple[str, str]]:
    """(normalised, raw) per code block; raw keeps the numbers, whitespace collapsed."""
    return [(normalise(c), " ".join(c.split())) for c in _CODE.findall(text or "")]


def teacher_cells(rows_path: Path, episodes: set[str] | None, exclude: set[str]) -> list[tuple[str, str]]:
    """The newest assistant turn of each row (each distinct teacher turn once)."""
    out = []
    for line in rows_path.read_text().splitlines():
        row = json.loads(line)
        if row["episode"] in exclude or (episodes is not None and row["episode"] not in episodes):
            continue
        out += _cells_of_text(json.loads(row["messages"])[-1]["content"])
    return out


def run_cells(run: Path) -> list[tuple[str, str]]:
    out = []
    for line in (run / "trajectories.jsonl").read_text().splitlines():
        for m in json.loads(line)["messages"]:
            if m["role"] == "assistant" and isinstance(m["content"], str):
                out += _cells_of_text(m["content"])
    return out


def measure(pairs: list[tuple[str, str]], train_pairs: list[tuple[str, str]]) -> dict:
    cells, train = [c for c, _ in pairs], [c for c, _ in train_pairs]
    raw_train = {r for _, r in train_pairs}
    train_tokens = [_TOK.findall(c) for c in train]
    train8 = set().union(*(_grams(t, 8) for t in train_tokens))
    train5 = [_grams(t, 5) for t in train_tokens]
    exact = set(train)
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, g in enumerate(train5):
        for x in g:
            index[x].append(i)
    share8, nearest = [], []
    for c in cells:
        toks = _TOK.findall(c)
        g8 = _grams(toks, 8)
        if g8:
            share8.append(len(g8 & train8) / len(g8))
        g5 = _grams(toks, 5)
        hits: dict[int, int] = defaultdict(int)
        for x in g5:
            for i in index.get(x, ()):
                hits[i] += 1
        best = max((h / (len(g5) + len(train5[i]) - h) for i, h in hits.items()), default=0.0)
        nearest.append(best)
    n = max(len(cells), 1)
    return {
        "cells": len(cells),
        "ngram8_in_train": round(statistics.mean(share8), 3) if share8 else None,
        "exact_copy": round(sum(c in exact for c in cells) / n, 3),
        "exact_copy_with_numbers": round(sum(r in raw_train for _, r in pairs) / n, 3),
        "exact_copy_with_numbers_not_done": round(
            sum(r in raw_train for _, r in pairs if not r.startswith("done("))
            / max(1, sum(not r.startswith("done(") for _, r in pairs)),
            3,
        ),
        "near_copy": round(sum(j >= 0.8 for j in nearest) / n, 3),
        "nearest_jaccard_median": round(statistics.median(nearest), 3) if nearest else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", required=True, type=Path, help="the teacher row file the adapter trained on")
    p.add_argument("--split", required=True, type=Path, help="split_rows.py's split.json")
    p.add_argument("--runs", nargs="+", type=Path, default=[])
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    split = json.loads(args.split.read_text())
    val = {e for f in split["files"].values() for e in f["val_episodes"]}
    train = teacher_cells(args.rows, None, exclude=val)
    out = {"train_cells": len(train), "teacher_heldout": measure(teacher_cells(args.rows, val, set()), train)}
    for run in args.runs:
        out[f"{run.parent.name}/{run.name}"] = measure(run_cells(run), train)
    print(json.dumps(out, indent=1))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
