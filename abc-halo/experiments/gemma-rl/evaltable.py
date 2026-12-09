#!/usr/bin/env python
"""One evalpoint of the RL run against its start, from the eval folders pulled from the bucket (``eval/<tag>/<suite>``):
final pass per rung at deployment cap 20 and cap 7 (reach and reach_above first, the judged rungs), each paired with the
start over the fixed rows (95 % row bootstrap), then smoke27's wrist table at cap 20 (pre-close wrist decisions,
negative and positive calls, closes after a positive call that came back empty) for the start and the checkpoint.

    python3 abc-halo/experiments/gemma-rl/evaltable.py <eval dir> --start one-3980 --ckpt long12-step30
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import random
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("v6e", _HERE.parent / "gemma-v6e" / "analyze.py")
v6e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v6e)
SUITES = ("main", "rungs2", "full")
ORDER = ("reach", "reach_above", "touch", "grasp_lift", "full")


def _rung(task: str) -> str:
    return task.rsplit(".", 1)[-1] if "." in task else "full"


def _episodes(d: Path) -> list[dict]:
    out = []
    for f in sorted(d.glob("episodes*.jsonl")):
        out += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return out


def _rows(eps: list[dict]) -> dict:
    """Per rung: row (group) -> pass rate over its samples."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in eps:
        if e.get("invalid") or e.get("generation_error"):
            continue
        by[_rung(e["task"])][e["group"]].append(bool(e.get("success")))
    return {r: {g: sum(v) / len(v) for g, v in rows.items()} for r, rows in by.items()}


def _paired(a: dict, b: dict) -> tuple[float, float, float, float, int]:
    keys = sorted(set(a) & set(b))
    rng = random.Random(0)
    d = [a[k] - b[k] for k in keys]
    boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(2000))
    return (
        sum(a[k] for k in keys) / len(keys),
        sum(b[k] for k in keys) / len(keys),
        sum(d) / len(d),
        boots[50],
        boots[1949],
        len(keys),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("root", type=Path)
    p.add_argument("--start", required=True)
    p.add_argument("--ckpt", required=True)
    a = p.parse_args()
    for cap in ("deploy20", "deploy7"):
        print(
            f"\n| {cap} | rows | start pass | {a.ckpt} pass | Δ paired [95 %] |\n|---|---|---|---|---|"
        )
        s = {}
        c = {}
        for suite in SUITES:
            for r, rows in _rows(_episodes(a.root / f"{a.start}-{cap}" / suite)).items():
                s.setdefault(r, {}).update(rows)
            for r, rows in _rows(_episodes(a.root / f"{a.ckpt}-{cap}" / suite)).items():
                c.setdefault(r, {}).update(rows)
        for r in ORDER:
            if r in s and r in c:
                p_ckpt, p_start, d, lo, hi, n = _paired(c[r], s[r])
                print(
                    f"| {r} | {n} | {p_start:.3f} | {p_ckpt:.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |"
                )
    rr = {
        name: {"dep20": {suite: a.root / f"{tag}-deploy20" / suite for suite in SUITES}}
        for name, tag in (("start", a.start), ("ckpt", a.ckpt))
    }
    v6e.wrist_table(rr, ("start", "ckpt"))


if __name__ == "__main__":
    main()
