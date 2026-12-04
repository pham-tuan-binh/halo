#!/usr/bin/env python
"""Closed-loop reading accuracy of a teacher-style policy: its estimated error to the target versus the true one.

    python abc-halo/baseline-sample/warmstart/offsets.py --run <out>/eval/step726/main
    python abc-halo/baseline-sample/warmstart/offsets.py --teacher data/teacher-v2      # the same on the training data

Each check turn the policy reads the target's offset from the gripper in the image, turns it into a workspace error
with its fitted map and prints ``error X cm [dx, dy]``, then the tool poses it has logged (the image was taken at the
second last). The true error is the target centre (runner side: ``rung_metrics.target_box_m`` of the episode, or the
teacher's ``teacher.target.center``) minus that pose. Reported: the rank correlation of estimated and true distance,
the median miss (cm), the share of estimates pointing within 60 degrees of the truth, and the same by true distance.
Eval runs use samples 0-3 of each row only (unbiased, see stops.py). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

_ERR = re.compile(r"error ([\d.]+) cm \[(-?[\d.]+), (-?[\d.]+)\]")
_POSES = re.compile(r"\w+: (\[\((?:-?[\d.]+, ){2}-?[\d.]+\)(?:, \((?:-?[\d.]+, ){2}-?[\d.]+\))*\])")
_BINS_CM = ((0, 3), (3, 6), (6, 10), (10, 20), (20, 1000))


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content if isinstance(p, dict))


def checks(messages: list[dict], target_xy: tuple[float, float]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] != "user":
            continue
        text = _text(m["content"])
        err, poses = _ERR.search(text), _POSES.search(text)
        if not err or not poses:
            continue
        track = json.loads(poses.group(1).replace("(", "[").replace(")", "]"))
        if len(track) < 2:
            continue
        at = track[-2]
        est = (float(err.group(2)), float(err.group(3)))
        true = (target_xy[0] - at[0], target_xy[1] - at[1])
        cos = (est[0] * true[0] + est[1] * true[1]) / max(1e-9, math.hypot(*est) * math.hypot(*true))
        out.append(
            {
                "est_cm": 100 * math.hypot(*est),
                "true_cm": 100 * math.hypot(*true),
                "miss_cm": 100 * math.dist(est, true),
                "cos": cos,
            }
        )
    return out


def _spearman(xs: list[float], ys: list[float]) -> float:
    def rank(v: list[float]) -> list[int]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for k, i in enumerate(order):
            r[i] = k
        return r

    a, b = rank(xs), rank(ys)
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return round(num / den, 3) if den else float("nan")


def _stats(rows: list[dict]) -> dict:
    if not rows:
        return {"checks": 0}
    return {
        "checks": len(rows),
        "spearman_est_true": _spearman([r["true_cm"] for r in rows], [r["est_cm"] for r in rows]),
        "miss_cm_median": round(statistics.median(r["miss_cm"] for r in rows), 1),
        "true_cm_median": round(statistics.median(r["true_cm"] for r in rows), 1),
        "est_cm_median": round(statistics.median(r["est_cm"] for r in rows), 1),
        "right_direction": round(sum(r["cos"] > 0.5 for r in rows) / len(rows), 3),
    }


def summarize(rows: list[dict]) -> dict:
    out = _stats(rows)
    out["by_true_cm"] = {
        f"{lo}-{hi}": _stats([r for r in rows if lo <= r["true_cm"] < hi]) for lo, hi in _BINS_CM
    }
    return out


def run_checks(run: Path) -> list[dict]:
    targets = {}
    for line in (run / "episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        box = ((e.get("rung_metrics") or {}).get("target_box_m") or {}).get("any")
        if box:
            targets[(e["group"], e["sample"])] = ((box[0][0] + box[1][0]) / 2, (box[0][1] + box[1][1]) / 2)
    rows = []
    for line in (run / "trajectories.jsonl").read_text().splitlines():
        t = json.loads(line)
        key = (t["group"], t["sample"])
        if t["sample"] < 4 and key in targets:
            rows += checks(t["messages"], targets[key])
    return rows


def teacher_checks(root: Path, unaided_only: bool) -> list[dict]:
    episodes = {e["id"]: e for e in map(json.loads, (root / "episodes.jsonl").read_text().splitlines())}
    last: dict[str, dict] = {}
    for line in (root / "sft" / "train.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["episode"] not in last or r["turn"] > last[r["episode"]]["turn"]:
            last[r["episode"]] = r
    rows = []
    for ep, r in last.items():
        e = episodes.get(ep)
        if e is None or (unaided_only and e["aided"]):
            continue
        c = e["teacher"]["target"]["center"]
        rows += checks(json.loads(r["messages"]), (c[0], c[1]))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path, help="a rollouts.py output dir")
    p.add_argument("--teacher", type=Path, help="a teacher dataset dir (episodes.jsonl, sft/train.jsonl)")
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    if args.run:
        out = summarize(run_checks(args.run))
    else:
        out = {
            "all": summarize(teacher_checks(args.teacher, unaided_only=False)),
            "unaided": summarize(teacher_checks(args.teacher, unaided_only=True)),
        }
    print(json.dumps(out, indent=1))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
