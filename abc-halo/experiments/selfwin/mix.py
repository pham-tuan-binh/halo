"""selfwin stage 2a: the SFT rows, every win plus a replay slice of the teacher rows.

    python3 mix.py WINS TEACHER OUT [--per-win 0.5] [--seed 0]

WINS is rows.py's train.jsonl; TEACHER is the published `sft` train split (bulk-fixed-r2/data/train.jsonl, sha256
48adedc9..., the file binhpham/abc-code-as-policy@573899af publishes, verified row for row by its read-back). The
slice is round(per_win x wins) teacher rows, stratified over (row kind, rung, family) in proportion to the teacher
set (largest remainders), drawn with random.Random(seed) inside each cell. Writes OUT/train.jsonl (wins then slice;
the trainer's prep shuffles), OUT/mix.json (counts per cell and source) and OUT/teacher-ids.txt.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

TEACHER_SHA = "48adedc9460c63513887686cec885bac513c3c7a3ea7c08092117a3596266a6e"


def _kind(r: dict) -> str:
    return "wrist_question" if r.get("question") == "wrist_between" else r["row_kind"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("wins", type=Path)
    p.add_argument("teacher", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--per-win", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    sha = hashlib.sha256(a.teacher.read_bytes()).hexdigest()
    if sha != TEACHER_SHA:
        raise SystemExit(f"{a.teacher}: sha256 {sha}, expected the published source {TEACHER_SHA}")

    wins = a.wins.read_text().splitlines()
    teacher = a.teacher.read_text().splitlines()
    cells = collections.defaultdict(list)
    for line in teacher:
        r = json.loads(line)
        cells[(_kind(r), r.get("rung"), r.get("family"))].append(line)
    n = round(a.per_win * len(wins))
    exact = {c: n * len(v) / len(teacher) for c, v in cells.items()}
    take = {c: int(x) for c, x in exact.items()}
    for c in sorted(exact, key=lambda c: exact[c] - take[c], reverse=True)[: n - sum(take.values())]:
        take[c] += 1
    rng = random.Random(a.seed)
    picked = []
    for c in sorted(cells):
        picked += rng.sample(cells[c], take[c])

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "train.jsonl", "w") as f:
        for line in wins + picked:
            f.write(line + "\n")
    (a.out / "teacher-ids.txt").write_text("".join(json.loads(x)["id"] + "\n" for x in picked))
    report = {
        "wins": len(wins),
        "teacher_rows": len(picked),
        "teacher_sha256": sha,
        "per_win": a.per_win,
        "seed": a.seed,
        "rows": len(wins) + len(picked),
        "teacher_by_cell": {"/".join(map(str, c)): k for c, k in sorted(take.items()) if k},
        "teacher_by_kind": dict(collections.Counter(c[0] for c, k in take.items() for _ in range(k))),
        "train_sha256": hashlib.sha256((a.out / "train.jsonl").read_bytes()).hexdigest(),
        "tokens": {
            "wins": sum(json.loads(x)["tokens_exact"] for x in wins),
            "teacher": sum(json.loads(x)["tokens_exact"] for x in picked),
        },
    }
    (a.out / "mix.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "teacher_by_cell"}, indent=1))


if __name__ == "__main__":
    main()
