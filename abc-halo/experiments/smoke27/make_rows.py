#!/usr/bin/env python
"""A small, self-contained SFT row set for a memory/step-time smoke test on a new base model.

    python abc-halo/experiments/smoke27/make_rows.py --rows abc-halo/data/teacher-v4-c3/train.jsonl \
        --out abc-halo/data/smoke27 [--n 480] [--longest 64] [--stress 24] [--seed 0]

Writes ``<out>/train.jsonl`` (``--n`` rows: the ``--longest`` rows by ``tokens_est`` plus a seeded draw of the
rest), ``<out>/stress.jsonl`` (``--stress`` rows, each two of the longest episodes chained into one conversation:
about twice the longest real row, the head-room check at the final run's row lengths) and ``<out>/images/`` with
every image those rows reference. Image paths keep the ``/images/`` suffix, so ``infra/sft/relocate_rows.py``
re-roots them on the VM. Standard library only.
"""

import argparse
import json
import random
import shutil
from pathlib import Path


def _images(messages: list[dict]) -> list[dict]:
    return [p for m in messages if isinstance(m["content"], list) for p in m["content"] if p.get("type") == "image"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n", type=int, default=480)
    p.add_argument("--longest", type=int, default=64)
    p.add_argument("--stress", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stress-est", default=None, help="LO,HI: chain two drawn rows whose tokens_est sum lies in [LO, HI]"
                   " instead of the longest pairs (tokens_est is ~0.75x the real count on teacher-v4-c3)")
    p.add_argument("--stress-name", default="stress")
    a = p.parse_args()
    rows = [json.loads(line) for line in a.rows.read_text().splitlines()]
    rows.sort(key=lambda r: -r["tokens_est"])
    rng = random.Random(a.seed)
    picked = rows[: a.longest] + rng.sample(rows[a.longest :], a.n - a.longest)
    rng.shuffle(picked)
    stress = []
    longest = rows[: 2 * a.stress]
    if a.stress_est:
        lo, hi = map(int, a.stress_est.split(","))
        pool, longest = picked[:], []
        while len(longest) < 2 * a.stress:
            x = pool.pop()
            y = next((r for r in pool if lo <= x["tokens_est"] + r["tokens_est"] <= hi), None)
            if y is not None:
                pool.remove(y)
                longest += [x, y]
    for i in range(a.stress):
        x, y = longest[2 * i], longest[2 * i + 1]
        mx, my = json.loads(x["messages"]), json.loads(y["messages"])
        assert mx[-1]["role"] == "assistant" and my[0]["role"] == "system" and my[1]["role"] == "user"
        stress.append({**x, "id": f"stress-{i}", "episode": f"stress-{i}", "messages": json.dumps(mx + my[1:]),
                       "n_assistant": x["n_assistant"] + y["n_assistant"], "n_images": x["n_images"] + y["n_images"],
                       "tokens_est": x["tokens_est"] + y["tokens_est"]})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "images").mkdir(exist_ok=True)
    copied = 0
    for name, part in (("train", picked), (a.stress_name, stress)):
        with open(a.out / f"{name}.jsonl", "w") as f:
            for r in part:
                for img in _images(json.loads(r["messages"])):
                    src = Path(img["image"])
                    dst = a.out / img["image"][img["image"].index("/images/") + 1 :]
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(src, dst)
                        copied += 1
                f.write(json.dumps(r) + "\n")
    toks = sorted(r["tokens_est"] for r in picked)
    print(json.dumps({"train": len(picked), "stress": len(stress), "images": copied,
                      "tokens_est_median": toks[len(toks) // 2], "tokens_est_max": toks[-1],
                      "stress_tokens_est": [min(r["tokens_est"] for r in stress), max(r["tokens_est"] for r in stress)]}))


if __name__ == "__main__":
    main()
