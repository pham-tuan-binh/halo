"""Make explicit train/validation files for Halo's split_rows.py using scene seeds."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def is_validation(seed):
    # Stable across dataset versions and task aliases or multiple questions about a scene.
    key = hashlib.sha256(f"v6c-scene:{seed}".encode()).digest()
    return int.from_bytes(key[:4], "big") * 20 < 2**32


def split(rows, out):
    out.mkdir(exist_ok=True, parents=True)
    counts, contributions = Counter(), Counter()
    seen = {k: [set(), set()] for k in ("seed", "episode", "image")}
    ids = set()
    with (
        (out / "train.jsonl.tmp").open("w") as train,
        (out / "validation.jsonl.tmp").open("w") as val,
    ):
        for line in rows.open():
            r = json.loads(line)
            assert r["id"] not in ids
            ids.add(r["id"])
            group = int(is_validation(r["seed"]))
            seen["seed"][group].add(r["seed"])
            seen["episode"][group].add(r["episode"])
            ms = json.loads(r["messages"])
            imgs = [
                p["image"]
                for m in ms
                if isinstance(m["content"], list)
                for p in m["content"]
                if p["type"] == "image"
            ]
            assert r["n_images"] == len(imgs)
            assert r["n_assistant"] == sum(m["role"] == "assistant" for m in ms)
            assert all(path.startswith("/MIX/images/") for path in imgs)
            seen["image"][group].update(imgs)
            name = ("train", "validation")[group]
            counts[name] += 1
            contributions[name, r["mix_tag"]] += 1
            (val if group else train).write(line)
    overlap = {kind: len(left & right) for kind, (left, right) in seen.items()}
    assert not any(overlap.values()), overlap
    for name in counts:
        (out / (name + ".jsonl.tmp")).replace(out / (name + ".jsonl"))
    report = {
        "rows": counts,
        "overlap": overlap,
        "by_split": {k: {s: n for (g, s), n in contributions.items() if g == k} for k in counts},
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rows", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    split(args.rows, args.out)
