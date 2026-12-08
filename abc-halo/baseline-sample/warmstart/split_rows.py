#!/usr/bin/env python
"""Split SFT row files into train and validation by episode, and save them as one DatasetDict.

    python abc-halo/baseline-sample/warmstart/split_rows.py --out <dir> --rows a.jsonl [b.jsonl=b_val.jsonl ...] \
        [--val-frac 0.05] [--seed 0] [--keep-phases probe,approach,check]

Rows are the ``make_teacher_dataset.py rows`` format (``messages`` as a JSON string, ``episode``,
``turn``, ``n_assistant``); any number of row files with that format are mixed (the teacher's and,
later, the recorded-trajectory set). Every episode lands wholly in one split, drawn per file with
``--seed``, so validation loss is measured on episodes the model never saw; ``a.jsonl=a_val.jsonl`` uses a
file's own validation rows instead (traj2code holds out whole source recordings). ``--keep-phases`` keeps
only rows whose ``phases`` (the phase of every assistant turn in the row) all lie in the set, so no kept row
trains another phase; rows without ``phases`` are kept. Halo keeps a
``save_to_disk`` dataset's own ``test`` split when ``test_size`` is unset.

Writes ``<out>/dataset/`` (train, test), ``<out>/split.json`` (episode ids per split, counts, and the
effective weight of each assistant turn: Halo's VLM SFT trains every assistant turn of a row, and
row ``t`` of an episode repeats turns 1..t).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasets import Dataset, DatasetDict

_KEEP = ("messages", "id", "episode", "task", "seed", "turn", "n_assistant", "n_images")


def _fill_counts(row: dict) -> None:
    """Derive ``n_assistant`` / ``n_images`` from the messages where a row does not carry them (single-question rows)."""
    if "n_assistant" in row and "n_images" in row:
        return
    messages = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
    row.setdefault("n_assistant", sum(m["role"] == "assistant" for m in messages))
    row.setdefault("n_images", sum(isinstance(part, dict) and part.get("type") == "image" for m in messages
                                   if isinstance(m["content"], list) for part in m["content"]))


def _weights(rows: list[dict]) -> dict:
    """How often each distinct assistant turn is trained across the rows of its episode."""
    per_turn: Counter = Counter()
    for row in rows:
        for k in range(1, row["n_assistant"] + 1):
            per_turn[(row["episode"], k)] += 1
    trained = sum(r["n_assistant"] for r in rows)
    by_position: dict[int, list[int]] = defaultdict(list)
    for (_, k), n in per_turn.items():
        by_position[k].append(n)
    return {
        "assistant_turns_trained": trained,
        "distinct_assistant_turns": len(per_turn),
        "mean_repeats": round(trained / max(len(per_turn), 1), 3),
        "mean_repeats_by_turn": {
            k: round(sum(v) / len(v), 2) for k, v in sorted(by_position.items())
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", nargs="+", required=True, help="row files, each optionally =<its val file>")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-phases", default=None, help="comma list; e.g. probe,approach,check")
    p.add_argument(
        "--shuffle",
        action="store_true",
        help="shuffle each split's rows (seeded) so image-heavy rows do not share a preprocessing shard",
    )
    args = p.parse_args()
    keep = set(args.keep_phases.split(",")) if args.keep_phases else None

    def load(path: Path) -> list[dict]:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for r in rows:
            if "messages" in r:
                _fill_counts(r)
        if keep is not None:
            rows = [r for r in rows if "phases" not in r or set(r["phases"]) <= keep]
        return rows

    rng = random.Random(args.seed)
    splits: dict[str, list[dict]] = {"train": [], "test": []}
    record: dict = {"seed": args.seed, "val_frac": args.val_frac, "files": {}}
    for spec in args.rows:
        path, _, val_path = spec.partition("=")
        rows = load(Path(path))
        for r in rows:
            missing = [k for k in _KEEP if k not in r]
            if missing:
                raise SystemExit(f"{path}: row {r.get('id')} lacks {missing}")
        if val_path:
            val_rows = load(Path(val_path))
            val = {r["episode"] for r in val_rows}
            if val & {r["episode"] for r in rows}:
                raise SystemExit(f"{path} and {val_path} share episodes")
            rows = rows + val_rows
        else:
            episodes = sorted({r["episode"] for r in rows})
            val = set(rng.sample(episodes, max(1, round(args.val_frac * len(episodes)))))
        for r in rows:
            splits["test" if r["episode"] in val else "train"].append({k: r[k] for k in _KEEP})
        record["files"][spec] = {
            "rows": len(rows),
            "episodes": len({r["episode"] for r in rows}),
            "val_episodes": sorted(val),
            "train_rows": sum(r["episode"] not in val for r in rows),
            "val_rows": sum(r["episode"] in val for r in rows),
        }
    record["keep_phases"] = sorted(keep) if keep else None
    record["train"] = {"rows": len(splits["train"]), **_weights(splits["train"])}
    record["test"] = {"rows": len(splits["test"]), **_weights(splits["test"])}
    if args.shuffle:
        # Halo's VLM map writes each worker's shard of decoded images as one Arrow array (2 GB cap); contiguous
        # image-heavy rows (8-9 images each) overflow it. The split's membership is already fixed above.
        for rows in splits.values():
            random.Random(args.seed).shuffle(rows)
    record["shuffled"] = args.shuffle
    args.out.mkdir(parents=True, exist_ok=True)
    DatasetDict({k: Dataset.from_list(v) for k, v in splits.items()}).save_to_disk(
        str(args.out / "dataset")
    )
    (args.out / "split.json").write_text(json.dumps(record, indent=1))
    print(
        f"split_done train_rows={record['train']['rows']} test_rows={record['test']['rows']} "
        f"mean_repeats={record['train']['mean_repeats']} out={args.out}"
    )


if __name__ == "__main__":
    main()
