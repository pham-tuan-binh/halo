"""Cross-check the final seed split, benchmark items and physical trace overlap."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from intake import BASE, rows
from split import is_validation
from verify_provenance import trace_observations


def main():
    stage = BASE / "stage2"
    source = BASE / "v7w2-inputs/v7w2-rows.xz"
    excluded = set((BASE / "v7w2-inputs/exclude-strict.txt").read_text().splitlines())
    groups = defaultdict(list)
    native_rows = set()
    for r in rows(source):
        groups[r["task"], r["seed"]].append(r["id"])
        native_rows.add(r["id"])
    prior_flagged = {
        r["id"].removeprefix("v7w-scratch/"): r["id"]
        for r in json.loads((BASE / "stage1/displacement-native.json").read_text())
        if any(p["xyz_m"] > 0.01 for p in r["reads"])
    }
    benchmarks = [
        Path("data/teacher-v5/scratch-c3/contamination/eval/eval.jsonl"),
        Path("data/teacher-v5/scratch-c3/contamination/heldout/heldout.jsonl"),
        Path("runs/smoke27/data/eval/eval.jsonl"),
        *sorted(Path("runs/gemma-v6c/judged-cap20/judged/step2678-merged/items").glob("*/*.jsonl")),
    ]
    assert len(benchmarks) == 6
    suite = {(r["task"], r["seed"]) for path in benchmarks for r in rows(path)}
    overlaps = Counter()
    selected = set()
    selected_pairs = set()
    traces = defaultdict(list)
    counts = Counter()
    for split in ("train", "validation"):
        for row in rows(stage / (split + ".jsonl.xz")):
            pair = row["task"], row["seed"]
            assert is_validation(pair[1]) == (split == "validation"), row["id"]
            assert pair not in suite and 0 <= pair[1] < 10_000, row["id"]
            assert row["n_images"] <= 24 and not row.get("unseen_image_readings")
            assert row["mix_tag"] != "v7w-scratch"
            if row["row_kind"] != "episode" or pair not in groups:
                continue
            states = tuple(
                hashlib.sha256(s.encode()).digest()
                for s in trace_observations(json.loads(row["messages"]))
            )
            new = row["mix_tag"] == "v7w2-scratch"
            for other_new, other, old_states in traces[pair]:
                if not (new or other_new):
                    continue
                if not old_states or not states:
                    overlaps["pairs_with_single_turn_and_no_post_state_in_transcript"] += 1
                    continue
                n = min(len(states), len(old_states))
                if states[:n] == old_states[:n]:
                    raise ValueError(
                        f"Matched every shared post-action state: {other} and {row['id']}"
                    )
                overlaps["pairs_with_distinct_recorded_post_action_state"] += 1
            traces[pair].append((new, row["id"], states))
            if new:
                assert row["source_id"] not in excluded
                assert row["source_id"] not in selected
                selected.add(row["source_id"])
                selected_pairs.add(pair)
                counts[split] += 1
    report = {
        "sha256": json.loads((stage / "build.json").read_text())["sha256"],
        "benchmark_files": {str(path): sum(1 for _ in rows(path)) for path in benchmarks},
        "benchmark_distinct_task_seeds": len(suite),
        "benchmark_pair_hits": 0,
        "explicit_seed_assignment_mismatches": 0,
        "v7w2_exported_rows": len(native_rows),
        "v7w2_exported_distinct_task_seed_pairs": len(groups),
        "v7w2_selected_rows": counts,
        "v7w2_selected_distinct_task_seed_pairs": len(selected_pairs),
        "shared_seed_task_cross_stage_and_within_v7w2": overlaps,
        "stage1_displaced_row_ids": sorted(prior_flagged),
        "stage1_displaced_ids_in_v7w2_raw": sorted(native_rows & prior_flagged.keys()),
        "stage1_displaced_ids_in_v7w2_selected": sorted(selected & prior_flagged.keys()),
    }
    (stage / "split-crosscheck.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
