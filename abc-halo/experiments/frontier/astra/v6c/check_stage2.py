"""Cross-check the final seed split, benchmark items and physical trace overlap."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from intake import BASE, digest, outcome, rows
from split import is_validation
from verify_provenance import trace_observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("stage2", "stage2b"), default="stage2")
    args = parser.parse_args()
    stage = BASE / args.stage
    tags = ["v7w2", "v7w"] if args.stage == "stage2b" else ["v7w2"]
    excluded = set((BASE / "v7w2-inputs/exclude-strict.txt").read_text().splitlines())
    groups = defaultdict(list)
    native_rows = defaultdict(set)
    outcomes = {}
    for tag in tags:
        directory = BASE / (tag + "-inputs")
        for r in rows(directory / (tag + "-rows.xz")):
            groups[r["task"], r["seed"]].append((tag, r["id"]))
            native_rows[tag].add(r["id"])
        if args.stage == "stage2b":
            for record in rows(directory / (tag + "-records.xz")):
                outcomes[tag, record["id"]] = (
                    outcome(record),
                    "wrist_not_lined_up" in (record.get("events") or []),
                )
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
    broad = Counter()
    broad_seeds = defaultdict(set)
    selected_ids = defaultdict(set)
    for split in ("train", "validation"):
        for row in rows(stage / (split + ".jsonl.xz")):
            pair = row["task"], row["seed"]
            assert is_validation(pair[1]) == (split == "validation"), row["id"]
            assert pair not in suite and 0 <= pair[1] < 10_000, row["id"]
            assert row["n_images"] <= 24 and not row.get("unseen_image_readings")
            if args.stage == "stage2":
                assert row["mix_tag"] != "v7w-scratch"
            if row["row_kind"] != "episode" or pair not in groups:
                continue
            states = tuple(
                hashlib.sha256(s.encode()).digest()
                for s in trace_observations(json.loads(row["messages"]))
            )
            tag = row["mix_tag"].removesuffix("-scratch")
            new = tag in tags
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
                rid = row["source_id"]
                assert rid in native_rows[tag] and pair not in selected_pairs, row["id"]
                if tag == "v7w2":
                    assert rid not in excluded
                else:
                    assert rid not in prior_flagged, row["id"]
                assert row["id"] not in selected
                selected.add(row["id"])
                selected_ids[tag].add(rid)
                selected_pairs.add(pair)
                counts[split, tag] += 1
                if args.stage == "stage2b":
                    result, negative = outcomes[tag, row["source_episode"]]
                    assert result == "success", row["id"]
                    assert tag != "v7w" or negative, row["id"]
                    if negative:
                        broad[split, tag, row["rung"]] += 1
                        broad_seeds[split].add(row["seed"])
    report = {
        "sha256": json.loads((stage / "build.json").read_text())["sha256"],
        "benchmark_files": {str(path): sum(1 for _ in rows(path)) for path in benchmarks},
        "benchmark_distinct_task_seeds": len(suite),
        "benchmark_pair_hits": 0,
        "explicit_seed_assignment_mismatches": 0,
        "exported_rows": {tag: len(ids) for tag, ids in native_rows.items()},
        "exported_distinct_task_seed_pairs": len(groups),
        "selected_rows": {"/".join(key): n for key, n in sorted(counts.items())},
        "selected_distinct_task_seed_pairs": len(selected_pairs),
        "shared_seed_task_cross_stage_and_within_additions": overlaps,
        "added_teacher_negative_then_pass": {"/".join(key): n for key, n in sorted(broad.items())},
        "added_negative_then_pass_distinct_seeds": {
            s: len(seeds) for s, seeds in broad_seeds.items()
        },
        "stage1_displaced_row_ids": sorted(prior_flagged),
        "stage1_displaced_ids_in_v7w2_raw": sorted(native_rows["v7w2"] & prior_flagged.keys()),
        "stage1_displaced_ids_in_v7w2_selected": sorted(
            selected_ids["v7w2"] & prior_flagged.keys()
        ),
    }
    assert report["sha256"] == {
        split + ".jsonl.xz": digest(stage / (split + ".jsonl.xz"))
        for split in ("train", "validation")
    }
    (stage / "split-crosscheck.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
