"""Explain the attainable train full-task recovery count from the two published sources."""

import json
from collections import Counter

from intake import BASE, outcome, rows
from split import is_validation


def main():
    stage = BASE / "stage2b"
    chosen = {
        row["id"]
        for row in rows(stage / "train.jsonl.xz")
        if row["rung"] == "full" and row["mix_tag"] in {"v7w-scratch", "v7w2-scratch"}
    }
    w1_approved = set((stage / "approved-v7w.txt").read_text().splitlines())
    passes = set()
    records = []
    report = {}
    for name in ("v7w2", "v7w"):
        source = BASE / (name + "-inputs")
        source_rows = {
            row["episode"]: row
            for row in rows(source / (name + "-rows.xz"))
            if row["rung"] == "full" and not is_validation(row["seed"])
        }
        lengths = {
            row["id"]: row["tokens"] + 1
            for row in json.loads((source / "tokens.json").read_text())["per_row"]
        }
        rejected = set((stage / ("exclude-" + name + ".txt")).read_text().splitlines())
        why = Counter()
        allowed = Counter()
        for native in rows(source / (name + "-records.xz")):
            if (
                native["rung"] != "full"
                or is_validation(native["seed"])
                or not (native.get("summary") or {}).get("settled_success")
                or "wrist_not_lined_up" not in (native.get("events") or [])
                or (name == "v7w" and native["family"] not in {"spell", "clutter", "relative"})
            ):
                continue
            why["native_teacher_count"] += 1
            row = source_rows.get(native["id"])
            if row is None:
                why["no_published_row_" + outcome(native)] += 1
                continue
            why["published"] += 1
            if lengths[row["id"]] > 24_576:
                why["over_token_limit"] += 1
                continue
            if row["unseen_image_readings"] or row["n_images"] > 24:
                why["unseen_image"] += 1
                continue
            rid = row["id"]
            key = name + "-scratch/" + rid
            why["within_token_and_image_caps"] += 1
            if rid in rejected:
                reason = "displaced"
            elif name == "v7w" and rid not in w1_approved:
                reason = "earlier_wrist_decision_failed_or_unverified"
            elif (row["task"], row["seed"]) in passes:
                reason = "duplicate_task_seed"
            else:
                reason = "eligible"
                passes.add((row["task"], row["seed"]))
            included = key in chosen
            assert included == (reason == "eligible"), (key, reason, included)
            records.append(
                {"id": key, "tokens": lengths[rid], "reason": reason, "selected": included}
            )
            allowed[reason] += 1
        report[name] = {"funnel": why, "dispositions_of_in_limit_rows": allowed}
    original_candidates = json.loads((stage / "source-v7w.json").read_text())["source"]
    original_broad = {r["id"]: r for r in original_candidates["negative_pass_examples"]}
    original_strict = {r["id"] for r in original_candidates["strict_examples"]}
    rejected = set((stage / "exclude-v7w.txt").read_text().splitlines())
    reference = {}
    for split in ("train", "validation"):
        baseline = Counter()
        for row in rows(BASE / "stage1" / (split + ".jsonl.xz")):
            if row["mix_tag"] != "v7w-scratch":
                continue
            rid = row["source_id"]
            if rid not in original_broad:
                continue
            for scope in ("all", row["rung"]):
                baseline[scope + "_broad"] += 1
                baseline[scope + "_strict"] += rid in original_strict
                if rid in w1_approved and rid not in rejected:
                    baseline[scope + "_broad_valid_under_2b"] += 1
                    baseline[scope + "_strict_valid_under_2b"] += rid in original_strict
        reference[split] = baseline
    report["stage1_supplement_rechecked"] = reference
    report["distinct_train_full_recoveries"] = len(passes)
    report["decisions"] = records
    dst = stage / "full-recovery-ceiling.json"
    dst.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "decisions"}))


if __name__ == "__main__":
    main()
