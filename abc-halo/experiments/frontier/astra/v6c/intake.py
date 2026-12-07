"""Append eligible executed wrist-recovery examples to the accepted base."""

import argparse
import hashlib
import json
import lzma
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from split import is_validation
from verify_content import audit
from verify_provenance import trace_observations

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from make_teacher_dataset import _REAL_ATTEMPT, checks_before_close, outcome  # noqa: E402

BASE = Path("runs/frontier-astra/v6c")
HELD = {
    "train": "3e2d64ef6ec47849b1c24d54559abe1cfe07f4a04d0c8239acf34c646597c721",
    "validation": "e783eec40f62ec395576a8d410617b28a20dfae53347e6e70606a5423e51ed7e",
}


def rows(path):
    with lzma.open(path, "rt") if path.suffix == ".xz" else path.open() as handle:
        yield from map(json.loads, handle)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def normalize_images(row, tag, source_root):
    messages = json.loads(row["messages"])
    for msg in messages:
        if isinstance(msg["content"], list):
            for part in msg["content"]:
                if part["type"] == "image":
                    rel = Path(part["image"]).relative_to(source_root)
                    assert ".." not in rel.parts
                    part["image"] = str(Path("/MIX/images") / tag / rel)
    row["messages"] = json.dumps(messages, ensure_ascii=False)


def rank(row):
    return hashlib.sha256(row["id"].encode()).digest()


def write_mixed_splits(out, added, held_counts, held_ids):
    pool = defaultdict(list)
    for r in rows(Path("data/gemma-warm/train.jsonl")):
        if (
            r["row_kind"] == "perception"
            and r["sdk_profile"] == "minimal_v2_unaided"
            and not r.get("redacted")
            and not r.get("unseen_image_readings")
            and r["id"] not in held_ids
            and 0 <= r["seed"] < 10000
            and r["tokens_exact"] + 1 <= 24576
        ):
            pool["validation" if is_validation(r["seed"]) else "train"].append(r)
    by_split = {}
    hashes = {}
    for split in HELD:
        new_rows = sorted(added[split], key=lambda r: r["id"])
        qa = (
            round((held_counts[split]["episode"] + len(new_rows)) * 0.35 / 0.65)
            - held_counts[split]["perception"]
        )
        questions = sorted(pool[split], key=rank)[:qa]
        assert len(questions) == qa and qa >= 0
        counts = Counter(r["family"] + "/" + r["rung"] for r in new_rows)
        for r in questions:
            r.update(mix_tag="gwarm", mix_source="gemma-warm/additional-perception")
            normalize_images(r, "gwarm", "abc-halo/data/gemma-warm/images")
        dest = out / (split + ".jsonl.xz")
        temp = dest.with_suffix(".tmp")
        # Concatenated XZ streams preserve every original base row and its order.
        shutil.copyfile(BASE / "executed" / dest.name, temp)
        with lzma.open(temp, "at", preset=2) as f:
            for r in new_rows + questions:
                assert r["id"] not in held_ids
                held_ids.add(r["id"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        temp.replace(dest)
        by_split[split] = {
            "stage_rows": len(new_rows),
            "additional_perception": qa,
            "stage_by_family_rung": counts,
            "base_rows": sum(held_counts[split].values()),
        }
        hashes[dest.name] = digest(dest)
    return by_split, hashes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("v7w", "v7w2", "v7w2b"), default="v7w")
    ap.add_argument(
        "--provisional",
        action="store_true",
        help="Measure v7w2 before applying its strict displacement exclusions.",
    )
    args = ap.parse_args()
    stage = args.stage
    if stage == "v7w2b":
        from intake_recovery import intake_stage2b  # noqa: PLC0415

        return intake_stage2b(args.provisional)
    tag = stage + "-scratch"
    inputs = BASE / (stage + "-inputs")
    second_stage = stage == "v7w2"
    if args.provisional and not second_stage:
        ap.error("--provisional applies only to v7w2")
    out = BASE / ("stage2" if second_stage else "stage1")
    families = {"spell", "relative", "clutter"}
    if second_stage:
        families.update(("handover", "bottles"))
    exclusion_file = inputs / "exclude-strict.txt"
    exclusions = set()
    exclusion_digest = None
    if second_stage and not args.provisional:
        exclusion_bytes = exclusion_file.read_bytes()
        exclusions = {s.strip() for s in exclusion_bytes.decode("utf-8").splitlines() if s.strip()}
        exclusion_digest = hashlib.sha256(exclusion_bytes).hexdigest()
    out.mkdir(exist_ok=True)
    source_file = inputs / (stage + "-rows.xz")
    record_file = inputs / (stage + "-records.xz")
    records = {r["id"]: r for r in rows(record_file)}
    tokens = {
        r["id"]: r["tokens"] for r in json.loads((inputs / "tokens.json").read_text())["per_row"]
    }
    incoming = list(rows(source_file))
    assert len(tokens) == len(incoming) == len({r["id"] for r in incoming})
    incoming_episodes = {r["episode"] for r in incoming}
    if unknown := exclusions - {r["id"] for r in incoming}:
        raise ValueError(f"Unknown native strict-displacement exclusion {min(unknown)!r}")
    known = defaultdict(list)
    held_ids = set()
    held_counts = defaultdict(Counter)
    for split, checksum in HELD.items():
        base = BASE / "executed" / (split + ".jsonl.xz")
        assert digest(base) == checksum
        for r in rows(base):
            held_ids.add(r["id"])
            held_counts[split][r["row_kind"]] += 1
            if r["row_kind"] == "episode" and r["episode"] in incoming_episodes:
                known[r["episode"]].append(trace_observations(json.loads(r["messages"])))
    dispositions = Counter()
    flagged = Counter()
    successes = defaultdict(list)
    failures = defaultdict(list)
    source_root = Path("/home/gcpuser/abc-runs") / ("teacher-" + stage) / "scratch/sft/images"
    for row in incoming:
        native = records[row["episode"]]
        assert (native["seed"], native["task"]) == (row["seed"], row["task"])
        if row["id"] in exclusions:
            dispositions["strict recovery excluded by native displacement audit"] += 1
            continue
        if not 0 <= row["seed"] < 10000:
            raise ValueError(f"Unexpected input seed for {row['id']}")
        kind = outcome(native)
        if row["family"] not in families:
            dispositions["family deferred"] += 1
            continue
        if (
            row["sdk_profile"] != "minimal_v2_unaided"
            or row["redacted"]
            or row["unseen_image_readings"]
        ):
            dispositions["aided, redacted or unseen images"] += 1
            continue
        if tokens[row["id"]] + 1 > 24576:
            dispositions["runtime token limit"] += 1
            continue
        if checks_before_close(native) >= 6:
            dispositions["at least six checks before close"] += 1
            continue
        if kind != "success" and not (
            kind == "honest_failure"
            and any(w in (native.get("done_message") or "") for w in _REAL_ATTEMPT)
        ):
            dispositions["other outcome or no demonstrated attempt"] += 1
            continue
        row.update(
            mix_tag=tag,
            mix_source="teacher-" + stage + "/scratch/sft-c3",
            tokens_exact=tokens[row["id"]],
            source_episode=row["episode"],
            source_id=row["id"],
        )
        normalize_images(row, tag, source_root)
        states = trace_observations(json.loads(row["messages"]))
        if any(
            all(a == b for a, b in zip(prior, states, strict=False))
            for prior in known[row["episode"]]
        ):
            dispositions["same post-action states across shared held prefix"] += 1
            continue
        row["id"] = tag + "/" + row["source_id"]
        row["episode"] = tag + "/" + row["source_episode"]
        bad = {}
        audit(row, Counter(), bad)
        if bad:
            dispositions["standing content findings"] += 1
            flagged.update(bad.keys())
            continue
        split = "validation" if is_validation(row["seed"]) else "train"
        group = split, row["rung"], row["family"]
        (successes if kind == "success" else failures)[group].append(row)

    added = defaultdict(list)
    for group in successes.keys() | failures.keys():
        split = group[0]
        failed_rows = sorted(failures[group], key=rank)
        keep = min(len(failed_rows), len(successes[group]) // 10)
        added[split].extend(successes[group] + failed_rows[:keep])
        dispositions["give-ups above source share"] += len(failed_rows) - keep
        dispositions["kept success"] += len(successes[group])
        dispositions["kept honest failure"] += keep
    assert sum(dispositions.values()) == len(incoming)
    if args.provisional:
        source_ids = sorted(r["source_id"] for part in added.values() for r in part)
        candidate = out / "provisional-source-rows.txt"
        temp = candidate.with_suffix(".tmp")
        temp.write_text("".join(i + "\n" for i in source_ids))
        temp.replace(candidate)
        print(f"{len(source_ids)} native rows eligible for the displacement audit")
        return
    by_split, hashes = write_mixed_splits(out, added, held_counts, held_ids)
    result = {
        "base": HELD,
        "sha256": hashes,
        "sources": {p.name: digest(p) for p in (source_file, record_file, inputs / "tokens.json")},
        "dispositions": dispositions,
        "content_findings_in_rejected_rows": flagged,
        "splits": by_split,
    }
    if second_stage:
        result["provisional"] = args.provisional
        if not args.provisional:
            if digest(exclusion_file) != exclusion_digest:
                raise ValueError("Displacement exclusions changed while building")
            result["sources"][exclusion_file.name] = exclusion_digest
            result["excluded_native_rows"] = len(exclusions)
    (out / "build.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
