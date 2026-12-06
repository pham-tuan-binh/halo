"""Join model-facing pickup heights to each episode's raw, pre-action teacher target height."""

import argparse
import hashlib
import json
import lzma
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

HEIGHT_PHRASE = re.compile(
    r"(?:I estimate its height at |It looks about |I judge its top at about |"
    r"estimated object height of |top at about |Near the object's top \()([0-9.]+) cm",
    re.I,
)


def input_rows(path):
    with lzma.open(path, "rt") if path.suffix == ".xz" else path.open() as fp:
        yield from map(json.loads, fp)


def source_records(root, v7):
    result = {}
    for path in sorted(root.glob("*.jsonl")) + sorted(v7.glob("v7-*-records.xz")):
        tag = path.name.removesuffix("-records.xz") if path.suffix == ".xz" else path.stem
        if not tag.startswith(("v7-", "v6b-")):
            tag = "v6-" + tag
        for src in input_rows(path):
            teacher = src.get("teacher") or {}
            target = teacher.get("target") or {}
            if target.get("top_z_m") is not None:
                result[tag, src["id"]] = (
                    src["task"],
                    src["seed"],
                    teacher["style"]["names"]["height"],
                    target["top_z_m"],
                    src["reading_source"],
                    src["noise_scale"],
                )
    return result


def replay_record(root, row, cells):
    # v6b-v5 stores its upstream recording ID. Confirm both original action cells before
    # using their source height. Distinct teacher runs sometimes reused the same ID.
    name = row["episode"]
    for stage in ("scratch-c3", "carried-c3", "student-c3"):
        path = root / stage / "episodes" / name / "episode.json"
        if not path.is_file():
            continue
        trace = json.loads(path.read_text())
        original = trace["turns"]
        shared = min(2, len(cells), len(original))
        if shared == 0 or not all(
            cells[i].strip() == original[i]["input_cell"].strip() for i in range(shared)
        ):
            continue
        first = original[0]["policy_output"]["teacher"]["episode"]
        raw = first["target"]["top_z_m"]
        assert trace["run_id"] == name
        for turn in original[:shared]:
            for reading in turn["policy_output"]["teacher"]["readings"]:
                if reading["kind"] == "height":
                    assert reading["truth"] == [raw]
        return (
            trace["task"],
            trace["seed"],
            first["style"]["names"]["height"],
            raw,
            first["reading_source"],
            first["noise_scale"],
        )
    return None


def measure(row, records, v5):
    replies = [m["content"] for m in json.loads(row["messages"]) if m["role"] == "assistant"]
    cells = [r.partition("```python\n")[2].rsplit("```", 1)[0] for r in replies]
    source = records.get((row["mix_tag"], row["episode"]))
    if row["mix_tag"] == "v6b-v5":
        source = replay_record(v5, row, cells)
    if source is None:
        return None, "missing raw source"
    task, seed, var, raw, source_kind, noise = source
    assert (task, seed) == (row["task"], row["seed"]), row["id"]
    if source_kind != "true" or noise != 0:
        return None, "not exact mode"
    # est_height is the rewritten goal-stop name; other sources use their recorded style.
    literal = re.compile(rf"^(?:{re.escape(var)}|est_height) = (\d+(?:\.\d+)?)(?:\s*#.*)?$", re.M)
    values = {float(v) for cell in cells for v in literal.findall(cell)}
    if not values:
        return None, "no model-facing pickup-height literal"
    assert len(values) == 1, (row["id"], values)
    label = values.pop()
    prose = [float(h) / 100 for r in replies for h in HEIGHT_PHRASE.findall(r.partition("```")[0])]
    expected = max(0.010, round(raw * 200) / 200)
    return {
        "id": row["id"],
        "raw_m": raw,
        "label_m": label,
        "expected_m": expected,
        "absolute_error_mm": 1000 * abs(label - raw),
        "prose_labels": len(prose),
        "prose_agrees": all(math.isclose(label, h, rel_tol=0, abs_tol=1e-9) for h in prose),
    }, "measured"


def stats(entries, reasons):
    out = {"source_counts": dict(reasons)}
    if not entries:
        return out
    errors = sorted(e["absolute_error_mm"] for e in entries)
    out.update(
        rows=len(entries),
        rounded_or_floor_matches=sum(e["label_m"] == e["expected_m"] for e in entries),
        raw_below_rounding_bound=sum(e["raw_m"] < 0.0075 for e in entries),
        raw_within_2_5mm=sum(x <= 2.5 + 1e-9 for x in errors),
        rows_with_height_prose=sum(e["prose_labels"] > 0 for e in entries),
        rows_prose_disagrees=sum(not e["prose_agrees"] for e in entries),
        error_mm={
            "mean": mean(errors),
            "median": median(errors),
            "p95_nearest_rank": errors[math.ceil(0.95 * len(errors)) - 1],
            "max": errors[-1],
        },
        largest=max(entries, key=lambda e: e["absolute_error_mm"]),
    )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--v6-records", type=Path, default=Path("data/teacher-v6b/records"))
    ap.add_argument("--v7-records", type=Path, default=Path("runs/frontier-astra/v6c/revised"))
    ap.add_argument("--v5", type=Path, default=Path("data/teacher-v5"))
    args = ap.parse_args()
    records = source_records(args.v6_records, args.v7_records)
    report = {}
    for split in ("train", "validation"):
        path = args.directory / (split + ".jsonl.xz")
        groups = defaultdict(list)
        hist = defaultdict(Counter)
        for row in input_rows(path):
            if row["row_kind"] != "episode":
                continue
            entry, reason = measure(row, records, args.v5)
            for tag in ("all", row["mix_tag"]):
                hist[tag][reason] += 1
                if entry:
                    groups[tag].append(entry)
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        report[split] = {"sha256": sha, "stages": {k: stats(groups[k], v) for k, v in hist.items()}}
        print(split, report[split]["stages"]["all"], flush=True)
    (args.directory / "height-audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
