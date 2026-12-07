"""Join each strict recovery to a verified metric measurement for its re-read frame."""

import hashlib
import json
from collections import Counter
from pathlib import Path

STAGE = Path("runs/frontier-astra/v6c/stage1")
THRESHOLD_M = 0.01


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    witness_path = STAGE / "recovery.json"
    recovery = json.loads(witness_path.read_text())
    native_path = STAGE / "student-displacement/measurements.json"
    replay_path = STAGE / "displacement-pinned.jsonl"
    expected = {
        (split, e["id"]): sorted({turns[2] for turns in e["turns"]})
        for split, data in recovery.items()
        for e in data["strict_examples"]
    }
    archive_path = STAGE / "displacement-native.json"
    archive = {(r["split"], r["id"]): r for r in json.loads(archive_path.read_text())}
    assert archive.keys() == expected.keys()
    measurements = {}
    for line in replay_path.read_text().splitlines():
        row = json.loads(line)
        key = row["split"], row["id"]
        assert row["verified"] and key not in measurements, key
        measurements[key] = [
            {
                "turn": f["turn"],
                "xy_m": f["displacement_xy_m"],
                "xyz_m": f["displacement_xyz_m"],
                "pixel_distance_to_mask": f["label_to_visible_target_px"],
                "visible_pixels": f["visible_target_pixels"],
                "live_top_grid": f["live_top_grid"],
                "method": "verified replay",
            }
            for f in row["fresh"]
        ]
    for row in json.loads(native_path.read_text())["examples"]:
        key = row["split"], row["id"]
        assert row["definitely_under_1cm_xyz"] and row["definitely_under_1cm_xy"], key
        measurements.setdefault(key, []).append(
            {
                "turn": row["reread_turn"],
                "xy_m": row["replay"]["semantic_distance_xy_m"],
                "xyz_m": row["replay"]["semantic_distance_xyz_m"],
                "method": "restored replay checked against archived body timeline",
            }
        )
    assert measurements.keys() == expected.keys()
    counts = {s: Counter() for s in recovery}
    flagged = []
    for (split, row_id), observations in sorted(measurements.items()):
        assert sorted(f["turn"] for f in observations) == expected[split, row_id], row_id
        z = max(f["xyz_m"] for f in observations)
        xy = max(f["xy_m"] for f in observations)
        native = archive[split, row_id]["reads"]
        assert sorted(f["turn"] for f in native) == expected[split, row_id]
        for f in observations:
            recorded = next(n for n in native if n["turn"] == f["turn"])
            if "live_top_grid" in f:
                assert f["live_top_grid"] == recorded["live_top_grid"], row_id
            f["native_body_xyz_m"] = recorded["xyz_m"]
            f["native_body_xy_m"] = recorded["xy_m"]
        native_xyz = max(f["xyz_m"] for f in native)
        native_xy = max(f["xy_m"] for f in native)
        c = counts[split]
        c["native_body_over_1cm_xyz"] += native_xyz > THRESHOLD_M
        c["native_body_over_1cm_xy"] += native_xy > THRESHOLD_M
        c["strict_episodes"] += 1
        c["over_1cm_xyz"] += z > THRESHOLD_M
        c["over_1cm_xy"] += xy > THRESHOLD_M
        if max(z, native_xyz) > THRESHOLD_M:
            flagged.append({"id": row_id, "split": split, "re_reads": observations})
        for f in observations:
            if f["method"] == "verified replay":
                c["mask_frames_checked"] += 1
                c["point_on_visible_target"] += f["pixel_distance_to_mask"] == 0
                c["target_invisible"] += f["visible_pixels"] == 0
    report = {
        "threshold_m": THRESHOLD_M,
        "definition": "Net target displacement from reset to the pre-action observation at each strict re-read. Count each episode once if any such frame exceeds the threshold.",
        "counts": counts,
        "flagged": flagged,
        "input_hashes": {
            str(p.relative_to(STAGE)): sha(p)
            for p in (witness_path, native_path, replay_path, archive_path)
        },
    }
    (STAGE / "displacement-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
