"""Read the native target body pose at reset and at each strict recovery's top frame."""

import argparse
import hashlib
import json
import lzma
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

STAGE = Path("runs/frontier-astra/v6c/stage1")
ROOTS = {
    "v7w2-scratch": "teacher-v7w2/scratch/traces",
    "v7w-scratch": "teacher-v7w/scratch/traces",
    "v7-student": "teacher-v7/student/episodes",
}


def fetch(url, token):
    for attempt in range(3):
        try:
            req = Request(url, headers={"Authorization": "Bearer " + token})
            with urlopen(req, timeout=45) as response:
                data = response.read()
            return json.loads(data), hashlib.sha256(data).hexdigest()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def new_wrist_positives(e):
    # The source teacher's preclose rule accepts >=200 pixels between the fingers
    # plus centroid distance <=80 px or distance from midpoint to object mask <=15 px.
    wrist = []
    for native in e["turns"]:
        teacher = native["policy_output"]["teacher"]
        if teacher["phase"] != "wrist_grasp":
            continue
        readings = [x for x in teacher["wrist"] if x["moment"] == "pre_close"]
        if not readings:
            continue
        latest = readings[-1]
        mid = latest.get("mid_to_object_px")
        centre = latest.get("centre_off_px")
        if (
            latest["state"] == "between"
            and mid is not None
            and mid <= 15
            and centre is not None
            and centre > 80
        ):
            assert latest["between_px"] >= 200
            wrist.append(
                {
                    "turn": native["turn"],
                    "centre_off_px": centre,
                    "mid_to_object_px": mid,
                    "between_px": latest["between_px"],
                }
            )
    return wrist


def wrist_only(job, token):
    row, _, witness = job
    episode = row.get("source_episode", row["episode"])
    root = ROOTS[witness["source"]]
    location = f"abc-teacher-v6-0/{root}/{episode}/episode.json"
    e, sha = fetch("https://storage.googleapis.com/" + quote(location, safe="/"), token)
    assert (e["run_id"], e["task"], e["seed"]) == (episode, row["task"], row["seed"])
    ms = json.loads(row["messages"])
    assert len(e["turns"]) == (len(ms) - 1) // 2
    shown = []
    for rule in new_wrist_positives(e):
        t = rule["turn"]
        cell = ms[2 * t]["content"].split("```python\n", 1)[1].rsplit("```", 1)[0]
        assert e["turns"][t - 1]["input_cell"].strip() == cell.strip()
        assert "robot.gripper(**{ARM: 0.0})" in cell
        rule["shown"] = any(
            p["type"] == "image" and p["image"].endswith("_wrist.png")
            for p in ms[2 * t - 1]["content"]
        )
        shown.append(rule)
    return {
        "id": row["id"],
        "task": row["task"],
        "family": row["family"],
        "rung": row["rung"],
        "seed": row["seed"],
        "native_sha256": sha,
        "new_rule": shown,
    }


def measure(job, token):
    row, split, witness = job
    tag = witness["source"]
    episode = row.get("source_episode", row["episode"])
    location = "abc-teacher-v6-0/" + ROOTS[tag] + "/" + episode
    url = "https://storage.googleapis.com/" + quote(location, safe="/") + "/"
    e, esha = fetch(url + "episode.json", token)
    timeline, tsha = fetch(url + "timeline.json", token)
    assert e["run_id"] == episode and e["seed"] == row["seed"] and e["task"] == row["task"]
    assert e["final"]["success_at_end"]
    target = e["turns"][0]["policy_output"]["teacher"]["episode"]["target"]
    positions = timeline["objects"][target["name"]]["pos_m"]
    assert timeline["step"][0] == 0 and timeline["turn"][0] == 0
    reset = positions[0]
    # Verify each recorded source action against the corresponding exported cell.
    ms = json.loads(row["messages"])
    cells = [
        m["content"].split("```python\n", 1)[1].rsplit("```", 1)[0]
        for m in ms
        if m["role"] == "assistant"
    ]
    assert len(cells) == len(e["turns"])
    for cell, native in zip(cells, e["turns"], strict=True):
        assert native["input_cell"].strip() == cell.strip(), (episode, native["turn"])
    wrist = new_wrist_positives(e)
    checks = []
    for turn in sorted(set(witness.get("fresh_turns", [w[2] for w in witness["turns"]]))):
        action = e["turns"][turn - 1]
        prior = e["turns"][turn - 2]
        assert (
            action["turn"] == turn
            and action["seen"]["images"] == prior["observation_after"]["images"]
        )
        frame = next(im for im in reversed(action["seen"]["images"]) if im["camera"] == "top")
        teacher = action["policy_output"]["teacher"]
        truth = next(v for v in teacher["image_truth"] if v["time_s"] == frame["time_s"])
        assert truth["target"]["designator"] == target["designator"]
        assert len([r for r in teacher["readings"] if r["kind"] == "object"]) == 1
        step = action["step_range"][0]
        assert (
            step
            == prior["step_range"][1]
            == prior["observation_after"]["robot_state"]["physics_steps"]
        )
        i = timeline["step"].index(step)
        assert timeline["t"][i] == round(frame["time_s"], 4) and timeline["turn"][i] == turn - 1
        xyz = positions[i]
        checks.append(
            {
                "turn": turn,
                "step": step,
                "reread_time_s": frame["time_s"],
                "reread_xyz_m": xyz,
                "xy_m": math.dist(reset[:2], xyz[:2]),
                "xyz_m": math.dist(reset, xyz),
                "live_top_grid": truth["target"]["uv"],
            }
        )
    return {
        "id": row["id"],
        "split": split,
        "source": tag,
        "native_source": "gs://" + location + "/",
        "episode_sha256": esha,
        "timeline_sha256": tsha,
        "target_name": target["name"],
        "reset_xyz_m": reset,
        "checked_cells": len(cells),
        "reads": checks,
        "new_mask_rule_only_positives": wrist,
    }


def summarize_wrist_rule(results, directory, tag):
    """Report decisions only when the corresponding wrist frame reached the assistant."""
    by_id = {r["id"]: r for r in results}

    def counts(rows):
        shown = [k for r in rows for k in r["new_rule"] if k["shown"]]
        return {
            "episodes": len(rows),
            "shown_positive_decisions_new_rule_only": len(shown),
            "episodes_with_shown_new_rule_only": sum(
                any(k["shown"] for k in r["new_rule"]) for r in rows
            ),
            "missing_frame_decisions_new_rule_only": sum(
                not k["shown"] for r in rows for k in r["new_rule"]
            ),
        }

    def grouped(rows):
        return {
            "all": counts(rows),
            "by_family": {
                f: counts([r for r in rows if r["family"] == f])
                for f in sorted({r["family"] for r in rows})
            },
        }

    report = {"source": grouped(results)}
    for split in ("train", "validation"):
        with lzma.open(directory / (split + ".jsonl.xz"), "rt") as fh:
            selected = [
                by_id[r["source_id"]] for r in map(json.loads, fh) if r.get("mix_tag") == tag
            ]
        report[split] = grouped(selected)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, default=STAGE)
    ap.add_argument("--recovery", type=Path)
    ap.add_argument("--source-rows", type=Path)
    ap.add_argument("--candidate-ids", type=Path)
    ap.add_argument(
        "--broad",
        action="store_true",
        help="Measure all current-view pickup target reads following any negative wrist in settled-pass episodes.",
    )
    ap.add_argument("--exclude-ids", type=Path)
    ap.add_argument(
        "--require-within-1cm",
        action="store_true",
        help="Exit nonzero if any measured native body displacement exceeds 1 cm.",
    )
    ap.add_argument("--output", type=Path)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument(
        "--wrist-rule",
        action="store_true",
        help="Measure only native criterion-only positive decisions in all source rows.",
    )
    ap.add_argument("--wrist-tag", default="v7w2-scratch")
    args = ap.parse_args()
    if args.wrist_rule:
        assert args.source_rows and not args.exclude_ids and not args.candidate_ids
        with lzma.open(args.source_rows, "rt") as fh:
            jobs = [(row, "source", {"source": args.wrist_tag}) for row in map(json.loads, fh)]
    else:
        rec = json.loads((args.recovery or args.directory / "recovery.json").read_text())
        accepted = set(args.candidate_ids.read_text().splitlines()) if args.candidate_ids else None
        jobs = []
        for split, stats in rec.items():
            cohort = "negative_pass_examples" if args.broad else "strict_examples"
            witnesses = {w["id"]: w for w in stats[cohort]}
            if accepted is not None:
                witnesses = {k: w for k, w in witnesses.items() if k in accepted}
            path = args.source_rows or args.directory / (split + ".jsonl.xz")
            with lzma.open(path, "rt") as handle:
                for r in map(json.loads, handle):
                    if r["id"] in witnesses:
                        jobs.append((r, split, witnesses.pop(r["id"])))
            assert not witnesses
    token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    result = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(wrist_only if args.wrist_rule else measure, job, token) for job in jobs
        ]
        for i, future in enumerate(as_completed(futures), start=1):
            result.append(future.result())
            if i % 25 == 0:
                print(f"Verified {i}/{len(jobs)} native episodes", flush=True)
    result.sort(key=lambda r: (r.get("split", "source"), r["id"]))
    dest = args.output or args.directory / (
        "source-rule-only.json" if args.wrist_rule else "displacement-native.json"
    )
    dest.write_text(json.dumps(result, indent=2) + "\n")
    if args.wrist_rule:
        summary = summarize_wrist_rule(result, args.directory, args.wrist_tag)
        dest.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.require_within_1cm or args.exclude_ids:
        assert not args.wrist_rule
        bad = sorted(r["id"] for r in result if any(v["xyz_m"] > 0.01 for v in r["reads"]))
        if args.require_within_1cm and bad:
            raise ValueError(f"{len(bad)} native rows exceed 1 cm, including {bad[0]}")
    if args.exclude_ids:
        temp = args.exclude_ids.with_suffix(".tmp")
        temp.write_text("".join(f"{k}\n" for k in bad))
        temp.replace(args.exclude_ids)
        print(f"Excluded {len(bad)} native rows with reset-to-read XYZ displacement > 1 cm")
    print(f"Checked {len(result)} native episodes")


if __name__ == "__main__":
    main()
