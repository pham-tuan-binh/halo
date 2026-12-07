"""Read the native target body pose at reset and at each strict recovery's top frame."""

import hashlib
import json
import lzma
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

STAGE = Path("runs/frontier-astra/v6c/stage1")
ROOTS = {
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
    checks = []
    for turn in sorted({w[2] for w in witness["turns"]}):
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
    }


def main():
    rec = json.loads((STAGE / "recovery.json").read_text())
    jobs = []
    for split, stats in rec.items():
        witnesses = {w["id"]: w for w in stats["strict_examples"]}
        with lzma.open(STAGE / (split + ".jsonl.xz"), "rt") as handle:
            for r in map(json.loads, handle):
                if r["id"] in witnesses:
                    jobs.append((r, split, witnesses.pop(r["id"])))
        assert not witnesses
    token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    with ThreadPoolExecutor(max_workers=12) as pool:
        result = list(pool.map(lambda job: measure(job, token), jobs))
    dest = STAGE / "displacement-native.json"
    dest.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Confirmed native poses for {len(result)} episodes")


if __name__ == "__main__":
    main()
