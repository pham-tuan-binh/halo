"""Evaluate the W2 pre-close rule on native W1 scratch images and verified physics replays."""

import argparse
import hashlib
import json
import lzma
import multiprocessing as mp
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from common import user_text
from displacement import STATE, motion_result
from native_displacement import fetch
from recovery import DIRECT_CLOSE

ROOT = Path("runs/frontier-astra/v6c")
OUT = ROOT / "stage2b"
SRC = ROOT / "v7w-inputs"


def rows(p):
    with lzma.open(p, "rt") as f:
        yield from map(json.loads, f)


def wrist_union(v):
    """None means that the missing W1 midpoint measurement could change the answer."""
    if v["between_px"] < 200:
        return False
    if v.get("centre_off_px") is not None and v["centre_off_px"] <= 80:
        return True
    if "mid_to_object_px" in v:
        return v["mid_to_object_px"] <= 15
    return None


def candidates():
    old = {
        r["source_id"]
        for split in ("train", "validation")
        for r in rows(ROOT / "stage1" / f"{split}.jsonl.xz")
        if r["mix_tag"] == "v7w-scratch"
    }
    records = {r["id"]: r for r in rows(SRC / "v7w-records.xz")}
    selected = {}
    for row in rows(SRC / "v7w-rows.xz"):
        rec = records[row["episode"]]
        if (
            row["family"] not in ("relative", "clutter", "spell")
            or not rec["summary"]["settled_success"]
        ):
            continue
        messages = json.loads(row["messages"])
        wrists = [i for i, phase in enumerate(rec["phases"], 1) if phase == "wrist_grasp"]
        if not any(
            not DIRECT_CLOSE.search(messages[2 * i]["content"].split("```python")[1])
            for i in wrists
        ):
            continue
        selected[row["id"]] = (row, rec, row["id"] in old)
    return selected


def source(job, token):
    row, rec, old = job
    url = f"https://storage.googleapis.com/abc-teacher-v6-0/teacher-v7w/scratch/traces/{row['episode']}/episode.json"
    native, sha = fetch(url, token)
    arm = rec["teacher"]["arm"]
    assert native["run_id"] == row["episode"] and native["final"]["settled_success"]
    msgs = json.loads(row["messages"])
    observations = []
    for i, (phase, t) in enumerate(zip(rec["phases"], native["turns"], strict=True), 1):
        cell = msgs[2 * i]["content"].split("```python\n", 1)[1].rsplit("```", 1)[0].strip()
        assert cell == t["input_cell"].strip()
        if phase != "wrist_grasp":
            continue
        teacher = t["policy_output"]["teacher"]
        v = teacher["wrist"][-1]
        assert v["moment"] == "pre_close" and teacher["phase"] == phase
        trace_frames = [p for p in t["seen"]["images"] if p["camera"] == arm + "_wrist"]
        frame = trace_frames[-1] if trace_frames else None
        before = (
            native["turns"][i - 2]["observation_after"] if i > 1 else native["reset"]["observation"]
        )
        assert before["images"] == t["seen"]["images"]
        at_decision = frame is not None and frame["time_s"] == before["robot_state"]["time_s"]
        shown = at_decision and any(
            p["type"] == "image" and p["image"].endswith("/" + frame["path"])
            for p in msgs[2 * i - 1]["content"]
        )
        close = bool(DIRECT_CLOSE.search(cell))
        assert (v["state"] == "between") == close, (row["id"], i)
        assert (v["between_px"] >= 200 and v.get("centre_off_px", 1e6) <= 80) == close
        observations.append(
            {
                "turn": i,
                "frame": frame["path"] if frame else None,
                "frame_time_s": frame["time_s"] if frame else None,
                "decision_time_s": before["robot_state"]["time_s"],
                "shown": shown,
                "close": close,
                "native": v,
                "union": wrist_union(v),
            }
        )
    return {
        "id": row["id"],
        "old_stage1": old,
        "family": row["family"],
        "native_sha256": sha,
        "checks": observations,
    }


def replay(job):
    row, rec, _, audit = job
    from abc_rl.env import AbcCodeEnv, EnvConfig
    from abc_rl.policies.text import format_robot_state
    from abc_rl.tasks import get_task
    from abc_rl.teacher import get_interface
    from abc_rl.teacher.privileged import Oracle, attach_full_task_plan
    from abc_rl.teacher.visibility import wrist_view

    iface = get_interface(rec["interface"])
    task = get_task(row["task"])
    env = AbcCodeEnv(
        EnvConfig(
            sdk_profile=iface.sdk_profile,
            image_size=iface.image_size,
            auto_views=("top",),
            sandbox="subprocess",
            record_video=False,
            perturbation=rec["perturbation"],
            end_on_success=False,
            execution_offset_m=rec.get("execution_offset_m", 0),
        )
    )
    output = {"id": row["id"], "decisions": []}
    try:
        obs, _ = env.reset(task.name, row["seed"], replace(task.default_limits, max_turns=20))
        if task.rung is None:
            attach_full_task_plan(env)
        target = Oracle(env).target()
        assert target.name == rec["teacher"]["target"]["name"]
        msgs = json.loads(row["messages"])
        by_turn = {c["turn"]: c for c in audit["checks"] if c["union"] is None}
        last = max(by_turn)
        for i in range(1, last + 1):
            text = user_text(msgs[2 * i - 1])
            if format_robot_state(obs.robot_state) != STATE.search(text)[0]:
                raise ValueError(f"robot state mismatch at {i}")
            if i > 1 and motion_result(obs.feedback) != motion_result(
                text.split("# Robot state")[0]
            ):
                raise ValueError(f"motion feedback mismatch at {i}")
            if i in by_turn:
                prior = by_turn[i]["native"]
                now = wrist_view(env.backend, target.name, rec["teacher"]["arm"])
                # The replay must recover the archived segmentation statistics at this exact
                # decision before its newly computed fingertip-to-mask distance is admissible.
                for key in (
                    "px",
                    "between_px",
                    "fingers_seen",
                    "target_px",
                    "mid_px",
                    "tips_px",
                    "centre_off_px",
                ):
                    if now.get(key) != prior.get(key):
                        raise ValueError(f"native wrist segmentation mismatch at {i}: {key}")
                output["decisions"].append(
                    {
                        "turn": i,
                        "mid_to_object_px": now["mid_to_object_px"],
                        "union": wrist_union(now),
                    }
                )
                if wrist_union(now) != by_turn[i]["close"]:
                    break
            if i < last:
                cell = msgs[2 * i]["content"].split("```python\n", 1)[1].rsplit("```", 1)[0]
                obs, _, ended, capped, _ = env.step(cell)
                if ended or capped:
                    raise ValueError(f"ended early at {i}")
        offsets = [[round(x, 4), round(y, 4)] for x, y in env.backend.execution_offsets]
        if offsets != rec.get("execution_offsets", [])[: len(offsets)]:
            raise ValueError("execution offsets differ")
        output["verified"] = True
    except Exception as exc:
        output.update(verified=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        env.close()
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("source", "replay", "approve", "final"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--candidate-ids", type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    snapshot = OUT / "w1-wrist-native.jsonl"
    reruns = OUT / "w1-wrist-replay.jsonl"
    if args.mode == "source":
        candidates_by_id = candidates()
        token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
        temp = snapshot.with_suffix(".tmp")
        with ThreadPoolExecutor(args.workers) as pool, temp.open("w") as f:
            for r in pool.map(lambda j: source(j, token), candidates_by_id.values()):
                f.write(json.dumps(r) + "\n")
        temp.replace(snapshot)
        return
    source_rows = {r["id"]: r for r in map(json.loads, snapshot.open())}
    if args.mode == "final":
        approved = set((OUT / "approved-v7w.txt").read_text().splitlines())
        parts = {}
        for split in ("train", "validation"):
            counts = Counter()
            for row in rows(OUT / f"{split}.jsonl.xz"):
                if row["mix_tag"] != "v7w-scratch":
                    continue
                rid = row["source_id"]
                assert rid in approved, rid
                r = source_rows[rid]
                counts["episodes"] += 1
                counts["previously_selected" if r["old_stage1"] else "newly_selected"] += 1
                counts["family_" + r["family"]] += 1
                counts["preclose_positive"] += sum(c["close"] for c in r["checks"])
                counts["preclose_negative"] += sum(not c["close"] for c in r["checks"])
                counts["preclose_rerendered"] += sum(c["union"] is None for c in r["checks"])
            parts[split] = counts
        (OUT / "w1-final-wrist-summary.json").write_text(json.dumps(parts, indent=2) + "\n")
        print(json.dumps(parts))
        return
    ids = (
        set(args.candidate_ids.read_text().splitlines()) if args.candidate_ids else set(source_rows)
    )
    if args.mode == "replay":
        candidates_by_id = candidates()
        done = set()
        if reruns.exists():
            with reruns.open() as f:
                done = {r["id"] for r in map(json.loads, f) if r["verified"]}
        jobs = [
            (*candidates_by_id[k], r)
            for k, r in source_rows.items()
            if k in ids - done
            and all(c["shown"] for c in r["checks"])
            and any(c["union"] is None for c in r["checks"])
        ]
        if args.limit:
            jobs = jobs[: args.limit]
        print(f"Rerendering {len(jobs)} episodes", flush=True)
        with (
            mp.get_context("spawn").Pool(args.workers, maxtasksperchild=8) as pool,
            reruns.open("a") as f,
        ):
            for i, r in enumerate(pool.imap_unordered(replay, jobs), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(i, r["id"], r["verified"], r.get("error", ""), flush=True)
        return
    replays = {}
    if reruns.exists():
        with reruns.open() as f:
            replays = {r["id"]: r for r in map(json.loads, f)}
    approved = []
    stats = Counter()
    agreement = Counter()
    rejected_ids = {}
    for k in sorted(ids):
        r = source_rows.get(k)
        if r is None:
            stats["no_observed_negative_then_settled_pass"] += 1
            rejected_ids[k] = "no_observed_negative_then_settled_pass"
            continue
        if not all(c["shown"] for c in r["checks"]):
            stats["missing_wrist_frame"] += 1
            rejected_ids[k] = "missing_wrist_frame"
            continue
        verified = replays.get(k, {})
        decisions = (
            {d["turn"]: d["union"] for d in verified.get("decisions", [])}
            if verified.get("verified")
            else {}
        )
        checks = [
            (c["union"] if c["union"] is not None else decisions.get(c["turn"]), c["close"])
            for c in r["checks"]
        ]
        if any(u is not None and u != closed for u, closed in checks):
            stats["union_changes_action"] += 1
            rejected_ids[k] = "union_changes_action"
            continue
        if any(u is None for u, _ in checks):
            stats["unverified"] += 1
            rejected_ids[k] = "unverified"
            continue
        stats["approved_previous" if r["old_stage1"] else "approved_new"] += 1
        agreement["old_positive_still_positive"] += sum(c["close"] for c in r["checks"])
        agreement["old_negative_still_negative"] += sum(not c["close"] for c in r["checks"])
        agreement["counterfactual_masks_rerendered"] += sum(c["union"] is None for c in r["checks"])
        approved.append(k)
    dst = OUT / "approved-v7w.txt"
    tmp = dst.with_suffix(".tmp")
    tmp.write_text("".join(k + "\n" for k in approved))
    tmp.replace(dst)
    summary = {
        "raw_negative_and_settled_pass_in_requested_families": len(source_rows),
        "raw_previously_selected_stage1": sum(r["old_stage1"] for r in source_rows.values()),
        "candidate_ids": len(ids),
        "disposition": stats,
        "approved_wrist_decisions": agreement,
        "approved_family": Counter(source_rows[k]["family"] for k in approved),
        "rejected": rejected_ids,
        "native_evidence_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "approved_ids_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
    }
    (OUT / "w1-wrist-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(dict(stats), flush=True)


if __name__ == "__main__":
    main()
