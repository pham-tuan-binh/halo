"""Replay the source cells preceding each strict witness and measure the native target."""

import argparse
import hashlib
import json
import lzma
import multiprocessing as mp
import re
from dataclasses import replace
from pathlib import Path

from common import user_text

BASE = Path("runs/frontier-astra/v6c")
TARGET_READ = re.compile(
    r"(?m)^\w+ = \(([\d.]+), ([\d.]+)\)  # (?:target in this view|read again)$"
)
STATE = re.compile(r"(?m)^- left arm: .*\n- right arm: .*\n- sim time [^\n]+$")


def motion_result(text):
    """Return the status, all individual motion results and the consumed physics steps."""
    lines = (line.strip() for line in text.splitlines())
    return [
        line
        for line in lines
        if line.startswith(("Cell ", "motions (", "physics steps this cell:"))
        or re.match(r"^\d+\. [^|]+\|", line)
    ]


def make_job(record, row, witness, split, reset=None):
    messages = json.loads(row["messages"])
    fresh_turns = sorted({w[2] for w in witness["turns"]})
    turns = []
    for i in range(1, max(fresh_turns) + 1):
        msg = messages[2 * i]
        text = user_text(messages[2 * i - 1])
        cell = msg["content"].split("```python\n", 1)[1].rsplit("```", 1)[0]
        target = None
        if i in fresh_turns:
            match = TARGET_READ.search(cell)
            assert match, (row["id"], i)
            target = list(map(float, match.groups()))
        turns.append(
            {
                "state": STATE.search(text)[0],
                "cell": cell,
                "target": target,
                "feedback": text.split("# Robot state")[0],
            }
        )
    return {
        "id": witness["id"],
        "split": split,
        "turns": turns,
        "task": row["task"],
        "seed": row["seed"],
        "perturbation": record["perturbation"],
        "interface": record["interface"],
        "sigma": record.get("execution_offset_m", 0),
        "offsets": record.get("execution_offsets", []),
        "reset": reset,
        "target": record["teacher"]["target"],
    }


def one(job):
    import numpy as np
    from abc_rl.env import AbcCodeEnv, EnvConfig
    from abc_rl.policies.text import format_robot_state
    from abc_rl.tasks import get_task
    from abc_rl.teacher import get_interface
    from abc_rl.teacher.privileged import Oracle, attach_full_task_plan
    from abc_rl.teacher.visibility import geoms_of, segment

    iface = get_interface(job["interface"])
    env = AbcCodeEnv(
        EnvConfig(
            sdk_profile=iface.sdk_profile,
            image_size=iface.image_size,
            auto_views=("top",),
            sandbox="subprocess",
            record_video=False,
            perturbation=job["perturbation"],
            end_on_success=False,
            execution_offset_m=job["sigma"],
        )
    )
    out = {
        "id": job["id"],
        "split": job["split"],
        "source_seed": job["seed"],
        "task": job["task"],
        "state_mismatches": [],
        "feedback_mismatches": [],
        "fresh": [],
    }
    try:
        task = get_task(job["task"])
        obs, _ = env.reset(
            task.name,
            job["seed"],
            replace(task.default_limits, max_turns=20),
            options={"reset": job["reset"]} if job["reset"] else None,
        )
        if task.rung is None:
            attach_full_task_plan(env)
        oracle = Oracle(env)
        ref = oracle.target()
        out["target_name"] = ref.name
        out["reset_center"] = list(ref.center)
        out["reset_center_error_m"] = float(
            np.linalg.norm(np.subtract(ref.center, job["target"]["center"]))
        )
        if ref.name != job["target"]["name"] or out["reset_center_error_m"] > 1e-6:
            raise ValueError(f"Reset target mismatch: {ref.name} vs {job['target']['name']}")
        for i, turn in enumerate(job["turns"], start=1):
            actual = format_robot_state(obs.robot_state)
            if actual != turn["state"]:
                out["state_mismatches"].append(
                    {"turn": i, "source": turn["state"], "local": actual}
                )
            if i > 1:
                if motion_result(obs.feedback) != motion_result(turn["feedback"]):
                    out["feedback_mismatches"].append(i)
            if turn["target"]:
                target = oracle.target()
                assert target.name == ref.name
                delta = np.subtract(target.center, ref.center)
                uv = oracle.project((*target.center[:2], target.top_z_m))
                live = iface.to_coords(uv)
                label = turn["target"]
                seg = segment(env.backend, "top")
                mask = np.isin(seg, list(geoms_of(env.backend.sim.model, ref.name)))
                yy, xx = np.nonzero(mask)
                h, w = mask.shape
                px, py = round(label[0] * w / 1000), round(label[1] * h / 1000)
                nearest = float(np.hypot(xx - px, yy - py).min()) if len(yy) else None
                out["fresh"].append(
                    {
                        "turn": i,
                        "center": list(target.center),
                        "displacement_xyz_m": float(np.linalg.norm(delta)),
                        "displacement_xy_m": float(np.linalg.norm(delta[:2])),
                        "label_grid": label,
                        "live_top_grid": list(live),
                        "grid_error": float(np.linalg.norm(np.subtract(label, live))),
                        "visible_target_pixels": len(yy),
                        "label_to_visible_target_px": nearest,
                    }
                )
            if i < len(job["turns"]):
                obs, _, terminated, truncated, _ = env.step(turn["cell"])
                if terminated or truncated:
                    raise ValueError(f"Episode ended before witness at cell {i}: {obs.feedback}")
        offsets = [[round(x, 4), round(y, 4)] for x, y in env.backend.execution_offsets]
        out["offsets_checked"] = len(offsets)
        out["offsets_match"] = offsets == job["offsets"][: len(offsets)]
        out["verified"] = (
            not out["state_mismatches"] and not out["feedback_mismatches"] and out["offsets_match"]
        )
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["verified"] = False
    finally:
        env.close()
    return out


def summarize(results):
    """Count only fully verified replay witnesses. Distances are metres in the native world."""
    ok = [r for r in results if r["verified"]]
    reads = [v for r in ok for v in r["fresh"]]
    return {
        "episodes": len(results),
        "verified_episodes": len(ok),
        "unverified_ids": [r["id"] for r in results if not r["verified"]],
        "verified_reads": len(reads),
        "episodes_xy_gt_1cm": sum(
            any(v["displacement_xy_m"] > 0.01 for v in r["fresh"]) for r in ok
        ),
        "episodes_xyz_gt_1cm": sum(
            any(v["displacement_xyz_m"] > 0.01 for v in r["fresh"]) for r in ok
        ),
        "largest_xy_m": max((v["displacement_xy_m"] for v in reads), default=None),
        "largest_xyz_m": max((v["displacement_xyz_m"] for v in reads), default=None),
        "label_exact_live_top_grid": sum(v["grid_error"] == 0 for v in reads),
        "label_on_visible_target_pixel": sum(v["label_to_visible_target_px"] == 0 for v in reads),
        "target_visible_in_top_image": sum(v["visible_target_pixels"] > 0 for v in reads),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--output", type=Path)
    opts = ap.parse_args()
    recovery = json.loads((opts.base / "stage1/recovery.json").read_text())
    wants = {
        w["id"].split("/", 1)[1]: (split, w)
        for split, group in recovery.items()
        for w in group["strict_examples"]
        if w["source"] == "v7w-scratch"
    }
    src = opts.base / "v7w-inputs"
    with lzma.open(src / "v7w-records.xz", "rt") as handle:
        recs = {r["id"]: r for row in handle if (r := json.loads(row))}
    jobs = []
    with lzma.open(src / "v7w-rows.xz", "rt") as handle:
        for row in handle:
            r = json.loads(row)
            if r["id"] in wants:
                split, witness = wants[r["id"]]
                jobs.append(make_job(recs[r["episode"]], r, witness, split))
    assert len(jobs) == len(wants)
    jobs.sort(key=lambda j: j["id"])
    dest = opts.output or opts.base / "stage1/displacement-scratch.jsonl"
    if opts.limit:
        jobs = jobs[: opts.limit]
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (src / "v7w-records.xz", src / "v7w-rows.xz", opts.base / "stage1/recovery.json")
    }
    with (
        mp.get_context("spawn").Pool(opts.workers, maxtasksperchild=4) as pool,
        dest.open("w") as out,
    ):
        for i, res in enumerate(pool.imap_unordered(one, jobs, chunksize=1), start=1):
            out.write(json.dumps(res) + "\n")
            out.flush()
            print(i, len(jobs), res["id"], res["verified"], res.get("error", ""), flush=True)
    dest.with_suffix(".inputs.json").write_text(json.dumps(hashes, indent=2) + "\n")
    with dest.open() as fh:
        results = [json.loads(line) for line in fh]
    summary = {
        s: summarize([r for r in results if r["split"] == s]) for s in ("train", "validation")
    }
    dest.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if len(results) != len(jobs) or any(not r["verified"] for r in results):
        raise SystemExit(f"Missing or unverified replay. See {dest}")


if __name__ == "__main__":
    main()
