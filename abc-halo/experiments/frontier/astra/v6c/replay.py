"""Create fresh top/wrist transitions for a stratified sample of teacher training scenes."""

import argparse
import hashlib
import json
import multiprocessing
import shutil
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from common import approach, example, load_records, reply


def run_one(job):
    ex, parent = job
    from abc_halo import prompts
    from abc_rl.env import AbcCodeEnv, EnvConfig
    from abc_rl.policies.text import format_robot_state
    from abc_rl.tasks import get_task
    from PIL import Image

    name = "wrist-" + ex["source_id"]
    folder = parent / "images" / "astra-v6c" / name
    folder.mkdir(parents=True, exist_ok=True)
    profile = "minimal_v2_unaided"
    env = AbcCodeEnv(
        EnvConfig(
            sdk_profile=profile,
            perturbation=ex["perturbation"],
            record_video=False,
            end_on_success=False,
        )
    )
    result = {"id": name, "source_id": ex["source_id"], "task": ex["task"], "seed": ex["seed"]}
    passed = False
    try:
        limits = replace(get_task(ex["task"]).default_limits, max_turns=20)
        obs, info = env.reset(ex["task"], ex["seed"], limits)
        if obs.instruction != ex["instruction"]:
            return {**result, "outcome": "different instruction"}
        dt = info["backend_info"].get("physics_dt_s", 0.002)
        messages = [
            {
                "role": "system",
                "content": prompts.system_prompt(
                    obs.sdk_description,
                    profile=profile,
                    observation="image",
                    max_images=3,
                    show_turn_budget=False,
                ),
            }
        ]
        a, rung = ex["arm"], ex["rung"]
        pos = tuple(ex["final"])
        # Mix centred approaches with coarse guesses requiring an actual correction.
        coarse = list(ex["hover"])
        digest = hashlib.sha256(name.encode()).digest()
        shifted = ex.get("allow_offset", True) and digest[0] % 2 == 0
        if shifted:
            coarse[1] = round(coarse[1] + (0.04 if digest[1] % 2 else -0.04), 2)
        plan, code = approach({**ex, "hover": coarse})
        cells = [(plan, code)]
        if rung == "grasp_lift":
            cells += [
                (
                    "I’ll lower the open fingers around the object, close, and inspect the grip.",
                    f"robot.move({a}={pos})\nrobot.gripper({a}=0)\nshow(robot.look('{a}_wrist'))",
                ),
                (
                    "I’ll lift straight up and check the wrist view again to see whether the object follows.",
                    f"robot.move({a}={(pos[0], pos[1], round(pos[2] + 0.09, 3))})\nshow(robot.look('{a}_wrist'))",
                ),
            ]
        elif rung == "touch":
            fraction = round(max(0.0, min(1.0, (ex["target_width"] - 6) / 96)), 2)
            cells += [
                (
                    "I’ll lower toward the object and gently bring the fingers into contact.",
                    f"robot.move({a}={pos})\nrobot.gripper({a}={fraction})\nshow(robot.look('{a}_wrist'))",
                )
            ]
        else:
            cells += [
                (
                    "I’ll align the open gripper at the requested height and inspect the final position.",
                    f"robot.move({a}={pos})\nshow(robot.look('{a}_wrist'))",
                )
            ]
        cells.append((None, None))
        nimages = 0
        for i, (plan, code) in enumerate(cells):
            st = format_robot_state(obs.robot_state)
            budget = prompts.budget_text(None, obs.physics_steps_remaining, dt)
            text = (
                prompts.first_turn_text(obs.instruction, st, budget)
                if i == 0
                else prompts.observation_text(
                    i, obs.feedback, st, budget, last=False, show_turn_budget=False
                )
            )
            parts = [{"type": "text", "text": text}]
            for j, im in enumerate(obs.images):
                f = folder / f"{i}_{j}_{im.camera}.png"
                Image.fromarray(im.array).save(f)
                label = f", {im.label}" if im.label else ""
                parts.extend(
                    [
                        {"type": "text", "text": f"[image: camera {im.camera}{label}]"},
                        {"type": "image", "image": "/MIX/images/astra-v6c/" + name + "/" + f.name},
                    ]
                )
                nimages += 1
            messages.append({"role": "user", "content": parts})
            if i == 1 and shifted:
                hand = getattr(obs.robot_state, a)
                dy = pos[1] - hand.pose.position[1]
                plan = (
                    f"I’ll correct the lateral alignment by {abs(dy) * 100:.1f} cm "
                    f"toward the robot’s {'left' if dy > 0 else 'right'} as I approach the target. "
                    + plan
                )
            if code is None:
                hand = getattr(obs.robot_state, a)
                gap = hand.gripper_width_m * 1000
                if rung == "grasp_lift" and gap < 5:
                    return {**result, "outcome": "empty lift"}
                claim = {
                    "grasp_lift": "Object held above the table.",
                    "touch": "Finger touching the target.",
                    "reach": "Open gripper centred at the target.",
                    "reach_above": "Open gripper above the target.",
                }[rung]
                plan = f"The {a} tool is at {hand.pose.position[2]:.3f} m with a {gap:.1f} mm opening. I’ll hold this position."
                code = f"done({claim!r})"
            messages.append({"role": "assistant", "content": reply(plan, code)})
            obs, _, term, trunc, info = env.step(code)
            if obs.cell_status != "ok" or (term or trunc) != (i == len(cells) - 1):
                return {**result, "outcome": str(obs.cell_status)}
        passed = bool(info["final"]["settled_success"] and not info["final"].get("settle_error"))
        if passed:
            row = {
                **result,
                "episode": name,
                "row_kind": "episode",
                "sdk_profile": profile,
                "mix_tag": "astra-v6c",
                "origin": "replayed_expert",
                "family": ex["family"],
                "rung": rung,
                "perturbation": ex["perturbation"],
                "n_images": nimages,
                "n_assistant": len(cells),
                "messages": json.dumps(messages),
            }
            (parent / "rows" / (name + ".json")).write_text(json.dumps(row))
        return {**result, "outcome": "pass" if passed else "settled fail"}
    except Exception as exc:
        return {**result, "outcome": type(exc).__name__, "error": str(exc)[:400]}
    finally:
        env.close()
        if not passed:
            shutil.rmtree(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--records", type=Path, default=Path("data/teacher-v6b/records"))
    p.add_argument("--per-group", type=int, default=8)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    recs = load_records(args.records)
    groups = defaultdict(list)
    for line in args.source.open():
        row = json.loads(line)
        rec = recs.get((row["mix_tag"], row.get("episode")))
        if rec and (ex := example(row, rec, json.loads(row["messages"]))):
            groups[ex["task"]].append(ex)
    jobs = []
    for group in sorted(groups):
        seen = set()
        for ex in sorted(
            groups[group], key=lambda e: hashlib.sha256(e["source_id"].encode()).digest()
        ):
            if ex["seed"] in seen:
                continue
            seen.add(ex["seed"])
            ex["allow_offset"] = len(jobs) >= 12  # initial centred pilot batch
            jobs.append((ex, args.out))
            if len(seen) == args.per_group:
                break
    print("scheduled", len(jobs), flush=True)
    if not jobs:
        raise ValueError("No eligible source records")
    (args.out / "rows").mkdir(parents=True, exist_ok=True)
    audit = args.out / "attempts.jsonl"
    completed = (
        {json.loads(line)["source_id"] for line in audit.open()} if audit.exists() else set()
    )
    jobs = [job for job in jobs if job[0]["source_id"] not in completed]
    with (
        multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=4) as pool,
        audit.open("a", 1) as f,
    ):
        for result in pool.imap_unordered(run_one, jobs, chunksize=1):
            f.write(json.dumps(result) + "\n")
