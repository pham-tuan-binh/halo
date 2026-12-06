"""Evidence shared by the full-mix builder and the local replay generator."""

import json
import re

STAGES = ("scratch", "student", "goal", "bottle", "traj", "v6b-reach", "v6b-v5")
RUNG = {"reach", "reach_above", "touch", "grasp_lift"}


def load_records(directory):
    records = {}
    for stage in STAGES:
        tag = stage if stage.startswith("v6b-") else "v6-" + stage
        for line in (directory / (stage + ".jsonl")).open():
            rec = json.loads(line)
            records[tag, rec["id"]] = rec
    return records


def user_text(msg):
    return next(p["text"] for p in msg["content"] if p["type"] == "text")


def state(text, arm):
    match = re.search(
        rf"^- {arm} arm: tool position \[([^\]]+)\].*?fingertip width ([\d.]+) mm", text, re.M
    )
    if match:
        return tuple(map(float, match[1].split(","))), float(match[2])


def verified_stop(row, rec, messages):
    summary = rec["summary"]
    if not (
        summary.get("settled_success")
        and summary["terminal_reason"] == "agent_done"
        and summary["turns"] == row["n_assistant"]
        and rec.get("done_message")
        and not rec["done_message"].lower().startswith(("not completed", "incomplete"))
    ):
        return False
    text = user_text(messages[-2])
    steps = re.search(r"physics steps used (\d+)", text)
    return bool(
        steps and int(steps[1]) == summary["physics_steps"] and "done(" in messages[-1]["content"]
    )


def example(row, rec, messages):
    if row.get("mix_tag") not in {"v6-scratch", "v6b-reach"} or row["rung"] not in RUNG:
        return None
    if row["sdk_profile"] != "minimal_v2_unaided" or not verified_stop(row, rec, messages):
        return None
    if not 0 <= int(row["seed"]) < 10000:
        return None
    arm = rec["teacher"]["arm"]
    text = user_text(messages[-2])
    pos, width = state(text, arm)
    x, y, z = pos
    # For lift demonstrations, the immediately preceding measured low pose supplies
    # the grasp height. A guessed lift distance would silently mislabel some objects.
    if row["rung"] == "grasp_lift":
        import ast

        logs = re.findall(r"^\w+: (\[\(.*?\)\])$", text, re.M)
        if not logs:
            return None
        poses = ast.literal_eval(logs[-1])
        if len(poses) < 2:
            return None
        low = poses[-2]
        if not (0.05 <= z - low[2] <= 0.19 and abs(low[0] - x) + abs(low[1] - y) < 0.035):
            return None
        x, y, z = low
    if not (0.07 <= x <= 0.57 and abs(y) <= 0.60 and 0.008 <= z <= 0.22):
        return None
    final = tuple(round(v, 3) for v in (x, y, z))
    hover = (round(x, 2), round(y, 2), round(max(0.12, z + 0.05), 2))
    return dict(
        source_id=row["id"],
        task=row["task"],
        seed=row["seed"],
        family=row["family"],
        rung=row["rung"],
        perturbation=row["perturbation"],
        arm=arm,
        final=final,
        hover=hover,
        target_width=width,
        instruction=user_text(messages[1]).split("# Task\n", 1)[1].split("\n\n", 1)[0],
    )


def approach(ex):
    a = ex["arm"]
    return (
        f"I’ll bring the open {a} hand above the target and check its position between the pads in the wrist view.",
        f"robot.move({a}={tuple(ex['hover'])}, {a}_gripper=1)\nshow(robot.look('{a}_wrist'))",
    )


def reply(plan, code):
    return f"{plan}\n\n```python\n{code}\n```"
