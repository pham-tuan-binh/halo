"""Check the original strict v7-student rows against native pre-action body positions."""

import hashlib
import json
import math
import subprocess
from pathlib import Path

from abc_harness.contract import EpisodeLimits, SessionLimits
from abc_rl.env import AbcCodeEnv, EnvConfig
from abc_rl.teacher.privileged import Oracle

STAGE = Path("runs/frontier-astra/v6c/stage1")
OUT = STAGE / "student-displacement"
SOURCE = "gs://abc-teacher-v6-0/teacher-v7/student/episodes"
RESOLUTION_M = 0.0001  # ContactTimeline.to_dict rounds native world XYZ to four decimals.


def fetch(episode, filename):
    suffix = "" if filename == "episode.json" else "-timeline"
    dest = OUT / f"{episode}{suffix}.json"
    uri = f"{SOURCE}/{episode}/{filename}"
    if not dest.is_file():
        data = subprocess.check_output(["gcloud", "storage", "cat", uri])
        dest.write_bytes(data)
    data = dest.read_bytes()
    return json.loads(data), {"uri": uri, "sha256": hashlib.sha256(data).hexdigest()}


def pose_at(oracle, name):
    sim = oracle.backend.sim
    body_id = int(sim.model.jnt(name).bodyid[0])
    semantic = oracle.target()
    assert semantic.name == name
    return {
        "body_world_xyz_m": sim.data.xpos[body_id].tolist(),
        "body_world_quat_wxyz": sim.data.xquat[body_id].tolist(),
        "semantic_center_workspace_xyz_m": list(semantic.center),
        "semantic_extent_xy_m": list(semantic.extent_xy_m),
        "semantic_top_z_m": semantic.top_z_m,
    }


def replay(record, reread, name, timeline, index):
    cfg = EnvConfig(**record["env_config"])
    limits = record["limits"]
    limits = EpisodeLimits(**{**limits, "session": SessionLimits(**limits["session"])})
    max_pos_error = 0.0
    with AbcCodeEnv(cfg) as env:
        env.reset(record["task"], record["seed"], limits, record["options"])
        oracle = Oracle(env)
        start = pose_at(oracle, name)
        native_target = record["turns"][0]["policy_output"]["teacher"]["episode"]["target"]
        assert math.dist(start["semantic_center_workspace_xyz_m"], native_target["center"]) < 1e-10
        for turn in record["turns"][: reread - 1]:
            obs, _, _, _, _ = env.step(turn["input_cell"])
            source_state = turn["observation_after"]["robot_state"]
            assert obs.cell_status == turn["cell"]["status"] == "ok"
            assert obs.robot_state.physics_steps == source_state["physics_steps"]
            for arm in ("left", "right"):
                error = math.dist(
                    obs.robot_state.arm(arm).pose.position, source_state[arm]["pose"]["position"]
                )
                max_pos_error = max(max_pos_error, error)
        assert max_pos_error < 1e-8
        end = pose_at(oracle, name)
    xyz = timeline["objects"][name]["pos_m"]
    assert [round(x, 4) for x in start["body_world_xyz_m"]] == xyz[0]
    assert [round(x, 4) for x in end["body_world_xyz_m"]] == xyz[index]
    a = start["semantic_center_workspace_xyz_m"]
    b = end["semantic_center_workspace_xyz_m"]
    qa = start["body_world_quat_wxyz"]
    qb = end["body_world_quat_wxyz"]
    chord = min(math.dist(qa, qb), math.dist(qa, [-x for x in qb]))
    return {
        "reset": start,
        "reread": end,
        "cells_replayed": reread - 1,
        "max_replayed_vs_archived_tool_position_error_m": max_pos_error,
        "body_rotation_delta_rad": 4 * math.asin(min(1, chord / 2)),
        "semantic_distance_xyz_m": math.dist(a, b),
        "semantic_distance_xy_m": math.dist(a[:2], b[:2]),
    }


def measure(example, turns):
    _, _, reread, _, _ = turns
    episode = example["id"].rsplit("-t", 1)[0]
    record, source = fetch(episode, "episode.json")
    timeline, source_timeline = fetch(episode, "timeline.json")
    assert record["run_id"] == episode and record["seed"] == example["seed"]
    assert record["final"]["success_at_end"]
    target = record["turns"][0]["policy_output"]["teacher"]["episode"]["target"]
    name = target["name"]
    action = record["turns"][reread - 1]
    prior = record["turns"][reread - 2]
    assert action["turn"] == reread
    assert (
        record["reset"]["native"]["rung_targets"]["any"]
        == name
        == prior["native"]["rung_targets"]["any"]
    )
    read = action["policy_output"]["teacher"]
    assert any(r["kind"] == "object" for r in read["readings"])
    (frame,) = action["seen"]["images"]
    assert prior["observation_after"]["images"] == [frame] and frame["camera"] == "top"
    (truth,) = read["image_truth"]
    assert (
        truth["target"]["designator"] == target["designator"] and truth["time_s"] == frame["time_s"]
    )
    step = action["step_range"][0]
    assert (
        prior["observation_after"]["robot_state"]["physics_steps"] == prior["step_range"][1] == step
    )
    index = timeline["step"].index(step)
    assert timeline["step"][0] == 0 and timeline["turn"][0] == 0
    assert timeline["turn"][index] == reread - 1
    assert timeline["t"][index] == round(frame["time_s"], 4)
    xyz = timeline["objects"][name]["pos_m"]
    start, end = xyz[0], xyz[index]
    assert record["reset"]["diagnostics"]["objects"][name]["final_pos"] == start
    delta = [b - a for a, b in zip(start, end, strict=True)]
    xy = math.hypot(*delta[:2])
    xyz_distance = math.hypot(*delta)
    xy_upper = xy + math.sqrt(2) * RESOLUTION_M
    xyz_upper = xyz_distance + math.sqrt(3) * RESOLUTION_M
    return {
        "id": example["id"],
        "replay": replay(record, reread, name, timeline, index),
        "episode_source": source,
        "timeline_source": source_timeline,
        "joint": name,
        "target_designator": target["designator"],
        "reread_turn": reread,
        "frame": frame["path"],
        "step": step,
        "time_s": frame["time_s"],
        "recorded_body_xyz_world_m": {"reset": start, "reread": end},
        "delta_xyz_m": delta,
        "distance_xy_m": xy,
        "distance_xyz_m": xyz_distance,
        "xy_rounding_upper_bound_m": xy_upper,
        "xyz_rounding_upper_bound_m": xyz_upper,
        "definitely_under_1cm_xy": xy_upper < 0.01,
        "definitely_under_1cm_xyz": xyz_upper < 0.01,
        "timeline_samples_through_frame": index + 1,
        "max_recorded_xyz_displacement_through_frame_m": max(
            math.dist(start, p) for p in xyz[: index + 1]
        ),
    }


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    recovery = json.loads((STAGE / "recovery.json").read_text())
    checked = [
        {**measure(e, turns), "split": split}
        for split, stats in recovery.items()
        for e in stats["strict_examples"]
        if e["source"] == "v7-student"
        for turns in e["turns"]
    ]
    assert checked
    result = {"coordinate_resolution_m": RESOLUTION_M, "examples": checked}
    (OUT / "measurements.json").write_text(json.dumps(result, indent=2) + "\n")
    for e in checked:
        print(e["id"], e["joint"], e["recorded_body_xyz_world_m"], e["distance_xyz_m"])


if __name__ == "__main__":
    main()
