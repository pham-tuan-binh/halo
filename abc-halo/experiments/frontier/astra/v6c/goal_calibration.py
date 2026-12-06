"""Offline camera/gate validation using the archived native records for the original v6 goal rows."""

import argparse
import gzip
import hashlib
import http.client
import json
import re
import subprocess
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("runs/frontier-astra/v6c")
PREFIX = "/abc-teacher-v6-0/teacher-v6/goal/episodes/"
NOMINAL = np.array([[0.0, -670.0], [-780.0, 0.0]])
LOCAL = threading.local()


def get_episode(eid, token):
    for attempt in range(5):
        if not getattr(LOCAL, "conn", None):
            LOCAL.conn = http.client.HTTPSConnection("storage.googleapis.com", timeout=40)
        try:
            LOCAL.conn.request(
                "GET",
                PREFIX + quote(eid, safe="") + "/episode.json",
                headers={"Authorization": "Bearer " + token},
            )
            response = LOCAL.conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} for {eid}")
            return json.loads(response.read())
        except (OSError, http.client.HTTPException, RuntimeError):
            LOCAL.conn.close()
            LOCAL.conn = None
            if attempt == 4:
                raise
            time.sleep(0.3 * (attempt + 1))


def compact(eid, token):
    episode = get_episode(eid, token)
    turns = episode["turns"]
    teacher = turns[0]["policy_output"]["teacher"]["episode"]
    arm = teacher["arm"]
    scene = episode["scene_config"]
    base = episode["reset"]
    record = {
        "id": eid,
        "perturbation": scene["perturbation"]["preset"],
        "world_from_workspace": scene["world_from_workspace"],
        "top_camera": scene["perturbation"]["top_camera"],
        "target": teacher["target"],
        "arm": arm,
        "camera": {k: v for k, v in teacher["privileged"].items() if k.startswith("cam_")},
        "turns": [],
    }
    for turn in turns:
        readings = turn["policy_output"]["teacher"]["readings"]
        r = {v["kind"]: v["value"] for v in readings}
        pose = base["observation"]["robot_state"][arm]["pose"]["position"]
        record["turns"].append(
            {
                "p": pose,
                "uv_target": r["object"],
                "uv_grip": r["gripper"],
                "height": r["height"][0],
                "native": base["native"]["success"],
                "call_done": bool(turn["cell"].get("done_requested")),
                "executed_close": "close enough" in turn["cell"]["stdout"].splitlines(),
                "tol": float(
                    re.search(r"if np.hypot\(\*err\) < ([\d.]+) and", turn["input_cell"])[1]
                ),
            }
        )
        base = {"observation": turn["observation_after"], "native": turn["native"]}
    return record


def fetch(path, workers):
    with (ROOT / "source.jsonl").open() as f:
        ids = [r["episode"] for r in map(json.loads, f) if r["mix_tag"] == "v6-goal"]
    if path.exists():
        with gzip.open(path, "rt") as f:
            cached = [r["id"] for r in map(json.loads, f)]
        if len(cached) == len(ids) and set(cached) == set(ids):
            return
    token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    with NamedTemporaryFile(dir=path.parent, suffix=".gz", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with gzip.open(temp_path, "wt") as f, ThreadPoolExecutor(workers) as pool:
            for i, r in enumerate(pool.map(partial(compact, token=token), ids)):
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
                if i % 250 == 0:
                    print("record", i + 1, flush=True)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def quaternion(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1)).as_matrix()


# The top-camera chain used by all five goal source families in the pinned ABC scene XMLs.
BASE_CAMERA = (
    quaternion([0.183012, 0.683013, 0.683013, 0.183012])
    @ quaternion([0, 0, 0, 1])
    @ quaternion([0, 1, 0, 0])
)
MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


def camera(record):
    cam = record["camera"]
    w_from_station = np.asarray(record["world_from_workspace"])[:3, :3].T
    jitter = Rotation.from_euler("xyz", record["top_camera"]["d_rpy_deg"], degrees=True).as_matrix()
    optical_from_workspace = (w_from_station @ BASE_CAMERA @ jitter @ MJ_TO_CV).T
    camera_c = np.array([cam[f"cam_pos_{a}_m"] for a in "xyz"])
    scale = cam["cam_f_px"] * np.array([1000 / 640, 1000 / 480])
    principal = np.array([cam["cam_cx_px"] * 1000 / 640, cam["cam_cy_px"] * 1000 / 480])

    def project_and_jac(xyz):
        q = optical_from_workspace @ (xyz - camera_c)
        uv = q[:2] / q[2] * scale + principal
        d = (
            optical_from_workspace[:2, :2] / q[2]
            - np.outer(q[:2], optical_from_workspace[2, :2]) / q[2] ** 2
        )
        return uv, scale[:, None] * d

    return project_and_jac


def confusion(c, name, nominal, reference):
    c[name + ("_stop" if nominal else "_correct") + ("_stop" if reference else "_correct")] += 1


def distribution(values):
    q = np.percentile(values, [0, 5, 50, 95, 100])
    return {
        k: round(float(v), 5) for k, v in zip(("min", "p05", "p50", "p95", "max"), q, strict=True)
    }


def analyze(path):
    buckets = defaultdict(
        lambda: {
            "scales": defaultdict(list),
            "first": Counter(),
            "all": Counter(),
            "rows": Counter(),
        }
    )
    ids = set()
    with gzip.open(path, "rt") as f:
        for r in map(json.loads, f):
            assert r["id"] not in ids
            ids.add(r["id"])
            project = camera(r)
            target = np.array([*r["target"]["center"][:2], r["target"]["top_z_m"]])
            uv, J = project(target)
            anchor = np.rint(uv)
            b = buckets[r["perturbation"]]
            row_flags = set()
            for i, t in enumerate(r["turns"]):
                p = np.asarray(t["p"])
                hand_uv, _ = project(p)
                # A full-precision extrinsic reconstruction must round back to the recorded
                # target and hand image readings. This checks axes, signs, and camera chain.
                assert np.array_equal(anchor, t["uv_target"]), (r["id"], i, "target", anchor, t)
                assert np.array_equal(np.rint(hand_uv), t["uv_grip"]), (
                    r["id"],
                    i,
                    "tool",
                    hand_uv,
                    t,
                )
                raw = np.subtract(t["uv_target"], t["uv_grip"])
                z_ok = -0.01 <= p[2] - t["height"] <= 0.02
                nominal = bool(np.linalg.norm(np.linalg.solve(NOMINAL, raw)) < t["tol"] and z_ok)
                assert nominal == t["executed_close"] == t["call_done"], (r["id"], i, "branch")
                calibrated = bool(np.linalg.norm(np.linalg.solve(J, raw)) < t["tol"] and z_ok)
                xy = np.linalg.norm(p[:2] - target[:2])
                # Compare with the same numerical gate on true 3D positions. Teacher
                # tracks its reset-time goal; record its native evaluator verdict separately.
                geometric = bool(xy < t["tol"] and -0.01 <= p[2] - target[2] <= 0.02)
                if nominal != calibrated:
                    row_flags.add("any_local_jacobian_flip")
                if nominal != geometric:
                    row_flags.add("any_true_xyz_gate_flip")
                for scope in ("all", "first") if i == 0 else ("all",):
                    c = b[scope]
                    c["states"] += 1
                    c["projection_and_branch_checks"] += 1
                    confusion(c, "local_jacobian", nominal, calibrated)
                    confusion(c, "true_xyz_gate", nominal, geometric)
                    confusion(c, "native_task_pass", nominal, t["native"])
            b["rows"]["episodes"] += 1
            b["rows"].update(row_flags)
            units = np.linalg.norm(J, axis=0) / 100
            b["scales"]["units_per_cm_x"].append(units[0])
            b["scales"]["units_per_cm_y"].append(units[1])
            b["scales"]["x_gain_percent_vs_nominal"].append(100 * (units[0] / 7.8 - 1))
            b["scales"]["y_gain_percent_vs_nominal"].append(100 * (units[1] / 6.7 - 1))
            b["scales"]["horizontal_gain_-du_dy_cm"].append(-J[0, 1] / 100)
            b["scales"]["vertical_gain_-dv_dx_cm"].append(-J[1, 0] / 100)
            for j in range(2):
                for k in range(2):
                    b["scales"][f"jacobian_{j}{k}_units_per_m"].append(J[j, k])
    with (ROOT / "source.jsonl").open() as f:
        expected = {r["episode"] for r in map(json.loads, f) if r["mix_tag"] == "v6-goal"}
    assert ids == expected
    for b in buckets.values():
        b["scales"] = {k: distribution(v) for k, v in b["scales"].items()}
    return {
        "stage": "v6-goal",
        "states": "each gate evaluated on the recorded trajectory, without counterfactual reroll",
        "local_jacobian": "d(grid_uv)/d(x,y) at the recorded target top. Changes only the 2x2 matrix in the original gate. Retains pixel rounding, parallax and estimated height.",
        "true_xyz_gate": "target top and XY from the teacher target snapshot; pre-action tool xyz; original XY tolerance and z band",
        "native_task_pass": "native rung success just before executing that cell; 3 cm task rule, distinct from teacher stop gate",
        "confusions": "suffixes are nominal_choice then alternative_choice (stop for native task pass)",
        "nominal_units_per_cm_xy": [7.8, 6.7],
        "by_perturbation": dict(buckets),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=20)
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    path = args.directory / "goal-calibration-input.jsonl.gz"
    fetch(path, args.workers)
    result = analyze(path)
    result["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.directory / "goal-calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
