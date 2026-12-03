"""AbcCodeEnv on the real ABC-Sim backend (slow)."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import threading  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from abc_rl.cli import main  # noqa: E402
from abc_rl.env import EVALUATOR_KEYS, AbcCodeEnv, EnvConfig  # noqa: E402

pytestmark = pytest.mark.slow

_CELLS = [
    "s = robot.state()\nprint(s.left.pose.position)",
    "p = robot.state().left.pose.position\n"
    "robot.move(left=(p[0] + 0.05, p[1] - 0.05, p[2] - 0.05), left_gripper=0.3, duration=1.0)",
    "robot.move(right=(3.0, 0.0, 0.0))",
    "show(robot.look('right_wrist'), 'rw')\nrobot.wait(0.3)",
]


def _config(**kw) -> EnvConfig:
    base = dict(sandbox="inprocess", image_size=(120, 160), video_size=(90, 120), settle_s=0.2)
    base.update(kw)
    return EnvConfig(**base)


def _run(task: str, seed: int, cells: list[str], **kw) -> dict:
    with AbcCodeEnv(_config(**kw)) as env:
        obs, info = env.reset(task, seed)
        first = obs.images[0].array.copy()
        out = {
            "first": first,
            "scene": info["scene_config"],
            "rewards": [],
            "statuses": [],
            "obs": [obs],
        }
        for c in cells:
            obs, r, term, trunc, info = env.step(c)
            out["rewards"].append(r)
            out["statuses"].append(obs.cell_status)
            out["obs"].append(obs)
        out["state"] = obs.robot_state.to_dict()
        out["info"] = info
        return out


# A motion that runs, then one that fails in the same cell: the first one's steps count.
_MOVE_THEN_UNREACHABLE = "robot.wait(0.2)\nrobot.move(right=(3.0, 0.0, 0.0))"
_EVALUATOR_WORDS = ("task_reward", "ever_success", "verdict", "held_by", "start_side", "crossed")


@pytest.mark.parametrize("task", ["handover", "bottle_placement"])
def test_reset_and_step_on_real_backend(task):
    r = _run(task, 0, [*_CELLS, _MOVE_THEN_UNREACHABLE], sandbox="subprocess")
    assert r["statuses"] == ["ok", "ok", "unreachable", "ok", "unreachable"]
    info = r["info"]
    assert info["cell_physics_steps"] >= 100  # 0.2 s / 0.002 s
    assert info["budgets"]["physics_steps_used"] == r["obs"][-1].robot_state.physics_steps
    assert info["diagnostics"]["available"]
    assert r["first"].shape == (120, 160, 3)
    for obs in r["obs"]:
        text = json.dumps(obs.to_dict())
        for key in EVALUATOR_KEYS + ("task_eval", "task_reward"):
            assert f'"{key}"' not in text
        assert not [w for w in _EVALUATOR_WORDS if w in obs.feedback]
    assert [im.camera for im in r["obs"][4].images] == ["right_wrist", "top"]


def test_concurrent_real_copies_are_identical_and_isolated():
    results: dict[int, dict] = {}
    other = ["robot.move(right=(0.3, -0.15, 0.15), duration=1.0)"] * 2

    def run(i: int) -> None:
        results[i] = _run("handover", 3, _CELLS[:2] if i < 2 else other)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    a, b, c = results[0], results[1], results[2]
    assert np.array_equal(a["first"], b["first"]) and np.array_equal(a["first"], c["first"])
    assert a["rewards"] == b["rewards"] and a["state"] == b["state"]
    assert a["state"] != c["state"]


def _proc(seed: int):
    r = _run("handover", seed, _CELLS[:2])
    return r["rewards"], r["state"], r["first"].tobytes()


def test_real_copies_in_processes_are_identical():
    with mp.get_context("spawn").Pool(2) as pool:
        a, b = pool.map(_proc, [2, 2])
    assert a == b


def test_object_launched_at_spawn_is_flagged_not_credited():
    # Upstream seed 1 spawns a cheese_grater inside the table and launches it; a plain
    # right-arm move bats the falling object across, and the native evaluator scores success.
    r = _run("handover", 1, ["robot.move(right=(0.3, -0.15, 0.15), duration=1.0)"])
    d = r["info"]["diagnostics"]
    assert r["info"]["task_success"] is True
    assert d["object_lost_at_reset"] is True and d["handover_verdict"] == "pushed_or_thrown"


def test_rerun_reproduces_real_episode(tmp_path, capsys):
    cells = tmp_path / "cells.py"
    cells.write_text("\n# %%\n".join(_CELLS[:2]) + "\n# %%\ndone()\n")
    out = tmp_path / "run"
    args = ["--sandbox", "inprocess", "--image-size", "120x160", "--video-size", "90x120"]
    assert (
        main(
            [
                "run",
                "--task",
                "handover",
                "--policy",
                f"cells:{cells}",
                "--seed",
                "3",
                "--out",
                str(out),
                *args,
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["rerun", str(out), "--sandbox", "inprocess", "--no-video"]) == 0
    assert "reproduced=True" in capsys.readouterr().out


def test_contact_probe_separates_fingers_palm_and_links():
    from abc_rl.backend import AbcBackend
    from abc_rl.diagnostics import MujocoContactProbe

    b = AbcBackend("inhand_transfer", 0, enable_depth=False)
    try:
        m = b.sim.model
        probe = MujocoContactProbe(m, b.sim.data, r"task_object_joint")

        def part(body: str) -> tuple[str, str] | None:
            bid = m.body(body).id
            codes = {int(probe.geom_grip[g]) for g in range(m.ngeom) if m.geom_bodyid[g] == bid}
            codes.discard(-1)
            return probe._parts[codes.pop()] if codes else None

        assert part("left_lf_down") == ("left", "lf")
        assert part("right_rf_down") == ("right", "rf")
        assert part("left_link_6") == ("left", "palm")
        assert part("right_link_3") == ("right", "link")
        assert part("play_table") is None
    finally:
        b.close()


def test_diagnostics_video_and_turns_share_one_clock():
    # Diagnostics and video once used absolute MuJoCo time, 0.5 s (the reset settle)
    # ahead of RobotState.time_s, which desynchronised the replay timeline.
    with AbcCodeEnv(_config(record_video=True)) as env:
        obs0, _ = env.reset("handover", 0)
        frames = env.pop_video_frames()
        obs, _, _, _, info = env.step(_CELLS[1])
        assert obs0.robot_state.time_s == 0.0 and frames[0].t == 0.0
        assert env.pop_video_frames()[-1].t <= obs.robot_state.time_s + 1e-9
        assert env.diagnostics_snapshot()["objects"]
        assert env._diag.timeline.t[0] == 0.0
        assert abs(env._diag.timeline.t[-1] - obs.robot_state.time_s) < 1e-9
