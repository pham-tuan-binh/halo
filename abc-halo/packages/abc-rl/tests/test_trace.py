"""Trace round trip, replay generation and CLI on the kinematic fake backend."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from abc_rl.cli import main
from abc_rl.env import AbcCodeEnv, EnvConfig
from abc_rl.env_fake import fake_handover_cells
from abc_rl.replay import write_index, write_replay
from abc_rl.runner import make_policy, run_episode
from abc_rl.trace import load_episode


def _config(**kw) -> EnvConfig:
    base = dict(backend="fake", sandbox="inprocess", image_size=(60, 80), video_size=(60, 80))
    base.update(kw)
    return EnvConfig(**base)


class _Cells:
    name = "cells"

    def __init__(self, cells):
        self.cells = list(cells)
        self.last_metadata = {}

    def reset(self, obs):
        self.i = 0

    def act(self, obs):
        self.i += 1
        self.last_metadata = {
            "raw_text": f"turn {self.i}",
            "usage": {"output_tokens": 7},
            "latency_s": 0.1,
        }
        return self.cells[self.i - 1] if self.i <= len(self.cells) else None


@pytest.fixture(scope="module")
def handover_run(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("runs") / "ok"
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 0)
        cells = fake_handover_cells(env.scene_config)
    s = run_episode(AbcCodeEnv(_config()), _Cells(cells), "handover", 0, out_dir=out)
    assert s.success and s.handover_verdict == "completed"
    return out


def test_episode_json_records_turns_views_and_terminal_reason(handover_run):
    d = load_episode(handover_run)
    assert d["task"] == "handover" and d["seed"] == 0 and d["terminal_reason"] == "success"
    assert d["scene_config"] and d["versions"].get("python") and d["limits"]["max_turns"] == 12
    assert d["isolation"]["sandbox"] == "inprocess" and d["timeline"] == "timeline.json"
    assert len(d["turns"]) == 3
    t1, t2 = d["turns"][0], d["turns"][1]
    assert t1["input_cell"].startswith("robot.move")
    assert (
        t1["policy_output"]["raw_text"] == "turn 1"
        and t1["policy_output"]["usage"]["output_tokens"] == 7
    )
    # What the agent saw before turn 2 is what turn 1 returned.
    assert t2["seen"]["images"] == t1["observation_after"]["images"]
    assert t2["seen"]["feedback"] == t1["observation_after"]["feedback"]
    assert t1["cell"]["motions"] and t1["physics_steps"] > 0 and t1["native"] is not None
    assert d["summary"]["handover_verdict"] == "completed"
    held = d["diagnostics"]["objects"]["task_object_joint"]["held_by"]
    assert {seg[2] for seg in held} >= {"left", "right", "both"}


def test_images_are_files_not_base64(handover_run):
    text = (handover_run / "episode.json").read_text()
    assert "base64" not in text and "data:image" not in text
    paths = set(re.findall(r'"path": "(images/[^"]+)"', text))
    assert paths and all((handover_run / p).is_file() for p in paths)


def test_video_frames_are_indexed_by_turn(handover_run):
    v = load_episode(handover_run)["video"]
    assert v["n_frames"] > 10 and len(v["frames"]) == v["n_frames"]
    assert (handover_run / v["path"]).exists()
    turns = {f[1] for f in v["frames"]}
    assert {1, 2, 3} <= turns
    times = [f[2] for f in v["frames"]]
    assert times == sorted(times)


def test_replay_html_is_self_contained(handover_run):
    p = write_replay(handover_run)
    html = p.read_text()
    assert "Turn" in html and "handover" in html
    assert not re.search(r'(src|href)="https?://', html)
    assert "<script src" not in html and "<link" not in html
    inline = write_replay(handover_run, inline=True, out=handover_run / "inline.html").read_text()
    assert "data:image/png;base64," in inline and "data:video/mp4;base64," in inline


def test_replay_renders_failed_run(tmp_path):
    with AbcCodeEnv(_config()) as env:
        env.reset("handover", 2)
        cells = fake_handover_cells(env.scene_config, drop=True)
    s = run_episode(AbcCodeEnv(_config()), _Cells(cells), "handover", 2, out_dir=tmp_path / "drop")
    assert s.handover_verdict == "dropped_during_transfer" and not s.success
    assert "dropped_during_transfer" in write_replay(tmp_path / "drop").read_text()


def test_index_page_links_runs(handover_run, tmp_path):
    idx = write_index([handover_run], tmp_path / "index.html").read_text()
    assert "replay.html" in idx and "completed" in idx


def test_cli_run_rerun_reproduces_and_summarize(tmp_path, capsys):
    cells_file = tmp_path / "cells.py"
    cells_file.write_text(
        "robot.move(left=(0.3, 0.2, 0.1), duration=1.0)\n# %%\nprint('two')\n# %%\ndone()\n"
    )
    out = tmp_path / "runs" / "a"
    rc = main(
        [
            "run",
            "--task",
            "handover",
            "--policy",
            f"cells:{cells_file}",
            "--seed",
            "5",
            "--fake",
            "--sandbox",
            "inprocess",
            "--image-size",
            "60x80",
            "--video-size",
            "60x80",
            "--out",
            str(out),
        ]
    )
    assert rc == 0 and (out / "replay.html").exists()
    d = load_episode(out)
    assert [t["cell"]["status"] for t in d["turns"]] == ["ok", "ok", "ok"]
    assert d["terminal_reason"] == "agent_done"
    capsys.readouterr()
    assert main(["rerun", str(out), "--sandbox", "inprocess"]) == 0
    assert "reproduced=True" in capsys.readouterr().out
    assert main(["summarize", str(tmp_path / "runs"), "--json", str(tmp_path / "s.json")]) == 0
    agg = json.loads((tmp_path / "s.json").read_text())["aggregate"]
    assert agg["n_episodes"] == 1 and agg["terminal_reasons"] == {"agent_done": 1}


def test_rerun_detects_divergence(tmp_path, capsys):
    out = tmp_path / "r"
    run_episode(
        AbcCodeEnv(_config()), _Cells(["robot.wait(0.3)", "done()"]), "handover", 0, out_dir=out
    )
    d = load_episode(out)
    d["turns"][0]["physics_steps"] += 1  # tamper with the recorded outcome
    (out / "episode.json").write_text(json.dumps(d))
    assert main(["rerun", str(out), "--sandbox", "inprocess"]) == 1
    assert "reproduced=False" in capsys.readouterr().out


def test_policy_registry_resolves_prefix_specs(tmp_path):
    from abc_rl.runner import register_policy

    register_policy("testns", lambda spec_rest="", **kw: ("made", spec_rest, kw), prefix=True)
    assert make_policy("testns:a:b", x=1) == ("made", "a:b", {"x": 1})
    with pytest.raises(ValueError, match="Expected policy spec"):
        make_policy("nope")


def test_cli_rejects_unknown_policy_with_catalogue(capsys):
    with pytest.raises(SystemExit) as e:
        main(["run", "--task", "handover", "--policy", "nope", "--fake"])
    assert "Expected policy spec in" in str(e.value) and "noop" in str(e.value)


def test_cli_rejects_malformed_sizes_and_seeds(capsys):
    for argv in (
        ["run", "--task", "handover", "--policy", "noop", "--image-size", "480"],
        ["batch", "--task", "handover", "--policy", "noop", "--seeds", "0-a"],
        ["rerun", "/nonexistent"],
    ):
        with pytest.raises(SystemExit):
            main(argv)
        assert "Expected" in capsys.readouterr().err


def test_policies_lists_namespaces_that_fail_to_import(monkeypatch, capsys):
    from abc_rl import runner

    monkeypatch.setitem(runner.NAMESPACE_MODULES, "broken", "abc_rl.does_not_exist")
    assert main(["policies"]) == 0
    assert "broken:* unavailable: ModuleNotFoundError" in capsys.readouterr().err


def test_rerun_rebuilds_the_recorded_env_config():
    from abc_rl.cli import _recorded_env_config

    cfg = EnvConfig(image_size=(60, 80), auto_views=("top", "left_wrist"), max_feedback_chars=99)
    assert _recorded_env_config(json.loads(json.dumps(cfg.to_dict()))) == cfg
