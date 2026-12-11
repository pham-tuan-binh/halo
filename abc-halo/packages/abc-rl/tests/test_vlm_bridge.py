"""File bridge tests with a scripted server thread."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from abc_harness.contract import ArmState, ImageRef, Observation, Pose, RobotState
from abc_rl.adapters.base import ProviderError
from abc_rl.adapters.bridge import BridgeChatClient
from abc_rl.policies.vlm import VLMPolicy, make_vlm_policy

# packages/abc-rl/tests/ -> abc-halo/
_WORKSPACE = Path(__file__).resolve().parents[3]
_WAIT = _WORKSPACE / "pipeline" / "bridge_wait.py"


def _obs(turn: int = 0) -> Observation:
    arm = ArmState(Pose((0.3, 0.3, 0.25)), 1.0, (0.0,) * 6, 0.095)
    return Observation(
        instruction="Pick up the cube.",
        turn=turn,
        feedback="" if turn == 0 else "Cell 1 status: ok",
        images=[ImageRef(camera="top", label="auto", array=np.full((8, 12, 3), 200, np.uint8))],
        robot_state=RobotState(arm, arm, 0.0, 0),
        turns_remaining=5 - turn,
        physics_steps_remaining=1000,
        sdk_description="SDK" if turn == 0 else "",
        cell_status=None if turn == 0 else "ok",
    )


class _Server(threading.Thread):
    """Answers every request with ``reply(request_md)`` via the documented tmp + rename."""

    def __init__(self, bridge_dir: Path, reply, model: str = "test-model"):
        super().__init__(daemon=True)
        self.bridge_dir = bridge_dir
        self.reply = reply
        self.seen: list[str] = []
        self.stop = threading.Event()
        bridge_dir.mkdir(parents=True, exist_ok=True)
        (bridge_dir / "server.json").write_text(json.dumps({"model": model, "served_by": "test"}))

    def run(self):
        while not self.stop.is_set():
            out = subprocess.run(
                [
                    sys.executable,
                    str(_WAIT),
                    str(self.bridge_dir),
                    "--timeout-s",
                    "0.2",
                    "--poll-s",
                    "0.01",
                ],
                capture_output=True,
                text=True,
            ).stdout.strip()
            if out in ("DONE", "TIMEOUT", ""):
                if out == "DONE":
                    return
                continue
            request = Path(out)
            text = (request / "request.md").read_text()
            self.seen.append(request.name)
            (request / "response.md.tmp").write_text(self.reply(text))
            os.replace(request / "response.md.tmp", request / "response.md")


def test_bridge_round_trip_writes_request_files_and_returns_reply(tmp_path):
    server = _Server(tmp_path, lambda md: "Look.\n```python\nprint('ok')\n```\n")
    server.start()
    policy = VLMPolicy(BridgeChatClient("opus", bridge_dir=tmp_path, poll_s=0.01, timeout_s=30))
    policy.reset(_obs(0))
    assert policy.act(_obs(0)) == "print('ok')\n"
    assert policy.act(_obs(1)) == "print('ok')\n"
    server.stop.set()
    request = tmp_path / "req_0002"
    markdown = (request / "request.md").read_text()
    assert "=== SYSTEM ===" in markdown and "SDK" in markdown
    assert "<<IMAGE: img_01_top.png>>" in markdown and "<<IMAGE: img_02_top.png>>" in markdown
    assert (request / "img_01_top.png").read_bytes()[:4] == b"\x89PNG"
    data = json.loads((request / "request.json").read_text())
    assert [m["role"] for m in data["messages"]] == ["system", "user", "assistant", "user"]
    assert data["messages"][1]["content"][-2] == {
        "type": "image_url",
        "image_url": {"url": "img_01_top.png"},
    }
    assert (tmp_path / "PROTOCOL.md").exists()
    assert server.seen == ["req_0001", "req_0002"]
    meta = policy.last_metadata
    assert meta["model"] == "test-model" and meta["request_dir"].endswith("req_0002")
    assert meta["usage"]["estimated_input_tokens"] > 0


def test_bridge_conversation_id_changes_on_reset(tmp_path):
    server = _Server(tmp_path, lambda md: "```python\npass\n```")
    server.start()
    policy = VLMPolicy(BridgeChatClient(bridge_dir=tmp_path, poll_s=0.01, timeout_s=30))
    policy.reset(_obs(0))
    policy.act(_obs(0))
    policy.reset(_obs(0))
    policy.act(_obs(0))
    server.stop.set()
    first = json.loads((tmp_path / "req_0001" / "request.json").read_text())["conversation_id"]
    second = json.loads((tmp_path / "req_0002" / "request.json").read_text())["conversation_id"]
    assert first != second


def test_bridge_timeout_raises_provider_error_and_marks_abandoned(tmp_path):
    client = BridgeChatClient(bridge_dir=tmp_path, poll_s=0.01, timeout_s=0.05)
    policy = VLMPolicy(client)
    policy.reset(_obs(0))
    with pytest.raises(ProviderError, match="no response"):
        policy.act(_obs(0))
    assert (tmp_path / "req_0001" / "ABANDONED").exists()


def test_bridge_done_file_stops_waiting(tmp_path):
    client = BridgeChatClient(bridge_dir=tmp_path, poll_s=0.01, timeout_s=30)
    threading.Timer(0.1, lambda: (tmp_path / "DONE").write_text("")).start()
    start_s = time.monotonic()
    with pytest.raises(ProviderError, match="DONE"):
        VLMPolicy(client).act(_obs(0))
    assert time.monotonic() - start_s < 5


def test_bridge_wait_prints_done_when_nothing_pending(tmp_path):
    (tmp_path / "DONE").write_text("")
    out = subprocess.run(
        [sys.executable, str(_WAIT), str(tmp_path)], capture_output=True, text=True
    )
    assert out.stdout.strip() == "DONE" and out.returncode == 0


def test_bridge_spec_uses_env_bridge_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ABC_VLM_BRIDGE_DIR", str(tmp_path / "b"))
    policy = make_vlm_policy("bridge:opus")
    assert policy.name == "vlm:bridge:opus"
    assert policy.client.bridge_dir == tmp_path / "b"
