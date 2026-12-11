"""eval_abc.py end to end against a stub OpenAI-compatible server (fake simulator backend)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("halo.environments.registry", reason="Halo is not importable in this venv")

_ABC_HALO = Path(__file__).resolve().parents[1]
_REPLY = "Plan: report the gripper, then finish.\n```python\nprint(robot.state().left.gripper)\ndone('ok')\n```"


class _ChatStub(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        reply = {
            "id": "stub",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", "stub"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": _REPLY},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def stub_server():
    _ChatStub.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatStub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def _dataset(tmp_path: Path, sdk_profile: str = "minimal") -> Path:
    rows = [
        {
            "prompt": "handover",
            "task": "handover",
            "seed": s,
            "perturbation": "none",
            "sdk_profile": sdk_profile,
        }
        for s in (0, 2)
    ]
    path = tmp_path / "eval.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.mark.parametrize(
    ("observation", "training_config"),
    [("text", None), ("image", None), ("image", "configs/signal-v3-cap20.yaml")],
)
def test_eval_scores_each_row_through_a_served_model(
    tmp_path, stub_server, observation, training_config
):
    out = tmp_path / "results.json"
    env_kwargs = {
        "backend": "fake",
        "sandbox": "inprocess",
        "image_size": [64, 96],
        "observation": observation,
    }
    cmd = [
        sys.executable,
        str(_ABC_HALO / "evaluation" / "eval_abc.py"),
        "--env_type=abc_code",
        f"--dataset={_dataset(tmp_path, 'minimal' if training_config is None else 'minimal_v2_unaided')}",
        "--context_fields",
        "task",
        "seed",
        "perturbation",
        "sdk_profile",
        "--group_by=task",
        f"--base_url={stub_server}",
        "--model=stub",
        "--api_key=none",
        "--num_examples=0",
        f"--env_kwargs={json.dumps(env_kwargs)}",
        f"--output_path={out}",
        "--max_workers=1",
    ]
    if training_config is not None:
        cmd += [f"--training_config={_ABC_HALO / training_config}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=_ABC_HALO.parent)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert out.exists()
    assert '"error": "' not in out.read_text()  # an episode that raised is scored 0 with its error
    assert len(_ChatStub.requests) == 2  # one turn per row: the reply calls done()
    messages = _ChatStub.requests[0]["messages"]
    assert messages[0]["role"] == "system" and "uncalibrated" in messages[0]["content"]
    if training_config is not None:
        # The run's contract reaches the request: thinking off, its per-turn token cap.
        assert _ChatStub.requests[0]["chat_template_kwargs"]["enable_thinking"] is False
        assert _ChatStub.requests[0]["max_tokens"] == 1536
    content = messages[1]["content"]
    if observation == "text":
        assert isinstance(content, str)
    else:
        urls = [p["image_url"]["url"] for p in content if p["type"] == "image_url"]
        assert len(urls) == 1 and urls[0].startswith("data:image/png;base64,")
