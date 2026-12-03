"""SFT rows rebuilt from a trace equal the requests the VLM policy made during the episode."""

from __future__ import annotations

import json

import pytest

runner = pytest.importorskip("abc_rl.runner")
env_mod = pytest.importorskip("abc_rl.env")

from abc_rl.adapters.mock import MockChatClient  # noqa: E402
from abc_rl.adapters.openai_compat import OpenAICompatChatClient  # noqa: E402
from abc_rl.adapters.sft_dataset import (  # noqa: E402
    assistant_reply,
    episode_rows,
    plan_from_cell,
    write_dataset,
)
from abc_rl.policies.vlm import VLMConfig, VLMPolicy, extract_code  # noqa: E402

_CELLS = (
    "# Look at the table.\nshow(robot.look('top'), label='top view')\nprint('looked=1')\n",
    "# Small test motion.\np = robot.state().left.pose\nrobot.move(left=p.offset(dz=0.02))\n",
    "s = robot.state()\nprint(s.left.gripper)\n",
    "# Finish.\ndone('finished')\n",
)


def _mock_episode(tmp_path, config: VLMConfig):
    replies = [f"Plan for cell {i}.\n\n```python\n{cell}```" for i, cell in enumerate(_CELLS)]
    policy = VLMPolicy(MockChatClient(replies), config)
    env = env_mod.AbcCodeEnv(
        env_mod.EnvConfig(backend="fake", record_video=False, sandbox="inprocess")
    )
    summary = runner.run_episode(env, policy, "handover", 0, out_dir=tmp_path / "ep")
    assert not summary.infrastructure_failure, summary.error
    return policy, tmp_path / "ep"


def _strip_images(messages):
    out = []
    for message in messages:
        content = message["content"]
        if not isinstance(content, str):
            content = [
                {"type": "image_url"} if part["type"] == "image_url" else part for part in content
            ]
        out.append({"role": message["role"], "content": content})
    return out


def test_rows_equal_the_requests_sent_during_the_episode(tmp_path):
    config = VLMConfig(max_image_turns=1)
    policy, run_dir = _mock_episode(tmp_path, config)
    converted = episode_rows(run_dir, config=config)
    encoder = OpenAICompatChatClient("x")
    assert len(converted.rows) == len(policy.client.calls) == len(_CELLS)
    for row, call in zip(converted.rows, policy.client.calls, strict=True):
        sent = encoder.to_provider(call["system"], call["messages"])
        assert _strip_images(row["prompt"]) == _strip_images(sent)


def test_image_references_point_at_copied_files(tmp_path):
    _, run_dir = _mock_episode(tmp_path, VLMConfig())
    out = tmp_path / "data" / "train.jsonl"
    manifest = write_dataset([run_dir], out)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    urls = [
        part["image_url"]["url"]
        for row in rows
        for message in row["prompt"]
        if not isinstance(message["content"], str)
        for part in message["content"]
        if part["type"] == "image_url"
    ]
    assert urls and all((out.parent / url).is_file() for url in urls)
    assert manifest["n_rows"] == len(rows) == len(_CELLS)


def test_image_history_cap_matches_the_policy(tmp_path):
    _, run_dir = _mock_episode(tmp_path, VLMConfig(max_image_turns=1))
    last = episode_rows(run_dir, config=VLMConfig(max_image_turns=1)).rows[-1]["prompt"]
    text = json.dumps(last)
    assert "image omitted to save context" in text


def test_recorded_vlm_reply_is_kept_verbatim():
    reply = "I will look.\n\n```python\nprint(1)\n```"
    turn = {"input_cell": "print(1)\n", "policy_output": {"raw_text": reply}}
    assert assistant_reply(turn) == reply


def test_scripted_cell_becomes_plan_and_one_python_block():
    cell = "# Park the arms, then look.\n# Second line.\npark()\nprint('ok=1')\n"
    reply = assistant_reply({"input_cell": cell, "policy_output": {"raw_text": cell}})
    extraction = extract_code(reply)
    assert extraction.rule == "single" and extraction.code == cell
    assert reply.startswith(plan_from_cell(cell))
    assert plan_from_cell(cell) == "Park the arms, then look. Second line."


def test_plan_falls_back_when_cell_has_no_leading_comment():
    assert plan_from_cell("print(1)\n").startswith("Run the next step")
