"""VLM policy end-to-end through the shared runner, offline (mock model, fake backend)."""

from __future__ import annotations

import json

import pytest

runner = pytest.importorskip("abc_rl.runner")
env_mod = pytest.importorskip("abc_rl.env")

from abc_rl.adapters.base import ProviderError  # noqa: E402
from abc_rl.adapters.mock import MockChatClient  # noqa: E402
from abc_rl.policies.vlm import VLMConfig, VLMPolicy  # noqa: E402


def _env():
    return env_mod.AbcCodeEnv(
        env_mod.EnvConfig(backend="fake", record_video=False, sandbox="inprocess")
    )


def test_registry_resolves_vlm_specs():
    pol = runner.make_policy("vlm:mock")
    assert isinstance(pol, VLMPolicy) and pol.name == "vlm:mock:mock-1"


def test_mock_episode_through_run_episode(tmp_path):
    pol = runner.make_policy("vlm:mock")
    s = runner.run_episode(_env(), pol, "handover", 0, out_dir=tmp_path / "ep")
    assert not s.infrastructure_failure, s.error
    assert s.terminal_reason == "agent_done"
    assert s.cell_statuses == ["ok", "ok", "ok"]
    doc = json.loads((tmp_path / "ep" / "episode.json").read_text())
    po = doc["turns"][0]["policy_output"]
    assert po["code"] == doc["turns"][0]["input_cell"]
    assert po["n_images_sent"] >= 1 and po["prompt_sha256"]
    # The model saw the SDK description and the feedback of the previous cell,
    # and never any evaluator output.
    call1 = pol.client.calls[1]
    assert "Robot SDK" in call1["system"]
    last_user = call1["messages"][-1].text
    assert "Cell 1 status: ok" in last_user
    for msg in call1["messages"]:
        for leaked in ("reward", "handover_verdict", "ever_success", "native"):
            assert leaked not in msg.text.lower()


def test_no_code_is_policy_failure_not_infra(tmp_path):
    pol = VLMPolicy(MockChatClient(["I won't write code."]), VLMConfig())
    from abc_harness.contract import EpisodeLimits

    s = runner.run_episode(
        _env(), pol, "handover", 0, limits=EpisodeLimits(max_turns=2), out_dir=tmp_path / "ep"
    )
    assert not s.infrastructure_failure
    assert s.terminal_reason == "turn_budget"
    assert s.cell_statuses == ["ok", "ok"]


def test_provider_error_is_infrastructure_failure(tmp_path):
    client = MockChatClient(
        ["x"], errors={i: ProviderError("quota", transient=True, status=429) for i in range(10)}
    )
    pol = VLMPolicy(client, VLMConfig(max_retries=1), sleep=lambda s: None)
    s = runner.run_episode(_env(), pol, "handover", 0, out_dir=tmp_path / "ep")
    assert s.infrastructure_failure and s.terminal_reason == "infrastructure_failure"
    assert "ProviderError" in (s.error or "")
