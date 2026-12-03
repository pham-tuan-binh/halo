"""Command-line defaults and wiring, without a simulator."""

from __future__ import annotations

import pytest
from abc_rl import cli


@pytest.fixture
def batches(monkeypatch, tmp_path):
    calls: list[dict] = []

    def fake_run_batch(spec, task, seeds, **kw):
        calls.append({"spec": spec, "task": task, "seeds": seeds, **kw})
        reward = 0.8 if spec != "noop" else 0.0
        return {"aggregate": {"mean_native_reward": reward}}

    monkeypatch.setattr(cli, "run_batch", fake_run_batch)
    monkeypatch.chdir(tmp_path)
    return calls


def test_validate_handover_defaults_to_seeds_the_gold_controller_attempts(batches):
    assert cli.main(["validate", "--task", "handover", "--batch-id", "v"]) == 0
    assert [c["spec"] for c in batches] == ["scripted:handover", "noop"]
    assert {c["seeds"] for c in batches} == {"5,7,8,11,12"}


def test_validate_explicit_seeds_override_the_task_default(batches):
    cli.main(["validate", "--task", "bottle_placement", "--seeds", "3-4", "--batch-id", "v"])
    assert {c["seeds"] for c in batches} == {"3-4"}


def test_validate_passes_reset_options_to_both_policies(batches):
    cli.main(["validate", "--task", "bottle_placement", "--option", "bottle_count=2"])
    assert [c["options"] for c in batches] == [{"bottle_count": 2}] * 2


def test_help_states_each_default_once(capsys):
    with pytest.raises(SystemExit):
        cli.main(["validate", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "(default: None)" not in text and "(default: False)" not in text
    assert "(default: 0.1)" in text


def test_help_shows_a_zero_default(capsys):
    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])
    assert "scene seed (default: 0)" in " ".join(capsys.readouterr().out.split())
