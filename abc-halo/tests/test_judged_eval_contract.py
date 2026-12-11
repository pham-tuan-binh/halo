"""The judged eval's rollout contract: cap 20 (contract v3) by default, the GRPO pilot's by flag, each with its vLLM limits."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ABC_HALO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ABC_HALO))

from evaluation import judged_eval  # noqa: E402

_MODEL = ["--model", "Qwen/Qwen3.5-9B"]


def test_default_is_cap20_with_its_serving_limits():
    a = judged_eval.parse(_MODEL)
    assert a.contract == "configs/signal-v3-cap20.yaml"
    assert (a.max_images, a.max_model_len) == (24, 65536)
    text = (_ABC_HALO / a.contract).read_text()
    assert "\nmax_turns: 20" in text and "max_prompt_images: 24" in text


@pytest.mark.parametrize("argv", [["--pilot-contract"], ["--contract", "configs/grpo-pilot-9b-reach.yaml"]])
def test_pilot_contract_selectable_with_its_limits(argv):
    a = judged_eval.parse(_MODEL + argv)
    assert a.contract == "configs/grpo-pilot-9b-reach.yaml"
    assert (a.max_images, a.max_model_len) == (6, 32768)


def test_explicit_limits_win_and_conflicting_contracts_fail():
    a = judged_eval.parse(_MODEL + ["--max-images", "10", "--max-model-len", "40000"])
    assert (a.max_images, a.max_model_len) == (10, 40000)
    with pytest.raises(SystemExit):
        judged_eval.parse(_MODEL + ["--pilot-contract", "--contract", "configs/signal-v3-cap20.yaml"])
