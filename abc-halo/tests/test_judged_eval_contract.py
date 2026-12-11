"""The judged eval's rollout contract: cap 20 (contract v3) by default, with its vLLM limits."""

from __future__ import annotations

import sys
from pathlib import Path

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


def test_another_contract_takes_the_default_limits_and_explicit_limits_win():
    a = judged_eval.parse(_MODEL + ["--contract", "configs/signal-v3-cap20-deploy.yaml"])
    assert a.contract == "configs/signal-v3-cap20-deploy.yaml"
    assert (a.max_images, a.max_model_len) == (24, 65536)
    a = judged_eval.parse(_MODEL + ["--max-images", "10", "--max-model-len", "40000"])
    assert (a.max_images, a.max_model_len) == (10, 40000)
