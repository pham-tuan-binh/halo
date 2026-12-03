"""Offline tests for the VLM policy, code extraction and the mock and openai adapters."""

from __future__ import annotations

import base64
import io
import json
import urllib.error

import numpy as np
import pytest
from abc_harness.contract import ArmState, ImageRef, Observation, Pose, RobotState
from abc_rl.adapters import make_chat_client, openai_compat, parse_spec
from abc_rl.adapters.base import ImagePart, Message, ProviderError, TextPart, encode_image
from abc_rl.adapters.mock import MockChatClient
from abc_rl.policies.vlm import (
    NO_CODE_REASK,
    SYSTEM_PROMPT_SHA256,
    SYSTEM_PROMPT_VERSION,
    VLMConfig,
    VLMPolicy,
    extract_code,
    make_vlm_policy,
)


def _state(turn: int = 0) -> RobotState:
    def arm(y_m: float) -> ArmState:
        return ArmState(Pose((0.3, y_m, 0.25), (0.0, 0.0, 1.0, 0.0)), 0.98, (0.0,) * 6, 0.093)

    return RobotState(arm(0.3), arm(-0.3), float(turn), turn * 100)


def _image(value: int = 0, camera: str = "top", label: str = "") -> ImageRef:
    return ImageRef(camera=camera, label=label, array=np.full((48, 64, 3), value, dtype=np.uint8))


def _obs(turn: int = 0, feedback: str = "", images=None, status=None) -> Observation:
    return Observation(
        instruction="Do the thing.",
        turn=turn,
        feedback=feedback,
        images=images if images is not None else [_image(turn)],
        robot_state=_state(turn),
        turns_remaining=12 - turn,
        physics_steps_remaining=60_000 - turn * 100,
        sdk_description="SDK-DESC-MARKER" if turn == 0 else "",
        cell_status=status,
    )


def _started(client, config: VLMConfig | None = None, **kwargs) -> VLMPolicy:
    policy = VLMPolicy(client, config, **kwargs)
    policy.reset(_obs(0))
    return policy


@pytest.mark.parametrize(
    "text,code,rule",
    [
        ("Plan.\n```python\nprint(1)\n```\n", "print(1)\n", "single"),
        ("Plan.\n```py\nx=1\n```", "x=1\n", "single"),
        ("Plan.\n```\nprint(2)\n```", "print(2)\n", "untagged"),
        ("a\n```python\nx=1\n```\nb\n```python\ny=2\n```", "x=1\n\ny=2\n", "concat"),
        ("```bash\nls\n```\n```python\nz=3\n```", "z=3\n", "single"),
        ("Plan\n```python\nprint(3)\nrobot.home(", "print(3)\nrobot.home(\n", "unterminated"),
        ("robot.home()\ndone('x')", "robot.home()\ndone('x')\n", "bare"),
        ("  ```Python\n  print(4)\n  ```", "  print(4)\n", "single"),
    ],
)
def test_extract_code_follows_documented_rules(text, code, rule):
    extraction = extract_code(text)
    assert extraction.code == code
    assert extraction.rule == rule


@pytest.mark.parametrize(
    "text", ["I would move left.", "", "```text\nhello\n```", "```python\n\n```"]
)
def test_extract_code_returns_none_without_python(text):
    extraction = extract_code(text)
    assert extraction.code is None and extraction.rule == "none"


def test_extract_code_keeps_reasoning_before_block():
    assert (
        extract_code("I see a red bottle.\n```python\nprint(1)\n```\n").reasoning
        == "I see a red bottle."
    )


def test_first_request_has_sdk_in_system_and_tagged_images():
    client = MockChatClient(["```python\nprint('hi')\n```"])
    policy = _started(client)
    observation = _obs(0, images=[_image(1, "top", "auto"), _image(2, "left_wrist")])
    assert policy.act(observation) == "print('hi')\n"
    call = client.calls[0]
    assert "SDK-DESC-MARKER" in call["system"] and "done(" in call["system"]
    (message,) = call["messages"]
    assert message.role == "user"
    assert "Do the thing." in message.text and "Turns remaining: 12" in message.text
    parts = message.parts
    for i, part in enumerate(parts):
        if isinstance(part, ImagePart):
            assert f"camera {part.camera!r}" in parts[i - 1].text
    assert [p.camera for p in parts if isinstance(p, ImagePart)] == ["top", "left_wrist"]


def test_follow_up_request_carries_feedback_and_history():
    client = MockChatClient(["```python\nprint(1)\n```", "ok\n```python\nprint(2)\n```"])
    policy = _started(client)
    policy.act(_obs(0))
    policy.act(_obs(1, feedback="stdout: 1", status="ok"))
    messages = client.calls[1]["messages"]
    assert [m.role for m in messages] == ["user", "assistant", "user"]
    assert "```python\nprint(1)" in messages[1].text
    assert "Cell status: ok" in messages[2].text and "stdout: 1" in messages[2].text


def test_image_history_keeps_first_and_last_k_observations():
    client = MockChatClient(["```python\npass\n```"])
    policy = _started(client, VLMConfig(max_image_turns=2, keep_first_images=True))
    policy.act(_obs(0))
    for turn in range(1, 6):
        policy.act(_obs(turn, feedback="f", status="ok"))
    users = [m for m in client.calls[-1]["messages"] if m.role == "user"]
    assert [i for i, m in enumerate(users) if m.n_images()] == [0, 4, 5]
    assert "image omitted" in users[2].text and "'top'" in users[2].text
    assert policy.last_metadata["n_images_sent"] == 3


def test_metadata_records_sampling_and_prompt_hash():
    client = MockChatClient(["Look first.\n```python\nprint(1)\n```"])
    policy = _started(client, VLMConfig(temperature=0.7, seed=3, max_tokens=1000))
    policy.act(_obs(0))
    meta = policy.last_metadata
    for key in ("raw_text", "code", "usage", "latency_s", "model", "stop_reason", "retries"):
        assert key in meta, key
    assert meta["reasoning"] == "Look first."
    assert meta["sampling"] == {"temperature": 0.7, "max_tokens": 1000, "seed": 3}
    assert meta["prompt_version"] == SYSTEM_PROMPT_VERSION
    assert meta["prompt_sha256"] == SYSTEM_PROMPT_SHA256
    assert client.calls[0]["temperature"] == 0.7 and client.calls[0]["seed"] == 3
    json.dumps(meta)
    json.dumps(policy.metadata)


def test_reply_without_code_reasks_once_then_returns_noop_cell():
    client = MockChatClient(["I am not sure.", "Still thinking."])
    policy = _started(client)
    code = policy.act(_obs(0))
    assert code.startswith("# policy: model reply contained no Python code block")
    compile(code, "<cell>", "exec")
    assert len(client.calls) == 2
    assert client.calls[1]["messages"][-1].text == NO_CODE_REASK
    assert policy.last_metadata["no_code"] is True and policy.last_metadata["reasked"] is True


def test_reask_reply_with_code_is_used_and_kept_in_history():
    client = MockChatClient(["no code here", "```python\nprint(5)\n```"])
    policy = _started(client)
    assert policy.act(_obs(0)) == "print(5)\n"
    assert policy.last_metadata["no_code"] is False
    policy.act(_obs(1, status="ok"))
    roles = [m.role for m in client.calls[-1]["messages"]]
    assert roles == ["user", "assistant", "user", "assistant", "user"]


def test_transient_provider_errors_are_retried_with_backoff():
    sleeps_s: list[float] = []
    errors = {0: ProviderError("429", transient=True), 1: ProviderError("503", transient=True)}
    client = MockChatClient(["```python\nprint(1)\n```"], errors=errors)
    policy = _started(client, VLMConfig(max_retries=3, backoff_s=1.0), sleep=sleeps_s.append)
    assert policy.act(_obs(0)) == "print(1)\n"
    assert sleeps_s == [1.0, 2.0]
    assert policy.last_metadata["retries"] == 2


def test_exhausted_retries_raise_provider_error():
    errors = {i: ProviderError("boom", transient=True) for i in range(10)}
    client = MockChatClient(["x"], errors=errors)
    policy = _started(client, VLMConfig(max_retries=2), sleep=lambda s: None)
    with pytest.raises(ProviderError):
        policy.act(_obs(0))
    assert len(client.calls) == 3
    assert policy.last_metadata["retries"] == 2


def test_permanent_provider_error_is_not_retried():
    client = MockChatClient(["x"], errors={0: ProviderError("404", transient=False, status=404)})
    policy = _started(client, sleep=lambda s: pytest.fail("unexpected retry"))
    with pytest.raises(ProviderError):
        policy.act(_obs(0))
    assert len(client.calls) == 1


def test_parse_spec_splits_adapter_model_and_url():
    assert parse_spec("vlm:bridge:opus") == ("bridge", "opus", {})
    assert parse_spec("openai:Qwen/Qwen3.5-9B@http://localhost:8000/v1") == (
        "openai",
        "Qwen/Qwen3.5-9B",
        {"base_url": "http://localhost:8000/v1"},
    )
    assert parse_spec("openai:qwen2.5vl:7b@http://h:11434/v1")[1] == "qwen2.5vl:7b"
    with pytest.raises(ValueError, match="Unknown VLM adapter 'vertex'"):
        parse_spec("vertex:claude-opus-4-5")


def test_make_vlm_policy_splits_config_and_client_options():
    policy = make_vlm_policy("mock", temperature=0.5, replies=["```python\nprint(1)\n```"], bogus=1)
    assert policy.name == "vlm:mock:mock-1" and policy.config.temperature == 0.5
    with pytest.raises(ValueError):
        make_chat_client("nope:x")


def test_encode_image_round_trips_png_and_resizes_jpeg():
    from PIL import Image

    array = np.zeros((10, 20, 3), np.uint8)
    array[2, 3] = (255, 0, 0)
    media_type, data = encode_image(array)
    assert media_type == "image/png"
    assert (np.asarray(Image.open(io.BytesIO(data))) == array).all()
    media_type, data = encode_image(np.zeros((100, 200, 3), np.uint8), fmt="jpeg", max_side_px=50)
    assert media_type == "image/jpeg" and Image.open(io.BytesIO(data)).size == (50, 25)


def test_openai_translation_uses_data_url_images():
    client = openai_compat.OpenAICompatChatClient("m", base_url="http://x/v1")
    messages = [
        Message("user", (TextPart("hello"), ImagePart("top", array=np.zeros((4, 4, 3), np.uint8)))),
        Message("assistant", (TextPart("```python\npass\n```"),)),
    ]
    out = client.to_provider("SYS", messages)
    assert out[0] == {"role": "system", "content": "SYS"}
    url = out[1]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,") and base64.b64decode(url.split(",", 1)[1])
    assert out[2] == {"role": "assistant", "content": "```python\npass\n```"}


def test_openai_http_503_is_transient_provider_error(monkeypatch):
    def fail(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, io.BytesIO(b"overloaded"))

    monkeypatch.setattr(openai_compat.urllib.request, "urlopen", fail)
    client = openai_compat.OpenAICompatChatClient("m", base_url="http://x/v1")
    with pytest.raises(ProviderError) as info:
        client.complete("s", [Message("user", (TextPart("hi"),))])
    assert info.value.transient and info.value.status == 503
