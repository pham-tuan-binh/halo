"""The live runner on the kinematic fake backend: Halo's loop, the event stream, the model request
through the stub server, the wall-clock cap and the trace. Needs Halo importable."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import HALO_AVAILABLE

pytestmark = pytest.mark.skipif(
    not HALO_AVAILABLE, reason="needs Halo importable (abc-halo/.venv-halo)"
)

ABC_HALO = Path(__file__).resolve().parents[2]
CONTRACT = ABC_HALO / "baseline-sample/signal/configs/signal-v3.yaml"
FAKE = {"backend": "fake", "sandbox": "inprocess", "image_size": [96, 128]}
REPLIES = [
    "Look first.\n\n```python\nprint(robot.state())\n```",
    "Finish.\n\n```python\ndone('test')\n```",
]


def _request(**kw):
    from abc_space.live import EpisodeRequest  # noqa: PLC0415

    return EpisodeRequest(
        contract=str(CONTRACT),
        task="handover",
        seed=5,
        perturbation="none",
        env_overrides=FAKE,
        **kw,
    )


def test_recorded_replies_stream_every_turn(tmp_path: Path) -> None:
    from abc_space.live import RecordedController, stream_episode  # noqa: PLC0415

    events = list(
        stream_episode(_request(), RecordedController("recorded", replies=REPLIES), tmp_path)
    )
    kinds = [e["kind"] for e in events]
    assert kinds == [
        "reset",
        "request",
        "reply",
        "result",
        "request",
        "reply",
        "result",
        "final",
    ], kinds
    reset = events[0]
    assert (
        "Do not stop early." in reset["system"] and "turns run out" not in reset["system"]
    )  # contract v3
    assert reset["abc"]["sdk_profile"] == "minimal_v2_unaided"
    assert reset["images"] and Path(reset["images"][0][1]).is_file()
    assert events[1]["images_in_context"] == 1
    assert events[4]["images_in_context"] >= 2  # v3 keeps every turn's images
    final = events[-1]
    assert final["turns"] == 2 and final["outcome"]["terminal_reason"] == "agent_done"
    assert (tmp_path / "trace/episode.json").is_file() and final["replay_html"]


def test_model_requests_go_through_the_endpoint_with_the_contract_sampling(tmp_path: Path) -> None:
    from abc_space import stub_server  # noqa: PLC0415
    from abc_space.live import ModelController, stream_episode  # noqa: PLC0415

    server, handler = stub_server.start(REPLIES)
    try:
        controller = ModelController(
            "model",
            base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
            model="m",
            api_key="sk-test-not-a-real-key",
        )
        events = list(stream_episode(_request(), controller, tmp_path))
    finally:
        server.shutdown()
    assert events[-1]["kind"] == "final" and events[-1]["turns"] == 2
    asked = handler.requests
    assert [r["turn"] for r in asked] == [0, 1]
    assert all(r["has_auth"] for r in asked)
    assert asked[0]["temperature"] == 0.7 and asked[0]["max_tokens"] == 1536
    assert asked[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert asked[0]["images"] == 1 and asked[1]["images"] >= 2
    assert "sk-test-not-a-real-key" not in repr(controller)


def test_wall_clock_cap_ends_the_episode_and_still_grades_it(tmp_path: Path) -> None:
    from abc_space.live import RecordedController, stream_episode  # noqa: PLC0415

    events = list(
        stream_episode(_request(max_wall_s=0.0), RecordedController("r", replies=REPLIES), tmp_path)
    )
    final = events[-1]
    assert final["kind"] == "final" and final["turns"] == 0
    assert "wall-clock cap" in final["stopped"]


def test_a_reset_failure_is_reported_not_raised(tmp_path: Path) -> None:
    from abc_space.live import EpisodeRequest, RecordedController, stream_episode  # noqa: PLC0415

    req = EpisodeRequest(contract=str(CONTRACT), task="no_such_task", seed=0, env_overrides=FAKE)
    events = list(stream_episode(req, RecordedController("r", replies=REPLIES), tmp_path))
    assert events[-1]["kind"] == "error" and "no_such_task" in events[-1]["message"]
