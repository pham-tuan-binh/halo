"""The HTTP API: a session per browser, cells through the sandbox, the model mode through a stub endpoint."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import needs_server, needs_simulator

pytestmark = [needs_simulator, needs_server]


@pytest.fixture
def client(tmp_path: Path):
    from abc_space.config import SpaceConfig  # noqa: PLC0415
    from abc_space.server import build_app  # noqa: PLC0415
    from abc_space.session import Limits  # noqa: PLC0415
    from abc_space.stub_server import serve  # noqa: PLC0415
    from fastapi.testclient import TestClient  # noqa: PLC0415

    # The stub answers with the reply for the turn the request is at; the model plays turn 2 here.
    stub = serve(
        ["(turn 1 is the visitor's)", "Look first.\n\n```python\nprint(robot.state())\n```"], 18011
    )
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>t</title>")
    cfg = SpaceConfig(
        data=tmp_path / "data",
        web=web,
        workdir=tmp_path / "work",
        limits=Limits(min_cell_interval_s=0.0),
        base_url="http://127.0.0.1:18011/v1",
        model="stub",
        api_key="sk-test-not-a-secret",
    )
    with TestClient(build_app(cfg)) as c:
        yield c
    stub.shutdown()


def test_config_never_shows_the_key(client) -> None:
    body = client.get("/api/config").text
    assert "sk-test-not-a-secret" not in body and '"state":"ready"' in body.replace(" ", "")


def test_a_cell_runs_and_only_its_browser_may_drive_the_session(client) -> None:
    start = client.post("/api/sessions", json={"task": "spell.reach", "seed": 3})
    assert start.status_code == 200, start.text
    sid = start.json()["id"]
    ran = client.post(f"/api/sessions/{sid}/cell", json={"code": "print('hello from the sandbox')"})
    (turn,) = ran.json()["turns"]
    assert "hello from the sandbox" in turn["feedback"] and turn["status"] == "ok"
    stranger = client.post(
        f"/api/sessions/{sid}/cell", json={"code": "print(1)"}, cookies={"abc_client": "other"}
    )
    assert stranger.status_code == 404
    model = client.post(f"/api/sessions/{sid}/model")
    assert model.status_code == 200, model.text
    assert model.json()["turns"][0]["reply"].startswith("Look first.")
    assert client.delete(f"/api/sessions/{sid}").status_code == 200


def test_a_new_session_replaces_the_browsers_old_one(client) -> None:
    first = client.post("/api/sessions", json={"task": "spell.reach", "seed": 3}).json()["id"]
    client.post("/api/sessions", json={"task": "spell.reach", "seed": 4})
    assert client.post(f"/api/sessions/{first}/cell", json={"code": "print(1)"}).status_code == 404
    assert client.get("/api/config").json()["limits"]["sessions"] == 1
