"""Publishing the training set (``dataset/publish/``): a row survives the Hub format unchanged, the contamination key
catches a rung task meeting its full task's scene, the secrets scan sees paths and tokens, and the upload refuses
without an explicit visibility and confirmation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("datasets")

from dataset.publish import upload  # noqa: E402
from dataset.publish.publish import PathMap, _contamination, _secrets, _to_hub_row, from_hub_row  # noqa: E402


def _row(run: Path) -> dict:
    (run / "rows/images/ep/images").mkdir(parents=True)
    (run / "rows/images/ep/images/t00.png").write_bytes(b"\x89PNG fake")
    messages = [
        {"role": "system", "content": "You control a bimanual robot."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "# Task\nPick it up."},
                {"type": "image", "image": str(run / "rows/images/ep/images/t00.png")},
            ],
        },
        {"role": "assistant", "content": "I read it at (100, 200).\n```python\nprint(1)\n```"},
    ]
    return {"id": "ep-t01", "task": "spell.grasp_lift", "seed": 5, "messages": json.dumps(messages)}


def test_a_row_survives_the_hub_format(tmp_path):
    row = _row(tmp_path / "run")
    paths = PathMap(tmp_path / "run", json.loads(row["messages"])[1]["content"][1]["image"])
    hub = _to_hub_row(row, paths, tmp_path / "run")
    assert hub["images"] == [{"bytes": b"\x89PNG fake", "path": "rows/images/ep/images/t00.png"}]
    want = json.loads(row["messages"])
    want[1]["content"][1]["image"] = "rows/images/ep/images/t00.png"
    assert from_hub_row(hub) == want
    assert hub["seed"] == 5 and "messages" not in {k for k in row if k not in hub}


def test_an_unknown_message_part_fails_loud(tmp_path):
    row = _row(tmp_path / "run")
    msgs = json.loads(row["messages"])
    msgs[1]["content"].append({"type": "video", "video": "x"})
    row["messages"] = json.dumps(msgs)
    paths = PathMap(tmp_path / "run", msgs[1]["content"][1]["image"])
    with pytest.raises(SystemExit, match="unknown message part"):
        _to_hub_row(row, paths, tmp_path / "run")


def test_contamination_compares_scenes_not_task_names(tmp_path):
    (tmp_path / "episodes.jsonl").write_text(
        json.dumps({"task": "put_relative.reach", "seed": 12000}) + "\n"
    )
    items = {
        "fixed": [{"task": "put_relative", "seed": 12000}],
        "other": [{"task": "spell.reach", "seed": 15000}],
    }
    out = _contamination([{"task": "put_relative.reach", "seed": 12000}], items, tmp_path)
    assert out["items"]["fixed"]["shared"] == 1
    assert out["items"]["other"]["shared"] == 0
    assert not out["ok"]


def test_the_secrets_scan_sees_paths_tokens_and_addresses():
    found: dict[str, list] = {}
    _secrets(
        "cell ran in /home/someone/abc-runs with hf_"
        + "a" * 34
        + " for a@b.org from gs://my-bucket",
        found,
    )
    assert {"home_path", "hf_token", "email", "bucket_uri"} <= set(found)
    clean: dict[str, list] = {}
    _secrets("The gripper reads (257, 578) in image A; finger gap (mm): 55.1", clean)
    assert clean == {}


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--repo", "a/b", "--private"], "refused: pass --i-confirm-upload"),
        (
            ["--repo", "a/b", "--i-confirm-upload"],
            "2",
        ),  # argparse: --private or --public is required
    ],
)
def test_the_upload_refuses_without_confirmation_and_visibility(
    tmp_path, monkeypatch, argv, message
):
    monkeypatch.setattr(sys, "argv", ["upload", str(tmp_path), *argv])
    with pytest.raises(SystemExit) as e:
        upload.main()
    assert str(e.value).startswith(message)


def test_the_upload_refuses_a_repo_the_card_does_not_name(tmp_path, monkeypatch):
    (tmp_path / "checks").mkdir()
    (tmp_path / "checks/validation.json").write_text(json.dumps({"ok": True}))
    (tmp_path / "README.md").write_text('rows = load_dataset("owner/right", "sft")')
    monkeypatch.setattr(
        sys,
        "argv",
        ["upload", str(tmp_path), "--repo", "owner/wrong", "--public", "--i-confirm-upload"],
    )
    with pytest.raises(SystemExit, match="written for"):
        upload.main()
