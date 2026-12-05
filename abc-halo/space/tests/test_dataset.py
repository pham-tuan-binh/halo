"""The teacher-set index: offsets, filters, episode views, image context marks, sources."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from abc_space import dataset as ds
from PIL import Image

EP = "spell.reach-s5-mild-k0-teach"
SYSTEM = {"role": "system", "content": "You control a bimanual robot."}


def _img(root: Path, name: str) -> dict:
    path = root / "images" / EP / "images" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), (30, 120, 60)).save(path)
    # The generating host's absolute root, which the index must drop.
    return {"type": "image", "image": f"/home/gcpuser/abc-runs/x/sft/images/{EP}/images/{name}"}


def _user(text: str, label: str, image: dict | None) -> dict:
    parts = [
        {"type": "text", "text": text},
        {"type": "text", "text": f"[image: camera top, {label}]"},
    ]
    parts.append(image or {"type": "text", "text": "(image omitted from older turns)"})
    return {"role": "user", "content": parts}


def _reply(k: int) -> dict:
    return {"role": "assistant", "content": f"Plan {k}.\n\n```python\nprint({k})\n```"}


def _write_set(root: Path) -> None:
    """Three per-turn rows of one episode (image history 1) plus one other episode, and episodes.jsonl."""
    sft = root / "sft"
    sft.mkdir(parents=True)
    imgs = [_img(sft, f"t0{i}_top.png") for i in range(3)]
    obs = [f"# Task\nreach {i}" if i == 0 else f"# Result of cell {i}\nok" for i in range(3)]
    rows = []
    for turn in (1, 2, 3):
        msgs = [SYSTEM]
        for i in range(turn):
            keep = i == turn - 1  # only the newest user turn keeps its image
            msgs.append(
                _user(
                    obs[i],
                    "auto:reset" if i == 0 else f"auto:after cell {i}",
                    imgs[i] if keep else None,
                )
            )
            msgs.append(_reply(i + 1))
        rows.append(
            {
                "messages": json.dumps(msgs),
                "id": f"{EP}-t0{turn}",
                "episode": EP,
                "task": "spell.reach",
                "turn": turn,
                "rung": "reach",
                "family": "spell",
                "phase": ["probe1", "go", "check"][turn - 1],
                "perturbation": "mild",
            }
        )
    rows.append(
        {
            "messages": json.dumps([SYSTEM, _user("# Task\nx", "auto:reset", None), _reply(1)]),
            "id": "handover.touch-s1-t01",
            "episode": "handover.touch-s1",
            "task": "handover.touch",
            "turn": 1,
            "rung": "touch",
            "family": "handover",
            "phase": "probe1",
            "perturbation": "strong",
        }
    )
    with open(sft / "train.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summary = {
        "terminal_reason": "success",
        "settled_success": True,
        "improvement": 1.0,
        "turns": 3,
    }
    with open(root / "episodes.jsonl", "w") as fh:
        fh.write(
            json.dumps({"id": EP, "summary": summary, "phases": ["probe1", "go", "check"]}) + "\n"
        )


@pytest.fixture
def index(tmp_path: Path) -> ds.DatasetIndex:
    _write_set(tmp_path / "set")
    return ds.open_set(ds.SetSpec("set", str(tmp_path / "set")))


def test_index_groups_rows_by_episode_and_reads_rows_by_offset(index: ds.DatasetIndex) -> None:
    assert index.n_rows == 4
    assert sorted(index.episodes) == sorted([EP, "handover.touch-s1"])
    ep = index.episodes[EP]
    assert [r.tags["turn"] for r in ep.rows] == [1, 2, 3]
    assert index.read_row(ep.rows[1])["id"] == f"{EP}-t02"
    assert "messages" not in ep.rows[0].tags


def test_filters_match_last_row_tags_and_any_row_phase(index: ds.DatasetIndex) -> None:
    assert index.filter_columns()[:3] == ["rung", "family", "task"]
    assert index.values("rung") == ["reach", "touch"]
    assert [e.episode for e in index.select({"rung": ["touch"]})] == ["handover.touch-s1"]
    # "go" is the phase of the episode's second row only.
    assert [e.episode for e in index.select({"phase": ["go"]})] == [EP]
    assert index.select({"rung": ["touch"], "phase": ["go"]}) == []
    assert len(index.select({"rung": []})) == 2


def test_episode_view_marks_images_in_context_per_turn(index: ds.DatasetIndex) -> None:
    view = index.episode_view(EP)
    assert [t.turn for t in view.turns] == [1, 2, 3]
    assert [t.phase for t in view.turns] == ["probe1", "go", "check"]
    # Turn 3's request kept only the newest image; the two older ones were dropped.
    marks = [(where, slot.in_context) for where, slot in view.turns[2].context]
    assert marks == [("reset", False), ("after cell 1", False), ("after cell 2", True)]
    newest = view.turns[2].images[0]
    assert newest.path is not None and newest.path.name == "t02_top.png"
    assert view.turns[0].code == "print(1)" and view.turns[0].plan == "Plan 1."
    assert view.turns[0].result.startswith("# Result of cell 1")
    assert view.turns[2].result is None
    assert view.outcome["success"] is True and view.outcome["phases"] == ["probe1", "go", "check"]


def test_image_paths_never_leave_the_set(index: ds.DatasetIndex, tmp_path: Path) -> None:
    secret = tmp_path / "secret.png"
    Image.new("RGB", (4, 4)).save(secret)
    assert index.image_path(f"/x/images/{EP}/images/../../../../secret.png") is None
    assert index.image_path("/etc/passwd") is None


def test_separate_image_and_episode_sources(tmp_path: Path) -> None:
    _write_set(tmp_path / "base")
    rows = tmp_path / "c3"
    rows.mkdir()
    (rows / "train.jsonl").write_bytes((tmp_path / "base/sft/train.jsonl").read_bytes())
    spec = ds.parse_sets(f"c3={rows}|images={tmp_path / 'base/sft'}|episodes={tmp_path / 'base'}")[
        0
    ]
    index = ds.open_set(spec)
    view = index.episode_view(EP)
    assert view.turns[2].images[0].path is not None
    assert view.outcome["terminal_reason"] == "success"


def test_parse_sets() -> None:
    specs = ds.parse_sets("a=/d/a; hf://org/repo@v1/sft ;b=hf://org/b|images=/i")
    assert [(s.name, s.spec, s.images) for s in specs] == [
        ("a", "/d/a", None),
        ("repo", "hf://org/repo@v1/sft", None),
        ("b", "hf://org/b", "/i"),
    ]
    with pytest.raises(ValueError):
        ds.parse_sets("a=/x|colour=red")


def test_hub_source_parses_repo_revision_and_subdir() -> None:
    src = ds.HubSource("hf://org/teacher-v4@abc123/sft")
    assert (src.repo_id, src.revision, src.subdir, src.name) == (
        "org/teacher-v4",
        "abc123",
        "sft",
        "teacher-v4",
    )
    src._files = {"sft/train.jsonl", "sft/images/e/images/a.png"}  # listing stub: no network
    assert src.exists("train.jsonl") and not src.exists("episodes.jsonl")
    assert src.path("../x") is None


def test_split_reply() -> None:
    assert ds.split_reply("plan\n```python\nx = 1\n```\n") == ("plan", "x = 1")
    assert ds.split_reply("no code here") == ("no code here", None)


def test_large_set_index_stays_small(tmp_path: Path) -> None:
    """11k rows index without keeping the messages column."""
    root = tmp_path / "big"
    root.mkdir()
    msgs = json.dumps([SYSTEM, {"role": "user", "content": "x" * 2000}, _reply(1)])
    with open(root / "train.jsonl", "w") as fh:
        for i in range(11_000):
            fh.write(
                json.dumps(
                    {"messages": msgs, "episode": f"e{i // 3}", "turn": i % 3 + 1, "rung": "reach"}
                )
                + "\n"
            )
    index = ds.open_set(ds.SetSpec("big", str(root)))
    assert index.n_rows == 11_000 and len(index.episodes) == 3667
    assert all("messages" not in r.tags for e in list(index.episodes.values())[:50] for r in e.rows)
