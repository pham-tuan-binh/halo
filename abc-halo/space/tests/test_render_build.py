"""Rendering escapes untrusted text; the build check refuses what a Space repo must not hold."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from abc_space.render import LiveTranscript, final_markdown

SPACE = Path(__file__).resolve().parents[1]


def test_model_output_is_escaped() -> None:
    page = LiveTranscript("t")
    page.add(
        {
            "kind": "reply",
            "turn": 1,
            "text": "<script>alert(1)</script>\n```python\nx='<img src=x onerror=alert(1)>'\n```",
        }
    )
    page.add({"kind": "result", "turn": 1, "text": "<b>bold</b>", "images": [], "status": "ok"})
    html = page.html()
    assert "<script>" not in html and "<img src=x" not in html and "<b>bold</b>" not in html
    assert "&lt;script&gt;" in html


def test_final_markdown_reports_score_and_recorded() -> None:
    event = {
        "kind": "final",
        "outcome": {
            "improvement": 0.5,
            "success": False,
            "terminal_reason": "agent_done",
            "handover_verdict": "dropped",
        },
        "turns": 3,
        "wall_s": 9.0,
    }
    text = final_markdown(event, {"objective": 0.5, "success": False, "turns": 3})
    assert "0.500" in text and "dropped" in text and "Recorded in the eval" in text
    assert "another seed" in final_markdown(
        {"kind": "error", "message": "InfrastructureError: Reset failed: x"}
    )


def _build_module():
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("space_build", SPACE / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_check_refuses_large_files_symlinks_data_and_secrets(tmp_path: Path) -> None:
    build = _build_module()
    (tmp_path / "ok.py").write_text("x = 1\n")
    assert build.check(tmp_path) == []
    (tmp_path / "big.py").write_bytes(b"#" * (build.MAX_BYTES + 1))
    (tmp_path / "img.png").write_bytes(b"\x89PNG")
    (tmp_path / "keys.py").write_text("TOKEN = 'hf_" + "a" * 34 + "'\n")
    os.symlink(tmp_path / "ok.py", tmp_path / "link.py")
    problems = "\n".join(build.check(tmp_path))
    for word in ("over 200 KB", "data or image", "credential", "symlink"):
        assert word in problems


def test_build_refuses_an_output_inside_the_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    build = _build_module()
    monkeypatch.setattr("sys.argv", ["build.py", "--out", str(SPACE / "out")])
    with pytest.raises(SystemExit, match="outside the repository"):
        build.main()


def test_build_stages_a_checked_space(tmp_path: Path) -> None:
    build = _build_module()
    record = build.build(tmp_path / "space")
    out = tmp_path / "space"
    for rel in (
        "app.py",
        "Dockerfile",
        "README.md",
        "vendor/halo/__init__.py",
        "vendor/abc_rl/env.py",
        "vendor/abc_halo/environment.py",
        "vendor/fetch_abc.py",
        "contracts/signal-v3.yaml",
    ):
        assert (out / rel).is_file(), rel
    assert record["files"] > 100 and build.check(out) == []
    assert (out / "README.md").read_text().startswith("---\n") and "sdk: docker" in (
        out / "README.md"
    ).read_text()
