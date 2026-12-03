"""Self-contained HTML replay viewer for ``episode.json`` traces.

``write_replay(run_dir, inline=False)`` writes ``<run_dir>/replay.html`` that
opens from ``file://`` with no server and no network.  Images/video are
referenced by relative path, or embedded as data URIs with ``inline=True``.
``write_index(run_dirs, out)`` writes a list/compare page over several runs.
"""

from __future__ import annotations

import base64
import html
import json
import mimetypes
import os
from collections.abc import Iterable
from importlib import resources
from pathlib import Path
from typing import Any

from ..trace import load_episode


def _template(name: str) -> str:
    return resources.files(__package__).joinpath(name).read_text(encoding="utf-8")


def _embed_json(obj: Any) -> str:
    s = json.dumps(obj, separators=(",", ":"))
    return s.replace("</", "<\\/").replace("<!--", "<\\!--")


def _data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _collect_paths(doc: Any, out: set[str]) -> None:
    if isinstance(doc, dict):
        p = doc.get("path")
        if isinstance(p, str) and p.startswith("images/"):
            out.add(p)
        for v in doc.values():
            _collect_paths(v, out)
    elif isinstance(doc, list):
        for v in doc:
            _collect_paths(v, out)


def build_replay_html(
    run_dir: str | os.PathLike,
    *,
    inline: bool = False,
    title: str | None = None,
    page_dir: str | os.PathLike | None = None,
) -> str:
    """Replay page for ``run_dir``; artifact links are relative to ``page_dir`` (default the run)."""
    run_dir = Path(run_dir)
    doc = load_episode(run_dir)
    assets: dict[str, str] = {}
    video = doc.get("video") or {}
    if video.get("kind") == "frames" and video.get("n_frames"):
        video["frame_paths"] = [f"frames/{i:05d}.jpg" for i in range(int(video["n_frames"]))]
    if inline:
        paths: set[str] = set()
        _collect_paths(doc, paths)
        paths.update(video.get("frame_paths") or [])
        if video.get("kind") == "mp4" and video.get("path"):
            paths.add(video["path"])
        for p in sorted(paths):
            f = run_dir / p
            if f.is_file():
                assets[p] = _data_uri(f)
    doc["video"] = video
    t = (
        title
        or f"Replay · {doc.get('task', '?')} · seed {doc.get('seed', '?')} · {((doc.get('policy') or {}).get('name') or '?')}"
    )
    page = _template("template.html")
    page = page.replace("__TITLE__", html.escape(t))
    page = page.replace("/*__DATA__*/null", _embed_json(doc))
    page = page.replace("/*__ASSETS__*/null", _embed_json(assets))
    base = ""
    if page_dir is not None and Path(page_dir).resolve() != run_dir.resolve():
        base = os.path.relpath(run_dir.resolve(), Path(page_dir).resolve()).replace(os.sep, "/")
        base += "/"
    return page.replace("/*__BASE__*/null", _embed_json(base))


def write_replay(
    run_dir: str | os.PathLike, *, inline: bool = False, out: str | os.PathLike | None = None
) -> Path:
    """Write ``replay.html`` (default ``<run_dir>/replay.html``) and return its path."""
    run_dir = Path(run_dir)
    out_path = Path(out) if out else run_dir / "replay.html"
    page = build_replay_html(run_dir, inline=inline, page_dir=out_path.parent)
    out_path.write_text(page, encoding="utf-8")
    return out_path


def _summary_row(run_dir: Path, index_dir: Path) -> dict[str, Any]:
    doc = load_episode(run_dir)
    s = doc.get("summary") or {}
    diag = doc.get("diagnostics") or {}
    rel = os.path.relpath((run_dir / "replay.html").resolve(), index_dir)
    return {
        "run_id": doc.get("run_id"),
        "href": rel.replace(os.sep, "/"),
        "task": doc.get("task"),
        "seed": doc.get("seed"),
        "policy": (doc.get("policy") or {}).get("name"),
        "terminal_reason": s.get("terminal_reason") or doc.get("terminal_reason"),
        "success": s.get("success"),
        "native_reward": s.get("native_reward"),
        "ever_success": s.get("ever_success"),
        "verdict": s.get("handover_verdict") or diag.get("handover_verdict"),
        "turns": s.get("turns"),
        "physics_steps": s.get("physics_steps"),
        "infra": s.get("infrastructure_failure"),
        "lost": bool(
            s.get("object_lost_at_reset")
            or (doc.get("scene_config") or {}).get("object_lost_at_reset")
        ),
        "created": doc.get("created"),
    }


def write_index(
    run_dirs: Iterable[str | os.PathLike], out: str | os.PathLike, *, inline: bool = False
) -> Path:
    """Write a list and compare page over ``run_dirs``, creating missing replays."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for rd in run_dirs:
        rd = Path(rd)
        if not (rd / "replay.html").exists():
            write_replay(rd, inline=inline)
        rows.append(_summary_row(rd, out.parent.resolve() if out.parent else Path(".")))
    page = _template("index.html").replace("/*__ROWS__*/null", _embed_json(rows))
    out.write_text(page, encoding="utf-8")
    return out
