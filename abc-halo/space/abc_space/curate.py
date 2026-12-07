"""Build the curated recordings: fetch each listed episode, re-execute it, write its bundle and ``index.json``.

    python -m abc_space.curate curated.yaml --out <bundle> [--cache <dir>] [--only <id substring>]

A trace source under ``gs://`` is copied once into ``--cache`` with ``gcloud storage`` (a build-time tool; the
Space itself never reads a bucket). An eval source is a local path relative to ``abc-halo/``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from .episodes import read_episode
from .replay import replay_episode

ABC_HALO = Path(__file__).resolve().parents[2]


def _fetch_trace(spec: str, root: str, cache: Path) -> Path:
    uri = spec if spec.startswith(("gs://", "/")) else f"{root.rstrip('/')}/{spec}"
    if not uri.startswith("gs://"):
        return Path(uri)
    local = cache / uri[len("gs://") :]
    if not (local / "episode.json").is_file():
        local.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["gcloud", "storage", "cp", "-r", f"{uri}/*", str(local)],
            check=True,
            capture_output=True,
        )
    return local


def _index_entry(entry: dict[str, Any], record: dict[str, Any], bundle: Path) -> dict[str, Any]:
    from abc_rl.tasks import get_task  # noqa: PLC0415

    spec = get_task(record["task"])
    verdicts = Counter(t["comparison"]["verdict"] for t in record["turns"])
    images = bundle / "episodes" / record["id"] / "images"
    return {
        "id": record["id"],
        "path": f"episodes/{record['id']}",
        "title": entry["title"],
        "story": entry.get("story", ""),
        "origin": record["origin"],
        "label": record["label"],
        "task": record["task"],
        "family": spec.family or spec.name,
        "rung": spec.rung or "full",
        "seed": record["seed"],
        "perturbation": record["perturbation"],
        "tags": list(entry.get("tags") or []),
        "success": record["outcome"]["replayed"]["success"],
        "improvement": record["outcome"]["replayed"]["improvement"],
        "turns": len(record["turns"]),
        "sim_s": None,
        "verdicts": dict(verdicts),
        "bytes": {
            **record["bytes"],
            "images": sum(p.stat().st_size for p in images.iterdir()) if images.is_dir() else 0,
        },
    }


def curate(config: Path, out: Path, cache: Path, only: str | None = None) -> list[dict[str, Any]]:
    spec = yaml.safe_load(config.read_text())
    index_path = out / "index.json"
    index = (
        {e["id"]: e for e in json.loads(index_path.read_text())["episodes"]}
        if index_path.is_file()
        else {}
    )
    order = []
    for entry in spec["episodes"]:
        source = dict(entry["source"])
        if "trace" in source:
            source["trace"] = _fetch_trace(source["trace"], spec.get("teacher_root", ""), cache)
        else:
            key = "eval" if "eval" in source else "rollouts"
            source[key] = ABC_HALO / source[key]
        episode = read_episode(source)
        order.append(episode.id)
        if only and only not in episode.id:
            continue
        record = replay_episode(episode, out)
        index[episode.id] = _index_entry(entry, record, out)
        verdicts = index[episode.id]["verdicts"]
        print(json.dumps({"id": episode.id, "verdicts": verdicts, **record["replay"]}), flush=True)
        _write_index(index_path, index, order)
    return _write_index(index_path, index, order)


def _write_index(path: Path, index: dict[str, Any], order: list[str]) -> list[dict[str, Any]]:
    """``index.json`` in the curated order; episodes later in the list keep their earlier entry."""
    listed = [index[i] for i in order if i in index]
    rest = [e for i, e in index.items() if i not in order]
    path.write_text(json.dumps({"format": 1, "episodes": listed + rest}, indent=1))
    return listed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("config", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "abc-space")
    p.add_argument("--only", help="Rebuild only the episodes whose id contains this.")
    args = p.parse_args()
    curate(args.config, args.out, args.cache, args.only)


if __name__ == "__main__":
    main()
