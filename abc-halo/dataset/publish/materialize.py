#!/usr/bin/env python
"""The published `sft` config written back into the files the trainer reads (the inverse of ``publish.py convert``).

    python -m dataset.publish.materialize hf://datasets/OWNER/NAME@REVISION OUT [--workers W]

Writes ``OUT/data/train.jsonl`` and ``OUT/data/validation.jsonl`` (rows in the published order, every image part an
absolute path under OUT) and the PNGs under ``OUT/<their path in the generator's output>``, e.g.
``OUT/rows/images/<episode>/images/t01_001_top.png``. One Parquet file is downloaded at a time per worker and deleted
once its rows are written, so the disk holds the PNGs plus a few shards. A private repo needs ``HF_TOKEN`` or
``hf auth login``; a public one needs nothing.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from .publish import from_hub_row

SPLITS = ("train", "validation")


def _parse(src: str) -> tuple[str, str]:
    """``hf://datasets/OWNER/NAME@REVISION`` -> (repo, revision)."""
    if not src.startswith("hf://datasets/") or "@" not in src:
        raise SystemExit(f"{src}: expected hf://datasets/OWNER/NAME@REVISION (pin the revision)")
    repo, revision = src.removeprefix("hf://datasets/").split("@", 1)
    return repo, revision


def _one_shard(job: tuple[str, str, str, str]) -> tuple[str, int, int]:
    """Download one Parquet file, write its PNGs and its rows (``OUT/.parts/<file>.jsonl``), delete the file."""
    repo, revision, name, out = job
    root = Path(out)
    local = hf_hub_download(
        repo, name, repo_type="dataset", revision=revision, local_dir=root / ".hub"
    )
    rows = images = 0
    with (root / ".parts" / f"{Path(name).stem}.jsonl").open("w") as f:
        for batch in pq.ParquetFile(local).iter_batches(batch_size=16):
            for hub in batch.to_pylist():
                for im in hub["images"]:
                    dst = root / im["path"]
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(im["bytes"])
                    images += 1
                messages = from_hub_row(hub)
                for m in messages:
                    if m["role"] == "user":
                        for p in m["content"]:
                            if p["type"] == "image":
                                p["image"] = str(root / p["image"])
                meta = {
                    k: v
                    for k, v in hub.items()
                    if k not in ("messages", "images") and v is not None
                }
                f.write(json.dumps({"messages": json.dumps(messages), **meta}) + "\n")
                rows += 1
    os.remove(local)
    return name, rows, images


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src", help="hf://datasets/OWNER/NAME@REVISION")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    a = p.parse_args()
    repo, revision = _parse(a.src)
    out = a.out.resolve()
    files = sorted(
        f
        for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
        if f.startswith("sft/") and f.endswith(".parquet")
    )
    (out / ".parts").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        done = pool.map(_one_shard, [(repo, revision, f, str(out)) for f in files], chunksize=1)
    counts = {}
    for split in SPLITS:
        parts = [f for f in files if Path(f).name.startswith(f"{split}-")]
        with (out / "data" / f"{split}.jsonl").open("wb") as dst:
            for f in parts:  # in file order: the published row order
                with (out / ".parts" / f"{Path(f).stem}.jsonl").open("rb") as src:
                    shutil.copyfileobj(src, dst)
        counts[split] = sum(n for name, n, _ in done if name in parts)
    shutil.rmtree(out / ".parts")
    shutil.rmtree(out / ".hub", ignore_errors=True)
    print(
        json.dumps(
            {
                "repo": repo,
                "revision": revision,
                "files": len(files),
                "rows": counts,
                "images": sum(i for _, _, i in done),
                "seconds": round(time.time() - t0),
            }
        )
    )


if __name__ == "__main__":
    main()
