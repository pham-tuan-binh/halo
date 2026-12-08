#!/usr/bin/env python
"""Check an uploaded dataset repo from outside: it is private, `sft` streams with images, and one episode loads
through ``viewer/index.json`` by HTTP range reads (what the Space does), timed.

    python -m dataset.publish.verify OWNER/NAME
"""

from __future__ import annotations

import argparse
import gzip
import json
import time

import datasets
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfFileSystem, hf_hub_download


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("repo")
    a = p.parse_args()
    out: dict = {"repo": a.repo}

    anon = {
        "api": requests.get(
            f"https://huggingface.co/api/datasets/{a.repo}", timeout=30
        ).status_code,
        "card": requests.get(
            f"https://huggingface.co/datasets/{a.repo}/resolve/main/README.md", timeout=30
        ).status_code,
    }
    out["anonymous_status"] = anon
    if any(s not in (401, 403, 404) for s in anon.values()):
        raise SystemExit(f"an anonymous request was answered {anon}: the repo is not private")

    out["eval_items_fixed_eval_rows"] = sum(
        1 for _ in datasets.load_dataset(a.repo, "eval_items", split="fixed_eval", streaming=True)
    )
    rows = datasets.load_dataset(a.repo, "sft", split="validation", streaming=True)
    first = [r for _, r in zip(range(3), rows, strict=False)]
    out["sft_validation_first_rows"] = [
        {
            "id": r["id"],
            "messages": len(r["messages"]),
            "images": [im.size for im in r["images"]][:2],
        }
        for r in first
    ]

    t0 = time.perf_counter()
    index = json.loads(
        open(hf_hub_download(a.repo, "viewer/index.json", repo_type="dataset")).read()
    )
    t_index = time.perf_counter() - t0
    episode, (ep_file, ep_rg, ep_i, sft_file, sft_rg, sft_i) = next(iter(index["episodes"].items()))
    fs = HfFileSystem()
    base = f"datasets/{a.repo}"
    t1 = time.perf_counter()
    with fs.open(
        f"{base}/episodes/{ep_file}"
    ) as f:  # seekable: footer and row group by HTTP range reads
        rec = pq.ParquetFile(f).read_row_group(ep_rg).to_pylist()[ep_i]
    t2 = time.perf_counter()
    with fs.open(
        f"{base}/sft/{sft_file}"
    ) as f:  # seekable: footer and row group by HTTP range reads
        imgs = pq.ParquetFile(f).read_row_group(sft_rg, columns=["id", "images"]).to_pylist()[sft_i]
    t3 = time.perf_counter()
    qpos = gzip.decompress(rec["state_timeline"])
    out["episode_by_index"] = {
        "episode": episode,
        "record_matches_index": rec["episode"] == episode and imgs["id"] == rec["sft_id"],
        "turns": rec["turns"],
        "timeline_bytes_gz": len(rec["state_timeline"]),
        "timeline_bytes": len(qpos),
        "frames": len(imgs["images"]),
        "frame_bytes": sum(len(im["bytes"]) for im in imgs["images"]),
        "seconds": {
            "index": round(t_index, 2),
            "episode_row_group": round(t2 - t1, 2),
            "sft_images_row_group": round(t3 - t2, 2),
            "total": round(t3 - t0, 2),
        },
    }
    print(json.dumps(out, indent=1))
    if not out["episode_by_index"]["record_matches_index"]:
        raise SystemExit("the index points at the wrong rows")


if __name__ == "__main__":
    main()
