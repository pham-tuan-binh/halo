#!/usr/bin/env python
"""Upload a staged dataset folder (``publish.py``'s ``STAGE/hub``) to a Hugging Face dataset repo.

    python -m dataset.publish.upload HUB_DIR --repo OWNER/NAME (--private | --public) --i-confirm-upload

Run only on the participant's word. It refuses without ``--i-confirm-upload``, without an explicit visibility, when
the folder's validation did not pass, and when ``--repo`` is not the repo the card was written for. Order: create the
repo and read its visibility back; upload the card and the small configs in one commit and load them back with
``datasets``; upload the rest with the resumable large-folder upload; compare the Hub's file list and sizes with the
folder. The token comes from ``HF_TOKEN`` or ``hf auth login``; run again to resume.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import datasets
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile

#: Uploaded first, in one commit, and loaded back before the large Parquet files go.
SMALL = ["README.md", "eval_items/*", "general_check/*", "viewer/*", "checks/*", "generator/*"]


def _local_files(hub: Path) -> dict[str, int]:
    return {
        str(f.relative_to(hub)): f.stat().st_size
        for f in hub.rglob("*")
        if f.is_file() and ".cache" not in f.relative_to(hub).parts
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "hub", type=Path, help="the staged folder: README.md, checks/validation.json and the data"
    )
    p.add_argument("--repo", required=True, help="OWNER/NAME of the dataset repo")
    vis = p.add_mutually_exclusive_group(required=True)
    vis.add_argument("--private", action="store_true")
    vis.add_argument("--public", action="store_true")
    p.add_argument(
        "--i-confirm-upload", action="store_true", help="the participant approved this upload"
    )
    a = p.parse_args()
    if not a.i_confirm_upload:
        raise SystemExit(
            "refused: pass --i-confirm-upload once the participant has approved this upload"
        )
    checks = json.loads((a.hub / "checks/validation.json").read_text())
    if not checks.get("ok"):
        raise SystemExit(
            "refused: checks/validation.json does not say ok; rerun publish.py --stage validate"
        )
    card = (a.hub / "README.md").read_text()
    named = set(re.findall(r'load_dataset\("([^"]+)"', card))
    if named != {a.repo}:
        raise SystemExit(
            f"refused: the card was written for {sorted(named)}, not {a.repo}; set repo_id and rerun the card stage"
        )

    api = HfApi()
    url = api.create_repo(a.repo, repo_type="dataset", private=a.private, exist_ok=True)
    if api.repo_info(a.repo, repo_type="dataset").private != a.private:
        raise SystemExit(f"{a.repo} exists with the other visibility; nothing uploaded")
    print(f"repo {url} private={a.private}", flush=True)

    t0 = time.time()
    api.upload_folder(
        repo_id=a.repo,
        folder_path=a.hub,
        repo_type="dataset",
        allow_patterns=SMALL,
        commit_message="Card, eval items, general-check pointers, viewer index, checks, generator files",
    )
    for name, split, path in (
        ("eval_items", "fixed_eval", "eval_items/fixed_eval.parquet"),
        ("general_check", "items", "general_check/items.parquet"),
    ):
        # The files themselves: the card's configs cannot load until every config's files are on the Hub.
        remote = f"hf://datasets/{a.repo}/{path}"
        got = sum(
            1
            for _ in datasets.load_dataset(
                "parquet", data_files=remote, split="train", streaming=True
            )
        )
        want = pq.ParquetFile(a.hub / path).metadata.num_rows
        if got != want:
            raise SystemExit(f"{name}/{split} read back {got} rows from the Hub, {want} staged")
        print(f"read back {name}/{split}: {got} rows", flush=True)

    api.upload_large_folder(
        repo_id=a.repo, folder_path=a.hub, repo_type="dataset", private=a.private
    )
    local = _local_files(a.hub)
    remote = {
        f.path: f.size
        for f in api.list_repo_tree(a.repo, repo_type="dataset", recursive=True)
        if isinstance(f, RepoFile) and f.path != ".gitattributes"
    }
    differ = sorted(k for k in local.keys() | remote.keys() if local.get(k) != remote.get(k))
    info = api.repo_info(a.repo, repo_type="dataset")
    print(
        json.dumps(
            {
                "repo": a.repo,
                "private": info.private,
                "sha": info.sha,
                "seconds": round(time.time() - t0),
                "files_local": len(local),
                "files_hub": len(remote),
                "bytes_local": sum(local.values()),
                "bytes_hub": sum(remote.values()),
                "differ": differ[:20],
            }
        ),
        flush=True,
    )
    if differ:
        raise SystemExit(f"{len(differ)} files differ between the folder and the Hub")


if __name__ == "__main__":
    main()
