#!/usr/bin/env python
"""Upload a staged dataset folder (``publish.py``'s ``STAGE/hub``) to a Hugging Face dataset repo.

    python -m dataset.publish.upload HUB_DIR --repo OWNER/NAME (--private | --public) --i-confirm-upload

Run only on the participant's word. It refuses without ``--i-confirm-upload``, without an explicit visibility, when
the folder's validation did not pass, and when ``--repo`` is not the repo the card was written for. The token comes
from ``HF_TOKEN`` or ``hf auth login``. ``upload_large_folder`` resumes an interrupted upload when run again.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from huggingface_hub import HfApi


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
    print(f"uploading {a.hub} to {url} ({'private' if a.private else 'public'})", flush=True)
    api.upload_large_folder(
        repo_id=a.repo, folder_path=a.hub, repo_type="dataset", private=a.private
    )
    print(f"done: {url}")


if __name__ == "__main__":
    main()
