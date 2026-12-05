#!/usr/bin/env python
"""Rewrite the image root of teacher SFT rows (the dataset moved to another machine or volume).

    python abc-halo/infra/sft/relocate_rows.py data/teacher-v1/sft/train.jsonl /mnt/halo/teacher-v1/sft
    python abc-halo/infra/sft/relocate_rows.py <run>/sft/train.jsonl <run>/sft --link-from <run>/episodes

Every image part ``{"type": "image", "image": "<old root>/images/..."}`` becomes
``<new root>/images/...``; the file is rewritten in place and the new root is checked to hold
every image. ``--link-from <episodes dir>`` hard-links a missing ``images/<episode>/<path>`` from
``<episodes dir>/<episode>/<path>`` (the run's own traces), so the row images need not be
copied between machines. Standard library only.
"""

import json
import os
import sys
from pathlib import Path


def main() -> None:
    rows_path, new_root = Path(sys.argv[1]), sys.argv[2].rstrip("/")
    flags = sys.argv[3:]
    check = "--no-check" not in flags
    link_from = Path(flags[flags.index("--link-from") + 1]) if "--link-from" in flags else None
    out, missing, linked = [], 0, 0
    for line in rows_path.read_text().splitlines():
        row = json.loads(line)
        messages = json.loads(row["messages"])
        for m in messages:
            if isinstance(m["content"], list):
                for part in m["content"]:
                    if part.get("type") == "image":
                        rel = part["image"][part["image"].index("/images/") + 1 :]
                        part["image"] = f"{new_root}/{rel}"
                        target = Path(part["image"])
                        if link_from is not None and not target.exists():
                            episode, path = rel.split("/", 2)[1:]
                            source = link_from / episode / path
                            if source.exists():
                                target.parent.mkdir(parents=True, exist_ok=True)
                                os.link(source, target)
                                linked += 1
                        missing += check and not target.exists()
        row["messages"] = json.dumps(messages)
        out.append(json.dumps(row))
    if missing:
        raise SystemExit(f"{missing} image references do not exist under {new_root}")
    rows_path.write_text("\n".join(out) + "\n")
    print(f"relocated rows={len(out)} root={new_root} linked={linked}")


if __name__ == "__main__":
    main()
