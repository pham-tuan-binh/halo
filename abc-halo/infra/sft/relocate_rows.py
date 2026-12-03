#!/usr/bin/env python
"""Rewrite the image root of teacher SFT rows (the dataset moved to another machine or volume).

    python abc-halo/infra/sft/relocate_rows.py data/teacher-v1/sft/train.jsonl /mnt/halo/teacher-v1/sft

Every image part ``{"type": "image", "image": "<old root>/images/..."}`` becomes
``<new root>/images/...``; the file is rewritten in place and the new root is checked to hold
every image. Standard library only.
"""

import json
import sys
from pathlib import Path


def main() -> None:
    rows_path, new_root = Path(sys.argv[1]), sys.argv[2].rstrip("/")
    check = len(sys.argv) < 4 or sys.argv[3] != "--no-check"
    out, missing = [], 0
    for line in rows_path.read_text().splitlines():
        row = json.loads(line)
        messages = json.loads(row["messages"])
        for m in messages:
            if isinstance(m["content"], list):
                for part in m["content"]:
                    if part.get("type") == "image":
                        rel = part["image"][part["image"].index("/images/") + 1 :]
                        part["image"] = f"{new_root}/{rel}"
                        missing += check and not Path(part["image"]).exists()
        row["messages"] = json.dumps(messages)
        out.append(json.dumps(row))
    if missing:
        raise SystemExit(f"{missing} image references do not exist under {new_root}")
    rows_path.write_text("\n".join(out) + "\n")
    print(f"relocated rows={len(out)} root={new_root}")


if __name__ == "__main__":
    main()
