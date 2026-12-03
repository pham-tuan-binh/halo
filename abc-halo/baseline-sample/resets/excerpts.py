#!/usr/bin/env python
"""Print the code of every assistant turn of a few trajectories per reset bin (for reading).

python baseline-sample/resets/excerpts.py runs/resets-study/<run>/trajectories.jsonl --bin near_object:1-5cm -n 5
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _text(message: dict) -> str:
    c = message["content"]
    return (
        c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trajectories", type=Path)
    p.add_argument("--bin", required=True)
    p.add_argument("-n", type=int, default=5)
    p.add_argument("--chars", type=int, default=400)
    p.add_argument("--success", choices=["any", "yes", "no"], default="any")
    args = p.parse_args()
    shown = 0
    for line in args.trajectories.read_text().splitlines():
        t = json.loads(line)
        if t.get("reset_bin") != args.bin or shown >= args.n:
            continue
        if args.success != "any" and bool(t["success"]) != (args.success == "yes"):
            continue
        shown += 1
        print(
            f"===== {t['group']} sample {t['sample']} objective {t['objective']} success {t['success']}"
        )
        for m in t["messages"]:
            if m["role"] == "assistant":
                text = _text(m)
                code = re.findall(r"```python\n(.*?)```", text, re.S)
                plan = text.split("```")[0].strip().replace("\n", " ")[: args.chars // 2]
                print("PLAN:", plan)
                print("CODE:", (code[0] if code else "<none>")[: args.chars].replace("\n", " | "))
            elif "status:" in _text(m):
                fb = _text(m)
                status = re.search(r"Cell \d+ status: \w+", fb)
                print(
                    "  ->",
                    status.group(0) if status else "",
                    "|",
                    " ".join(re.findall(r"WARNING: [^.]*\.", fb))[:200],
                )


if __name__ == "__main__":
    main()
