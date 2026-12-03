#!/usr/bin/env python
"""Trim a run's trajectories.jsonl for the repository: a few per task, every rewarded one, short messages.

    python baseline-sample/rollouts/trim.py rollouts/results/<run> --per-task 2 --chars 3000

Keeps the first ``--per-task`` trajectories of each task plus every trajectory with a
non-zero objective, and cuts each message to ``--chars`` characters (head and tail).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _cut(text: str, chars: int) -> str:
    if len(text) <= chars:
        return text
    half = chars // 2
    return text[:half] + f"\n[... {len(text) - chars} chars trimmed ...]\n" + text[-half:]


def _cut_content(content, chars: int):
    if isinstance(content, str):
        return _cut(content, chars)
    if isinstance(content, list):
        return [{**p, "text": _cut(p.get("text", ""), chars)} if isinstance(p, dict) else p for p in content]
    return content


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--per-task", type=int, default=2)
    p.add_argument("--chars", type=int, default=3000)
    args = p.parse_args()
    path = args.run / "trajectories.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen: dict[str, int] = defaultdict(int)
    kept = []
    for r in rows:
        rewarded = (r.get("objective") or 0.0) > 0
        if seen[r["task"]] < args.per_task or rewarded:
            if not rewarded:
                seen[r["task"]] += 1
            r["messages"] = [{**m, "content": _cut_content(m.get("content"), args.chars)} for m in r["messages"]]
            kept.append(r)
    path.write_text("".join(json.dumps(r) + "\n" for r in kept))
    print(f"trimmed run={args.run} kept={len(kept)} of={len(rows)} bytes={path.stat().st_size}")


if __name__ == "__main__":
    main()
