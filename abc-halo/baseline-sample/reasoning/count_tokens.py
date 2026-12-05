#!/usr/bin/env python
"""Reasoning length in the model's own tokens, for rollout episodes (episodes.jsonl, rollouts.py's ``reasoning``
field: each assistant turn's full reasoning text) and probe replies (probe_ask.py's ``reasoning``). Writes one JSON.

    python abc-halo/baseline-sample/reasoning/count_tokens.py --tokenizer google/gemma-4-26B-A4B-it --revision <sha> \
        --episodes <out>/eval/gemma4-26b-on/main/episodes.jsonl --replies <out>/probe/replies-gemma4-26b-on.jsonl \
        --out <out>/tokens-gemma4-26b-on.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def _stats(counts: list[int]) -> dict[str, float | int]:
    if not counts:
        return {"n": 0}
    a = np.array(counts)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
            "max": int(a.max()), "share_nonzero": float((a > 0).mean())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--episodes", type=Path, nargs="*", default=[])
    p.add_argument("--replies", type=Path, nargs="*", default=[])
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)

    def n(text: str | None) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"]) if text else 0

    out: dict = {"tokenizer": args.tokenizer, "revision": args.revision, "episodes": {}, "replies": {}}
    for path in args.episodes:
        turns, per_episode = [], []
        for line in path.read_text().splitlines():
            e = json.loads(line)
            if e.get("invalid"):
                continue
            counts = [n(t) for t in (e.get("reasoning") or [])]
            turns += counts if counts else [0] * int(e.get("turns") or 0)
            per_episode.append(sum(counts))
        out["episodes"][str(path)] = {"per_turn": _stats(turns), "per_episode": _stats(per_episode)}
    for path in args.replies:
        by_variant: dict[str, list[int]] = {}
        for line in path.read_text().splitlines():
            r = json.loads(line)
            by_variant.setdefault(r["variant"], []).append(n(r.get("reasoning")))
        out["replies"][str(path)] = {v: _stats(c) for v, c in sorted(by_variant.items())}
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out)[:2000])


if __name__ == "__main__":
    main()
