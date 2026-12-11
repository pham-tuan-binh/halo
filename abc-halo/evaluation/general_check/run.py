#!/usr/bin/env python
"""General-ability check: the fixed items (``items.jsonl.xz``) against an OpenAI-compatible server, scored by code; and a
paired comparison of two runs.

    python3 abc-halo/evaluation/general_check/run.py run --base-url http://127.0.0.1:8000/v1 --model <served id> --out <dir>
    python3 abc-halo/evaluation/general_check/run.py compare <base dir> <tuned dir> [<tuned dir> ...]

``run`` sends each item as one user message (text only, no system prompt), greedy (temperature 0), at most 2,048 new
tokens, with the server's chat template; it writes ``replies.jsonl`` (reply and pass per item) and ``scores.json``
(accuracy per category) and prints one line. ``compare`` prints per-category accuracy with 95 % intervals and the
paired difference to the first run (2,000 item resamples), and the worst drop.
"""

from __future__ import annotations

import argparse
import json
import lzma
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checks import SCORERS  # noqa: E402

ITEMS = Path(__file__).with_name("items.jsonl.xz")
CATEGORIES = ("instruction", "knowledge", "math", "tool")
MAX_TOKENS = 2048
BOOT = 2000


def _ask(base_url: str, model: str, prompt: str) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0,
            "max_tokens": MAX_TOKENS}
    req = urllib.request.Request(f"{base_url}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)["choices"][0]["message"].get("content") or ""
        except OSError:
            if attempt == 2:
                raise
    return ""


def run(a) -> None:
    items = [json.loads(x) for x in lzma.decompress(ITEMS.read_bytes()).decode().splitlines() if x.strip()]
    if a.limit:  # the first N items of each category (a small test)
        items = [it for c in CATEGORIES for it in [i for i in items if i["category"] == c][:a.limit]]
    with ThreadPoolExecutor(a.workers) as pool:
        replies = list(pool.map(lambda it: _ask(a.base_url, a.model, it["prompt"]), items))
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [{"id": it["id"], "category": it["category"], "pass": bool(SCORERS[it["category"]](rep, it["check"])),
             "reply": rep} for it, rep in zip(items, replies)]
    (a.out / "replies.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    scores = {c: sum(r["pass"] for r in rows if r["category"] == c) / max(1, sum(r["category"] == c for r in rows))
              for c in CATEGORIES}
    (a.out / "scores.json").write_text(json.dumps({"model": a.model, **scores}, indent=1) + "\n")
    print("general " + " ".join(f"{c}={v:.3f}" for c, v in scores.items()))


def _load(d: Path) -> dict[str, dict]:
    return {r["id"]: r for r in (json.loads(x) for x in (d / "replies.jsonl").read_text().splitlines() if x.strip())}


def compare(a) -> None:
    runs = [_load(d) for d in a.dirs]
    names = [d.name for d in a.dirs]
    rng = random.Random(0)
    print("| category | items | " + " | ".join(names) + " | " + " | ".join(f"{n} − {names[0]}" for n in names[1:]) + " |")
    print("|---|---|" + "---|" * (2 * len(names) - 1))
    worst = {}
    for c in CATEGORIES:
        ids = sorted(set.intersection(*({i for i, r in run.items() if r["category"] == c} for run in runs)))
        if not ids:
            continue
        vals = [[float(run[i]["pass"]) for i in ids] for run in runs]
        draws = [[] for _ in runs]
        diffs = [[] for _ in runs[1:]]
        for _ in range(BOOT):
            pick = [rng.randrange(len(ids)) for _ in ids]
            m = [sum(v[j] for j in pick) / len(ids) for v in vals]
            for k, x in enumerate(m):
                draws[k].append(x)
            for k in range(1, len(runs)):
                diffs[k - 1].append(m[k] - m[0])
        ci = lambda v: (sorted(v)[int(0.025 * BOOT)], sorted(v)[int(0.975 * BOOT) - 1])  # noqa: E731
        means = [sum(v) / len(ids) for v in vals]
        cells = [f"{m:.2f} [{ci(d)[0]:.2f}, {ci(d)[1]:.2f}]" for m, d in zip(means, draws)]
        dcells = []
        for k in range(1, len(runs)):
            lo, hi = ci(diffs[k - 1])
            delta = means[k] - means[0]
            dcells.append(f"{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            worst.setdefault(names[k], []).append((delta, c, lo, hi))
        print(f"| {c} | {len(ids)} | " + " | ".join(cells) + " | " + " | ".join(dcells) + " |")
    for n, w in worst.items():
        d, c, lo, hi = min(w)
        print(f"\nworst drop, {n} − {names[0]}: {c} {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=32)
    r.add_argument("--limit", type=int, default=0, help="Only the first N items per category (a small test).")
    c = sub.add_parser("compare")
    c.add_argument("dirs", type=Path, nargs="+")
    a = p.parse_args()
    run(a) if a.cmd == "run" else compare(a)


if __name__ == "__main__":
    main()
