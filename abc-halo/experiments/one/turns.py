#!/usr/bin/env python
"""Turn and token budget of an eval run, per rung and per task family: what an RL run needs to choose its turn cap.

    python3 abc-halo/experiments/one/turns.py <eval dir>/<suite> [<eval dir>/<suite> ...] > out.md

Per group: episodes, pass rate, mean turns, turns of the passing episodes (median, 90th percentile, max), share of
episodes over 7 / 10 / 12 / 15 turns, share ended by the turn cap, and the last prompt's tokens per episode (median,
90th percentile, max).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _q(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def main() -> None:
    eps = []
    for d in sys.argv[1:]:
        eps += [json.loads(x) for x in (Path(d) / "episodes.jsonl").read_text().splitlines() if x.strip()]
    eps = [e for e in eps if not e.get("invalid")]
    groups: dict[str, list[dict]] = {}
    for e in eps:
        task = e["task"]
        rung = task.split(".", 1)[1] if "." in task else "full"
        groups.setdefault(f"rung {rung}", []).append(e)
        groups.setdefault(f"{rung} / {task.split('.')[0]}", []).append(e)
    print("| group | episodes | pass | mean turns | passing turns median / p90 / max | > 7 | > 10 | > 12 | > 15 | "
          "ended at the cap | last prompt tokens median / p90 / max |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for g in sorted(groups, key=lambda k: (not k.startswith("rung"), k)):
        es = groups[g]
        n = len(es)
        turns = [e["turns"] for e in es]
        passing = [e["turns"] for e in es if e["success"]]
        toks = [max((u.get("prompt_tokens") or 0) for u in (e.get("usage") or [{}])) for e in es]
        share = lambda k: sum(t > k for t in turns) / n  # noqa: E731
        capped = sum(e.get("terminal_reason") == "turn_budget" for e in es) / n
        pt = f"{_q(passing, .5):.0f} / {_q(passing, .9):.0f} / {max(passing)}" if passing else "-"
        print(f"| {g} | {n} | {len(passing) / n:.3f} | {sum(turns) / n:.1f} | {pt} | {share(7):.2f} | {share(10):.2f} | "
              f"{share(12):.2f} | {share(15):.2f} | {capped:.2f} | {_q(toks, .5):.0f} / {_q(toks, .9):.0f} / {max(toks)} |")


if __name__ == "__main__":
    main()
