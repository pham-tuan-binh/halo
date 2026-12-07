"""Step 8, the token budget: when the selected rows exceed ``budget_tokens``, keep them in priority order.

Tiers, in order: recovery rows (an action row with a negative wrist call, and prefix rows); full-task rows;
grasp_lift / carry_to; touch; reach / reach_above with the top-view questions. Wrist questions are sized to stay
``wrist_share`` of the final rows, half of them negative. The earliest tiers are kept whole; the first tier that
does not fit is subsampled (seeded) to fill the budget, and the later ones are dropped.
"""

from __future__ import annotations

import random
from typing import Any

from .report import wrist_counts


def tier_of(row: dict[str, Any]) -> int:
    """0 recovery / prefix, 1 full task, 2 grasp_lift / carry_to, 3 touch, 4 reach rungs and top-view questions."""
    kind = row.get("row_kind")
    if kind in ("negative_prefix", "empty_close_prefix"):
        return 0
    if kind == "perception":
        return 4
    if wrist_counts(row)[1]:
        return 0
    return {"full": 1, "grasp_lift": 2, "carry_to": 2, "touch": 3}.get(row.get("rung"), 4)


def _wrist_pick(questions: list[dict], n: int, negative_share: float) -> list[dict]:
    neg = [q for q in questions if q["negative"]]
    pos = [q for q in questions if not q["negative"]]
    k = min(len(neg), round(n * negative_share))
    return neg[:k] + pos[: min(len(pos), n - k)]


def apply_budget(
    rows: list[dict],
    wrist: list[dict],
    budget: int,
    wrist_share: float,
    negative_share: float,
    seed: int,
) -> tuple[list[dict], list[dict], dict[str, Any]]:
    """(rows kept, wrist questions kept, what was cut)."""
    rng = random.Random(seed)
    tiers: list[list[dict]] = [[] for _ in range(5)]
    for r in rows:
        tiers[tier_of(r)].append(r)
    for t in tiers:
        rng.shuffle(t)
    wq = list(wrist)
    rng.shuffle(wq)
    wq_tok = sum(q["tokens_exact"] for q in wq) / max(1, len(wq))

    def total(kept: list[dict]) -> float:
        n_wq = wrist_share / (1 - wrist_share) * len(kept)
        return sum(r["tokens_exact"] for r in kept) + n_wq * wq_tok

    kept: list[dict] = []
    cut = {
        "budget_tokens": budget,
        "tiers_whole": 0,
        "subsampled_tier": None,
        "rows_cut_by_tier": {},
    }
    for i, tier in enumerate(tiers):
        if total(kept + tier) <= budget:
            kept += tier
            cut["tiers_whole"] = i + 1
            continue
        lo, hi = 0, len(tier)  # the largest head of the shuffled tier that fits
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if total(kept + tier[:mid]) <= budget else (lo, mid - 1)
        kept += tier[:lo]
        cut["subsampled_tier"] = i
        cut["rows_cut_by_tier"] = {
            i: len(tier) - lo,
            **{j: len(tiers[j]) for j in range(i + 1, len(tiers))},
        }
        break
    n_wq = round(wrist_share / (1 - wrist_share) * len(kept))
    return kept, _wrist_pick(wq, n_wq, negative_share), cut
