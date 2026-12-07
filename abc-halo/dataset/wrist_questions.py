"""Step 8, wrist questions: single wrist-frame rows, "is <object> centred between the open fingertips?".

Every pre-close wrist frame of every played episode (successful or not) is a candidate. The answer is the
segmentation truth the teacher recorded for that very frame: yes, or no with the way the object is off in the
image (left / right / above / below the point midway between the fingertips), or no, it is not in view. Positives
are subsampled so that about ``negative_share`` of the questions answer no.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

QUESTION = (
    "Look at this {arm} wrist image, taken with the fingers open just before closing. Is {obj} centred "
    "between the open fingertips? Answer yes, or no and where it is."
)


def _answer(truth: dict[str, Any], obj: str) -> tuple[str, bool]:
    """(answer text, negative?) from the frame's segmentation truth."""
    if truth["state"] == "between":
        return f"Yes: {obj} is centred between the open fingertips.", False
    if truth["state"] == "absent" or not truth.get("target_px") or not truth.get("mid_px"):
        return f"No: {obj} is not in this view.", True
    du = truth["target_px"][0] - truth["mid_px"][0]
    dv = truth["target_px"][1] - truth["mid_px"][1]
    if abs(du) >= abs(dv):
        where = "left of" if du < 0 else "right of"
    else:
        where = "above" if dv < 0 else "below"
    return f"No: {obj} is {where} the point between the fingertips in this image.", True


def candidates(out: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every pre-close wrist frame of the played episodes, with its truth."""
    found = []
    for r in records:
        path = out / "episodes" / r["id"] / "episode.json"
        if not path.exists():
            continue
        doc = json.loads(path.read_text())
        prev = 0
        for t in doc.get("turns") or []:
            teacher = (t.get("policy_output") or {}).get("teacher") or {}
            wrist = teacher.get("wrist") or []
            new, prev = wrist[prev:], len(wrist)
            pre = [w for w in new if w["moment"] == "pre_close"]
            frames = [
                im
                for im in (t.get("seen") or {}).get("images") or []
                if im["camera"].endswith("_wrist")
            ]
            if not pre or not frames:
                continue
            found.append(
                {
                    "episode": r["id"],
                    "turn": t["turn"],
                    "truth": pre[-1],
                    "image": frames[-1],
                    "record": r,
                }
            )
    return found


def make_wrist_questions(
    records: list[dict[str, Any]],
    n_rows: int,
    negative_share: float,
    system: str,
    seed: int,
    out: Path,
) -> list[dict[str, Any]]:
    """``n_rows`` wrist questions, about ``negative_share`` of them answered no."""
    rng = random.Random(seed)
    designators = {}
    for r in records:  # the target's words, from the episode's first turn
        p = out / "episodes" / r["id"] / "episode.json"
        if p.exists():
            turns = json.loads(p.read_text()).get("turns") or []
            ep = (
                ((turns[0].get("policy_output") or {}).get("teacher") or {}).get("episode")
                if turns
                else None
            )
            designators[r["id"]] = ((ep or {}).get("target") or {}).get("designator")
    pool = candidates(out, records)
    neg = [c for c in pool if c["truth"]["state"] != "between"]
    pos = [c for c in pool if c["truth"]["state"] == "between"]
    rng.shuffle(neg)
    rng.shuffle(pos)
    n_neg = min(len(neg), round(n_rows * negative_share))
    n_pos = min(len(pos), n_rows - n_neg)
    rows = []
    images = out / "wrist_questions" / "images"
    for c in neg[:n_neg] + pos[:n_pos]:
        obj = designators.get(c["episode"]) or "the object"
        r = c["record"]
        arm = c["image"]["camera"].removesuffix("_wrist")
        src = out / "episodes" / c["episode"] / c["image"]["path"]
        dst = images / c["episode"] / Path(c["image"]["path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        answer, negative = _answer(c["truth"], obj)
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"[image: camera {c['image']['camera']}, wrist]"},
                    {"type": "image", "image": str(dst.resolve())},
                    {"type": "text", "text": QUESTION.format(arm=arm, obj=obj)},
                ],
            },
            {"role": "assistant", "content": answer},
        ]
        rows.append(
            {
                "id": f"{c['episode']}-t{c['turn']:02d}-wrist",
                "episode": c["episode"],
                "task": r["task"],
                "seed": r["seed"],
                "turn": c["turn"],
                "row_kind": "perception",
                "question": "wrist_between",
                "negative": negative,
                "family": r["family"],
                "rung": r["rung"],
                "perturbation": r["perturbation"],
                "label": c["truth"]["state"],
                "messages": json.dumps(messages),
            }
        )
    rng.shuffle(rows)
    return rows
