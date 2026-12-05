#!/usr/bin/env python
"""How a model states its gripper in closed-loop episodes (trajectories.jsonl of rollouts.py), text only, no truth:
per assistant turn, whether it states a grasp-point / gripper image reading, whether that reading lies within 15 grid
units of the target reading it states in the same turn ("says aligned"), whether the turn then calls done(), and the
outcome of episodes that stop on a turn that says aligned.

    python abc-halo/baseline-sample/bigbase/readings.py abc-halo/runs/bigbase/eval/gemma4-26b/main/trajectories.jsonl
"""

from __future__ import annotations

import json
import re
import sys

PAIR = r"\(?\s*\$?(\d{1,4}(?:\.\d+)?)\s*,\s*(\d{1,4}(?:\.\d+)?)\s*\$?\)?"
GRIP = re.compile(r"(?:grasp point|gripper|grasp|tool)[^.\n()]{0,60}?(?:at|is|:)\s*(?:approximately|roughly|about|~)?\s*`?" + PAIR, re.I)
TGT = re.compile(r"(?:target|object|bottle|block|juice|mustard|cereal|orange|pin|letter)[^.\n()]{0,60}?(?:at|is|:)\s*(?:approximately|roughly|about|~)?\s*`?" + PAIR, re.I)


def _text(c) -> str:
    return " ".join(p.get("text", "") for p in c) if isinstance(c, list) else (c or "")


def main() -> None:
    turns = grip = aligned = done_aligned = 0
    stop_aligned_obj = []
    for line in open(sys.argv[1]):
        t = json.loads(line)
        said = False
        for m in t["messages"]:
            if m["role"] != "assistant":
                continue
            s = _text(m["content"])
            turns += 1
            g = [tuple(map(float, x)) for x in GRIP.findall(s)]
            tg = [tuple(map(float, x)) for x in TGT.findall(s)]
            if g:
                grip += 1
            said = bool(g and tg and abs(g[-1][0] - tg[-1][0]) <= 15 and abs(g[-1][1] - tg[-1][1]) <= 15)
            aligned += said
            if said and "done(" in s:
                done_aligned += 1
        if said:
            stop_aligned_obj.append(t.get("objective") or 0.0)
    n = len(stop_aligned_obj)
    print(json.dumps({
        "assistant_turns": turns,
        "turns_stating_gripper_reading": grip,
        "turns_saying_aligned_within_15": aligned,
        "of_which_call_done": done_aligned,
        "episodes_whose_last_turn_says_aligned": n,
        "their_pass_share": round(sum(o >= 1.0 for o in stop_aligned_obj) / n, 3) if n else None,
        "their_mean_objective": round(sum(stop_aligned_obj) / n, 3) if n else None,
    }))


if __name__ == "__main__":
    main()
