#!/usr/bin/env python
"""v6e (stage 2b) against w1 (step 2678), v6c and v6d, paired on the fixed eval rows, plus wrist-camera use.

    python3 abc-halo/experiments/gemma-v6e/analyze.py --v6e-step <N> [--json out.json] > results/analysis.md

The pass / claim / per-task / AssertionError tables are ``../gemma-v6d/analyze.py``'s, with v6e added (pairs v6e − w1,
v6e − v6c, v6e − v6d). Wrist use, per adapter, deployment cap 20, on full tasks and on grasp_lift, from the trajectory
files (the episodes the runner kept turn by turn):
- a *closing turn* is an assistant turn after which an arm's gripper opening, read from the observations' robot-state
  block, dropped from fully open (> 0.9) by more than 0.1; "after a wrist look" = the observation the model saw before writing
  that turn held that arm's wrist-camera image;
- a *pre-close wrist decision* is an assistant turn written after a wrist image of an arm whose gripper was fully open, before the first close that holds something; its
  first 400 characters of prose are read as negative (the object not between / not lined up / outside / beside the
  fingers), positive (between / centred / lined up), or neither;
- after a negative decision, what that turn does: closes anyway (that arm's gripper closes in this turn), rises and re-reads
  the target (prose says back up / rise / hover / re-read / fresh look / look again), retries at the stored position
  (keeps the earlier reading) or something else;
- episodes that ran out all 20 turns and false success claims, as in the v6d tables.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

_spec = importlib.util.spec_from_file_location("v6d", Path(__file__).resolve().parents[1] / "gemma-v6d" / "analyze.py")
v6d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v6d)
cmp, R, SUITES = v6d.cmp, v6d.R, v6d.SUITES
NAMES = ("w1", "v6c", "v6d", "v6e")
PAIRS = (("v6e", "w1"), ("v6e", "v6c"), ("v6e", "v6d"))

_WRIST_IMAGE = re.compile(r"\[image: camera (left|right)_wrist")
_OPENING = re.compile(r"- (left|right) arm: [^\n]*?gripper opening ([0-9.]+)[^\n]*?fingertip width ([0-9.]+) mm")
_NEG = re.compile(r"not (?:lined up|between|centred|centered)|outside the (?:space|gap)|beside (?:a|the|one) finger|"
                  r"misses|no object between", re.I)
_POS = re.compile(r"(?:sits|is|lies)? ?(?:centred |centered )?between the (?:two )?(?:open )?(?:fingers|fingertips)|"
                  r"lined up", re.I)
_RISE = re.compile(r"back up|\brise\b|hover|re-?read|fresh look|look again|go back up", re.I)
_KEEP = re.compile(r"keep (?:the|my) (?:earlier|reading)|earlier reading|as before|stands\b", re.I)


def _text(content) -> str:
    return v6d._text(content)


def _prose(text: str) -> str:
    return text.split("```")[0]


def _openings(obs: str) -> dict[str, tuple[float, float]]:
    """Each arm's (gripper opening 0 closed .. 1 open, fingertip width mm) in an observation's robot-state block."""
    return {arm: (float(o), float(w)) for arm, o, w in _OPENING.findall(obs)}


_FRESH = re.compile(r"fresh (?:look|reading)|re-?read(?:s|ing)? the target|new reading|reads? (?:it|the \w+) again", re.I)


def _after_empty(nxt: list[str]) -> str:
    """What follows an empty close, from the next two assistant turns (the reopen turn, then the re-approach)."""
    if not nxt:
        return "episode ended"
    if re.search(r"\bdone\(", nxt[0].split("```", 1)[-1]):
        return "calls done()"
    prose = " ".join(_prose(x) for x in nxt)
    if _KEEP.search(prose):
        return "retries at the stored target reading"
    if _FRESH.search(prose):
        return "re-reads the target"
    return "other"


def wrist_use(trs: list[dict]) -> dict:
    closes = looked = decisions = neg = pos = pos_closes = pos_empty = 0
    after_neg, after_empty = Counter(), Counter()
    for t in trs:
        msgs = t["messages"]
        for i, m in enumerate(msgs):
            if m["role"] != "assistant" or i == 0 or i + 1 >= len(msgs) or msgs[i + 1]["role"] != "user":
                continue
            seen, result = _text(msgs[i - 1]["content"]), _text(msgs[i + 1]["content"])
            before, after = _openings(seen), _openings(result)
            # Fully open is ~0.99; a large held object keeps the opening well above 0.5, so a close is a drop from open.
            closed = {arm for arm, (o, _) in before.items() if o > 0.9 and after.get(arm, (o, 0.0))[0] < o - 0.1}
            wrists = set(_WRIST_IMAGE.findall(seen))
            open_wrists = {arm for arm in wrists if before.get(arm, (0.0, 0.0))[0] > 0.9}
            empty = bool(closed) and all(after.get(arm, (0.0, 0.0))[1] <= 5.0 for arm in closed)
            if closed:
                closes += 1
                looked += bool(closed & wrists)
                if closed & wrists and _POS.search(_prose(_text(m["content"]))[:400]):
                    pos_closes += 1
                    pos_empty += empty
                if empty:
                    nxt = [_text(x["content"]) for x in msgs[i + 2:] if x["role"] == "assistant"][:2]
                    after_empty[_after_empty(nxt)] += 1
            # Only grasp decisions: from the first close that holds something (fingers stopped > 5 mm apart) on, an open
            # gripper with a wrist view is a release check, not a grasp decision.
            held = any(after[arm][1] > 5.0 for arm in closed if arm in after)
            if open_wrists:
                decisions += 1
                prose = _prose(_text(m["content"]))[:400]
                if _NEG.search(prose):
                    neg += 1
                    if closed & open_wrists:
                        after_neg["closes anyway"] += 1
                    elif _RISE.search(prose):
                        after_neg["rises and re-reads"] += 1
                    elif _KEEP.search(prose):
                        after_neg["retries at the stored position"] += 1
                    else:
                        after_neg["other"] += 1
                elif _POS.search(prose):
                    pos += 1
            if held:
                break
    return {"trajectories": len(trs), "closing_turns": closes, "closing_turns_after_wrist_look": looked,
            "pre_close_wrist_decisions": decisions, "negative": neg, "positive": pos, "after_negative": dict(after_neg),
            "closes_after_positive_call": pos_closes, "empty_after_positive_call": pos_empty,
            "after_empty_close": dict(after_empty)}


def wrist_table(rr: dict, names) -> dict:
    """Print the wrist-use table (deploy cap 20, full tasks and grasp_lift) for adapters ``names``; return it."""
    out = {}
    print("\n| wrist use, deploy cap 20 | adapter | trajectories | closing turns | of them after a wrist look | "
          "pre-close wrist decisions | called negative | called positive | after a negative call | "
          "closes after a positive call: came back empty | after an empty close |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    groups = (("full tasks", lambda task: "." not in task), ("grasp_lift", lambda task: task.endswith("grasp_lift")))
    share = lambda x, y: f"{x} ({x / y:.2f})" if y else f"{x}"  # noqa: E731
    counts = lambda d: ", ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda x: -x[1])) or "-"  # noqa: E731
    for group, keep in groups:
        for n in names:
            trs = [t for s_ in SUITES for t in v6d.trajectories(rr[n]["dep20"][s_]) if keep(t["task"])]
            if not trs:
                continue
            w = wrist_use(trs)
            out[f"wrist/{group}/{n}"] = w
            print(f"| {group} | {n} | {w['trajectories']} | {w['closing_turns']} | "
                  f"{share(w['closing_turns_after_wrist_look'], w['closing_turns'])} | {w['pre_close_wrist_decisions']} | "
                  f"{share(w['negative'], w['pre_close_wrist_decisions'])} | {w['positive']} | "
                  f"{counts(w['after_negative'])} | "
                  f"{share(w['empty_after_positive_call'], w['closes_after_positive_call'])} of "
                  f"{w['closes_after_positive_call']} | {counts(w['after_empty_close'])} |")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--v6e-step", type=int, required=True)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    rr = v6d.runs(2673, 2675)
    e = R / "gemma-v6e/abc-gv6e/eval"
    rr["v6e"] = {"std": {s: e / f"step{a.v6e_step}" / s for s in SUITES},
                 "dep7": {s: e / f"step{a.v6e_step}-deploy7" / s for s in SUITES},
                 "dep20": {s: e / f"step{a.v6e_step}-deploy20" / s for s in SUITES}}
    # Judged eval on the cap-20 default contract; v6c was judged only on the pilot contract.
    judged = {"w1": R / "gemma-v6c/judged-cap20/judged/step2678-merged",
              "v6d": R / "gemma-v6d/abc-gv6d/judged/step2673-merged",
              "v6e": R / f"gemma-v6e/abc-gv6e/judged/step{a.v6e_step}-merged"}
    out = v6d.report(rr, judged, NAMES, PAIRS)
    out.update(wrist_table(rr, NAMES))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
