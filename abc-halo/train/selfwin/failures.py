"""Phase 0 of selfwin: how the failed judged-eval episodes of a model ended.

Usage: python3 failures.py NAME=DIR[,DIR...] ... [--json OUT]
Each DIR is a judged-eval folder (holding results/model/g*/<part>/results.json).
Reads only what the episode records hold; nothing is re-run.
"""

import ast
import collections
import glob
import json
import re
import statistics
import sys
from pathlib import Path

# Grasp-point home positions (x, y, z) in metres; y > 0 is the robot's left.
HOME = {"left": (0.20, 0.31, 0.36), "right": (0.155, -0.29, 0.37)}
CLAIM = re.compile(r"error\s+([0-9.]+)\s*cm")


def _info(sample):
    i = sample["trajectory"]["info"]
    return ast.literal_eval(i) if isinstance(i, str) else i


def _dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def episodes(run_dir):
    for f in sorted(glob.glob(f"{run_dir}/results/model/g*/*/results.json")):
        part = Path(f).parent.name
        for x in json.load(open(f)):
            s = x["samples"][0]
            i = _info(s)
            o = i["abc_outcome"]
            rm = o.get("rung_metrics") or {}
            dist = (rm.get("tool_distance_m") or {}).get("any")
            claim = CLAIM.search(o.get("done_message") or "")
            box = (rm.get("target_box_m") or {}).get("any")
            ty = None if not box else (box[0][1] + box[1][1]) / 2
            moved = [t for arm, t in (rm.get("tools_m") or {}).items() if _dist(t, HOME[arm]) > 0.05]
            yield {
                "part": part,
                "item": (part if part == "eval" else f"{part}:{Path(f).parent.parent.name}", i["abc"]["seed"], i["abc"]["task"]),
                "rung": i["slices"]["rung"],
                "family": i["slices"]["family"],
                "success": bool(s["success"]),
                "end": o["terminal_reason"],
                "ever_success": bool(o.get("ever_success")),
                "invalid": o.get("invalid_reason"),
                "bad_cells": sum(v for k, v in o["cells"].items() if k != "ok"),
                "no_code_turns": o.get("no_code_turns") or 0,
                "turns": s["stats"]["generations"],
                "dist_cm": None if dist is None else 100 * dist,
                "start_cm": None if dist is None else 100 * (rm.get("reset_tool_distance_m") or {}).get("any", 0),
                "moved_cm": 100 * rm.get("max_displacement_m", 0.0),
                "claim_cm": float(claim.group(1)) if claim else None,
                # The target sits clearly to one side and every arm that moved ended on the other side.
                "other_side": bool(moved) and ty is not None and abs(ty) > 0.05 and all(t[1] * ty < 0 for t in moved),
            }


def ending(e):
    if e["invalid"]:
        return "invalid"
    if e["end"] == "turn_budget":
        return "turn cap (20)"
    if e["end"] == "physics_budget":
        return "physics budget"
    if e["end"] == "success":
        return "reached, lost on settle"
    if e["end"] == "agent_done":
        return "done() while not there"
    return f"other:{e['end']}"


def dist_bin(d):
    if d is None:
        return "n/a"
    for hi, name in ((3, "<3 cm"), (5, "3-5 cm"), (10, "5-10 cm"), (20, "10-20 cm")):
        if d < hi:
            return name
    return ">=20 cm"


def report(name, eps):
    fails = [e for e in eps if not e["success"]]
    n, nf = len(eps), len(fails)
    out = {"name": name, "episodes": n, "failures": nf}
    print(f"\n## {name}: {nf} failures of {n} episodes ({nf / n:.3f})\n")
    print("rungs:", dict(collections.Counter((e["rung"], e["success"]) for e in eps)))

    def table(title, key, rows=fails):
        c = collections.Counter(key(e) for e in rows)
        print(f"\n| {title} | failures | share |\n|---|---|---|")
        for k, v in c.most_common():
            print(f"| {k} | {v} | {v / len(rows):.3f} |")
        return dict(c)

    out["ending"] = table("how it ended", ending)
    out["ending_by_rung"] = table("how it ended, by rung", lambda e: f"{e['rung']}: {ending(e)}")
    out["distance"] = table("final grasp-point distance to target", lambda e: dist_bin(e["dist_cm"]))
    out["moved"] = table("an object moved > 3 cm", lambda e: e["moved_cm"] > 3)
    out["ever_success"] = table("target met at some point in the episode", lambda e: e["ever_success"])
    out["bad_cells"] = table("any non-ok cell or no-code turn", lambda e: e["bad_cells"] + e["no_code_turns"] > 0)
    out["by_part"] = table("part", lambda e: e["part"])
    out["by_family"] = table("family", lambda e: e["family"])

    d = [e["dist_cm"] for e in fails if e["dist_cm"] is not None]
    if d:
        q = statistics.quantiles(d, n=4)
        print(f"\nfinal distance over failures (cm): median {statistics.median(d):.1f}, quartiles {q[0]:.1f} / {q[2]:.1f}")
        out["dist_median_cm"] = statistics.median(d)
    done = [e for e in fails if ending(e) == "done() while not there" and e["claim_cm"] is not None and e["dist_cm"] is not None]
    if done:
        gap = [e["dist_cm"] - e["claim_cm"] for e in done]
        print(f"done() failures stating an error: {len(done)}; stated median {statistics.median(e['claim_cm'] for e in done):.1f} cm, "
              f"measured median {statistics.median(e['dist_cm'] for e in done):.1f} cm, measured minus stated median {statistics.median(gap):.1f} cm")
        out["done_claim"] = {"n": len(done), "stated_median": statistics.median(e["claim_cm"] for e in done),
                             "measured_median": statistics.median(e["dist_cm"] for e in done)}
    far = [e for e in fails if e["dist_cm"] is not None and e["dist_cm"] >= 10]
    print(f"failures ending >= 10 cm away (wrong object or lost, by proxy): {len(far)}; "
          f"of them ending closer than they started: {sum(e['dist_cm'] < e['start_cm'] for e in far)}")
    out["far"] = len(far)
    side = table("moved arm(s) ended on the other side of the table from the target", lambda e: e["other_side"])
    out["other_side"] = side
    out["other_side_far"] = sum(e["other_side"] for e in far)
    print(f"of the >= 10 cm failures, ended on the other side: {out['other_side_far']}")
    t = [e["turns"] for e in fails]
    print(f"turns over failures: median {statistics.median(t)}, mean {statistics.fmean(t):.1f}")

    # Same item met in another run of the same model: the item is within the model's reach.
    by_item = collections.defaultdict(list)
    for e in eps:
        by_item[e["item"]].append(e["success"])
    multi = [k for k, v in by_item.items() if len(v) > 1 and not all(v)]
    if multi:
        some = sum(any(by_item[k]) for k in multi)
        print(f"items seen in more than one run with a failure: {len(multi)}; met in at least one run: {some}")
        out["repeat_items"] = {"failing": len(multi), "met_elsewhere": some}
    return out


def main(argv):
    js = None
    if "--json" in argv:
        js = argv[argv.index("--json") + 1]
        argv = [a for a in argv if a not in ("--json", js)]
    res = []
    for a in argv:
        name, dirs = a.split("=", 1)
        eps = [e for d in dirs.split(",") for e in episodes(d)]
        res.append(report(name, eps))
    if js:
        Path(js).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
