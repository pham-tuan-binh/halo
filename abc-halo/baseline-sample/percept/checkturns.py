#!/usr/bin/env python
"""Check turns of logged rollouts scored in image units: stated offsets, offsets implied by absolute readings.

    ABC_ROOT=<abc checkout> MUJOCO_GL=egl abc-halo/.venv/bin/python abc-halo/baseline-sample/percept/checkturns.py \
        --run <rollouts out dir> --out <dir>                  # one rollouts.py output (episodes + trajectories)
    ... checkturns.py --score <dir>/turns.jsonl              # tables again from saved turns

For every episode the scene is rebuilt from (task, seed, perturbation) and its top camera read runner side (the
reset camera is a deterministic function of those; checked against warmstart's probe truth). For every assistant
turn after the first, the image it reads is the top view at the end of the previous user message, taken at the
acting arm's tool position stated there. True readings on the 0-1000 grid (teacher-v3's convention,
``abc_rl.teacher.truth``): the target's top centre and that tool point, offset = target minus gripper.

From the reply: the stated offset (``rel = (dx, dy)``), the absolute gripper reading of this turn (a coordinate
after "gripper" in the plan, or ``pix[k] = (u, v)`` written this turn) and the latest target reading (this turn's
or an earlier one). Writes ``turns.jsonl`` (one line per turn) and ``summary.json``; the scoring is standard
library + numpy.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REL = re.compile(r"\brel\s*=\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")
# A gripper reading logged by sighting index (the teacher's styles: pix[k], readings[k], px_of[k], img_pts[k], ...).
_PIX = re.compile(r"\b\w+\[\d+\]\s*=\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)")
_TGT = re.compile(r"\b\w*(?:tgt|target|goal|obj)\w*\s*=\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)")
_ARM = re.compile(r"""\bARM\s*=\s*['"](left|right)['"]""")
_STATE = re.compile(r"- (left|right) arm: tool position \[(-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\]")
_PAIR = re.compile(r"\(\s*(-?\d{1,4})\s*,\s*(-?\d{1,4})\s*\)")
_BINS = ((0, 25), (25, 50), (50, 100), (100, 200), (200, 5000))


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")


def plan_readings(plan: str) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """(gripper, target) absolute readings in a plan: a pair is the gripper's when "gripper" is in the
    clause before it; the first other pair that is not an offset ("right of", "below", "i.e.") is the target."""
    grip = tgt = None
    last = 0
    for m in _PAIR.finditer(plan):
        before = re.split(r"[.;!?\n]\s", plan[last : m.start()])[-1].lower()
        last = m.end()
        xy = (float(m.group(1)), float(m.group(2)))
        if min(xy) < 0 or "i.e." in before or "offset" in before or " of the gripper" in before:
            continue
        if "gripper" in before or "grasp point" in before:
            grip = grip or xy
        elif tgt is None:
            tgt = xy
    return grip, tgt


def episode_turns(messages: list[dict], project) -> list[dict]:
    """One record per assistant turn after the first, with the truth of the image it read."""
    arm = None
    out = []
    last_target = None
    prev_rel = None
    user_text = None
    k = 0
    for m in messages:
        if m["role"] == "user":
            user_text = _text(m["content"])
            continue
        if m["role"] != "assistant":
            continue
        k += 1
        reply = _text(m["content"])
        plan, _, code = reply.partition("```")
        arm = arm or (_ARM.search(reply).group(1) if _ARM.search(reply) else None)
        g_plan, t_plan = plan_readings(plan)
        pix = _PIX.findall(code)
        tg = _TGT.search(code)
        t_read = (float(tg.group(1)), float(tg.group(2))) if tg else t_plan
        if t_read is not None and last_target is None:
            last_target = t_read  # the first target reading (turn 1); later plan pairs are ambiguous
        rel_m = _REL.search(reply)
        rel = (float(rel_m.group(1)), float(rel_m.group(2))) if rel_m else None
        if k == 1 or arm is None or user_text is None:
            prev_rel = rel or prev_rel
            continue
        poses = {a: (float(x), float(y), float(z)) for a, x, y, z in _STATE.findall(user_text)}
        if arm not in poses:
            continue
        true_target, true_grip = project(None), project(poses[arm])
        g_read = (float(pix[-1][0]), float(pix[-1][1])) if pix else None  # plan pairs name earlier images
        rec = {
            "turn": k,
            "arm": arm,
            "true_offset": [true_target[0] - true_grip[0], true_target[1] - true_grip[1]],
            "true_gripper": list(true_grip),
            "true_target": list(true_target),
            "tool_z": poses[arm][2],
            "stated_offset": list(rel) if rel else None,
            "gripper_source": "pix" if pix else ("plan" if g_plan else None),
            "prev_stated_offset": list(prev_rel) if prev_rel else None,
            "gripper_read": list(g_read) if g_read else None,
            "target_read_this_turn": list(t_read) if t_read else None,
            "target_read_first": list(last_target) if last_target else None,
        }
        if g_read and last_target:
            rec["implied_offset"] = [last_target[0] - g_read[0], last_target[1] - g_read[1]]
        if g_read and tg and k > 2:  # both read in this check turn's image (the subtraction format)
            rec["implied_fresh"] = [t_read[0] - g_read[0], t_read[1] - g_read[1]]
        out.append(rec)
        prev_rel = rel or prev_rel
    return out


def build(run: Path, out: Path) -> None:
    from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415  (simulator only for this step)
    from abc_rl.teacher.privileged import Oracle  # noqa: PLC0415
    from abc_rl.teacher.truth import to_grid  # noqa: PLC0415

    episodes = {}
    for line in (run / "episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        episodes[(e["group"], e["sample"])] = e
    out.mkdir(parents=True, exist_ok=True)
    cameras: dict[tuple, Any] = {}
    env = None
    n = 0
    with open(out / "turns.jsonl", "w") as f:
        for line in (run / "trajectories.jsonl").read_text().splitlines():
            t = json.loads(line)
            e = episodes.get((t["group"], t["sample"]))
            if e is None:
                continue
            key = (e["task"], e["seed"], e["perturbation"])
            if key not in cameras:
                if env is not None:
                    env.close()
                env = AbcCodeEnv(
                    EnvConfig(
                        sdk_profile=e["sdk_profile"],
                        image_size=(480, 640),
                        auto_views=("top",),
                        sandbox="subprocess",
                        record_video=False,
                        perturbation=e["perturbation"],
                    )
                )
                env.reset(task=e["task"], seed=e["seed"])
                o = Oracle(env)
                cameras[key] = o.camera()
            (fx, fy, cx, cy), cam_to_w = cameras[key]
            inv = np.linalg.inv(cam_to_w)
            metrics = e.get("rung_metrics") or {}
            if isinstance(metrics, str):
                metrics = eval(metrics, {"__builtins__": {}})  # repr of a plain dict in the episode log
            box = (metrics.get("target_box_m") or {}).get("any")
            if not box:
                continue
            top = ((box[0][0] + box[1][0]) / 2, (box[0][1] + box[1][1]) / 2, box[1][2])

            def project(p, inv=inv, fx=fx, fy=fy, cx=cx, cy=cy, top=top):
                q = inv @ np.r_[np.asarray(top if p is None else p, float), 1.0]
                return to_grid((fx * q[0] / q[2] + cx, fy * q[1] / q[2] + cy), (480, 640))

            for rec in episode_turns(t["messages"], project):
                rec.update(
                    {
                        "group": t["group"],
                        "sample": t["sample"],
                        "task": e["task"],
                        "displaced_m": metrics.get("max_displacement_m"),
                    }
                )
                f.write(json.dumps(rec) + "\n")
                n += 1
    if env is not None:
        env.close()
    print(f"turns={n} scenes={len(cameras)}", flush=True)


# ---------------------------------------------------------------------------- scoring
def _rank(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for k, i in enumerate(order):
        r[i] = float(k)
    return r


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    return round(float(np.corrcoef(_rank(a), _rank(b))[0, 1]), 3)


def score(pairs: list[tuple[list[float], list[float]]]) -> dict[str, Any]:
    """(estimate, truth) offset pairs in grid units -> agreement statistics."""
    if not pairs:
        return {"n": 0}
    est = np.array([p[0] for p in pairs], float)
    tru = np.array([p[1] for p in pairs], float)
    ne, nt = np.hypot(*est.T), np.hypot(*tru.T)
    cos = (est * tru).sum(1) / np.maximum(ne * nt, 1e-9)
    err = np.hypot(*(est - tru).T)
    out = {
        "n": len(pairs),
        "spearman_dist": spearman(list(nt), list(ne)),
        "spearman_dx": spearman(list(tru[:, 0]), list(est[:, 0])),
        "spearman_dy": spearman(list(tru[:, 1]), list(est[:, 1])),
        "right_direction": round(float((cos > 0.5).mean()), 3),
        "err_median": round(float(np.median(err)), 1),
        "true_dist_median": round(float(np.median(nt)), 1),
        "est_dist_median": round(float(np.median(ne)), 1),
        "est_median_xy": [round(float(np.median(est[:, 0])), 1), round(float(np.median(est[:, 1])), 1)],
    }
    out["by_true_dist"] = {
        f"{lo}-{hi}": {
            "n": int(m.sum()),
            "est_dist_median": round(float(np.median(ne[m])), 1),
            "err_median": round(float(np.median(err[m])), 1),
            "right_direction": round(float((cos[m] > 0.5).mean()), 3),
        }
        for lo, hi in _BINS
        if (m := (nt >= lo) & (nt < hi)).sum()
    }
    return out


def regress(turns: list[dict], marginal: tuple[float, float]) -> dict[str, Any]:
    """Least squares of each stated offset component on (true, previous stated, turn, 1); the teacher's marginal
    enters as the constant's reference. Reported: R^2 of the full model and of each regressor alone."""
    rows = [t for t in turns if t["stated_offset"] and t["prev_stated_offset"]]
    out: dict[str, Any] = {"n": len(rows)}
    if len(rows) < 10:
        return out
    for i, axis in enumerate("xy"):
        y = np.array([t["stated_offset"][i] for t in rows])
        cols = {
            "true": np.array([t["true_offset"][i] for t in rows]),
            "prev_stated": np.array([t["prev_stated_offset"][i] for t in rows]),
            "turn": np.array([t["turn"] for t in rows], float),
        }

        def r2(names: list[str]) -> tuple[float, list[float]]:
            X = np.column_stack([cols[n] for n in names] + [np.ones(len(y))])
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            res = y - X @ beta
            return round(float(1 - res.var() / y.var()), 3), [round(float(b), 3) for b in beta]

        full, beta = r2(list(cols))
        out[axis] = {
            "r2_full": full,
            "beta_true_prev_turn_const": beta,
            **{f"r2_{n}": r2([n])[0] for n in cols},
            "stated_mean": round(float(y.mean()), 1),
            "stated_sd": round(float(y.std()), 1),
            "teacher_marginal": marginal[i],
            "mse_vs_marginal": round(float(((y - marginal[i]) ** 2).mean()), 1),
        }
    return out


def summarize(turns: list[dict], marginal: tuple[float, float]) -> dict[str, Any]:
    stated = [t for t in turns if t["stated_offset"]]
    implied = [t for t in turns if t.get("implied_offset")]
    both = [t for t in turns if t["stated_offset"] and t.get("implied_offset")]
    return {
        "turns": len(turns),
        "stated_offset": score([(t["stated_offset"], t["true_offset"]) for t in stated]),
        "stated_offset_samples_0_3": score([(t["stated_offset"], t["true_offset"]) for t in stated if t["sample"] < 4]),
        "implied_by_absolutes": score([(t["implied_offset"], t["true_offset"]) for t in implied]),
        "implied_fresh_check_turns": score(
            [(t["implied_fresh"], t["true_offset"]) for t in turns if t.get("implied_fresh")]
        ),
        "fresh_target_error_median": round(
            statistics.median(math.dist(t["target_read_this_turn"], t["true_target"]) for t in turns if t.get("implied_fresh")), 1
        )
        if any(t.get("implied_fresh") for t in turns)
        else None,
        "fresh_gripper_error_median": round(
            statistics.median(math.dist(t["gripper_read"], t["true_gripper"]) for t in turns if t.get("implied_fresh")), 1
        )
        if any(t.get("implied_fresh") for t in turns)
        else None,
        "implied_turn2": score(
            [(t["implied_offset"], t["true_offset"]) for t in implied if t["turn"] == 2]
        ),
        "gripper_read_error_median": round(
            statistics.median(math.dist(t["gripper_read"], t["true_gripper"]) for t in implied), 1
        )
        if implied
        else None,
        "turns_with_both": len(both),
        "constant_prediction_teacher_marginal": score([(list(marginal), t["true_offset"]) for t in stated]),
        "regression": regress(turns, marginal),
    }


def teacher_marginal(rows: Path) -> tuple[float, float]:
    """Median stated check offset of the teacher's true-reading episode rows."""
    xs, ys = [], []
    for line in rows.read_text().splitlines():
        r = json.loads(line)
        if r.get("reading_source") != "true" or r.get("row_kind", "episode") != "episode":
            continue
        msgs = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
        last = [m for m in msgs if m["role"] == "assistant"][-1]
        m = _REL.search(_text(last["content"]))
        if m:
            xs.append(float(m.group(1)))
            ys.append(float(m.group(2)))
    return (statistics.median(xs), statistics.median(ys)) if xs else (0.0, 0.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--score", type=Path, help="a turns.jsonl to summarise (no simulator)")
    p.add_argument("--teacher-rows", type=Path, default=Path("abc-halo/data/teacher-v3/sft/train.jsonl"))
    args = p.parse_args()
    if args.run:
        build(args.run, args.out)
        args.score = args.out / "turns.jsonl"
    turns = [json.loads(line) for line in args.score.read_text().splitlines()]
    marginal = teacher_marginal(args.teacher_rows) if args.teacher_rows.exists() else (0.0, 0.0)
    summary = {"teacher_marginal_offset": marginal, **summarize(turns, marginal)}
    (args.score.parent / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    json.dump(summary, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
