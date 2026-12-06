#!/usr/bin/env python
"""Does the top view show the target when the teacher closes (or opens) the gripper, and does the
acting arm's wrist view show it between the fingers? Reruns teacher-v6 episodes (their specs, as
``make_teacher_dataset.py generate --respec``) with a probe on every gripper change. Nothing goes
into a dataset; the output is a table per family.

    abc-halo/.venv/bin/python abc-halo/scripts/wrist_visibility.py --records R1.jsonl,R2.jsonl \
        --per-family 20 --out runs/wrist-visibility --workers 1

Moments: ``pre_close`` (fingers open around the target, about to close), ``post_close``, ``post_lift``
(the first move after the close), ``pre_open`` / ``post_open`` (a release). Per moment: the share of
the target the top camera sees against the same view without the arms (``top.visible``), its pixels
in the wrist image, and those between the fingers (``wrist.between_px``).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

_RESULT_KEYS = (
    "summary",
    "wall_s",
    "phases",
    "events",
    "teacher",
    "n_readings",
    "done_message",
    "error",
    "execution_offsets",
    "execution_offset_fallbacks",
)


def _install_probe(path: str, episode: str) -> None:
    """Wrap ``AbcBackend.execute`` (record around gripper changes) and ``TeacherPolicy.reset``
    (tell the backend which object and arm to watch)."""
    from abc_harness.contract import Waypoint
    from abc_rl.backend import AbcBackend
    from abc_rl.teacher import TeacherPolicy
    from abc_rl.teacher.visibility import top_view, wrist_view

    reset, execute = TeacherPolicy.reset, AbcBackend.execute

    def policy_reset(self: Any, observation: Any) -> None:
        reset(self, observation)
        self.oracle.backend._probe = {
            "episode": episode,
            "target": self.target.name,
            "arm": self.arm,
            "after_close": False,
            "n": 0,
        }

    def record(b: Any, moment: str) -> None:
        p = b._probe
        row = {
            "episode": p["episode"],
            "moment": moment,
            "arm": p["arm"],
            "top": top_view(b, p["target"]),
            "wrist": wrist_view(b, p["target"], p["arm"]),
            "gripper_width_m": round(float(b.get_state().arm(p["arm"]).gripper_width_m), 4),
        }
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if os.environ.get("WRIST_VISIBILITY_IMAGES"):  # the frames themselves, for a look
            img = Path(path).parent / "images" / f"{p['episode']}-{moment}-{p['n']}.png"
            img.parent.mkdir(exist_ok=True)
            for cam, name in (
                (f"{p['arm']}_wrist", img),
                ("top", Path(str(img)[:-4] + "-top.png")),
            ):
                # The camera rig, not backend.render: the teacher hooks that to log its sightings.
                frame = b.cameras.render(b._env.data, cam, depth=False, time_s=b.time_s)
                Image.fromarray(frame.rgb).save(name)
        p["n"] += 1

    def probed_execute(self: Any, waypoints: Any) -> Any:
        p = getattr(self, "_probe", None)
        if p is None:
            return execute(self, waypoints)
        wps = [Waypoint.from_dict(w) if isinstance(w, dict) else w for w in waypoints]
        t = getattr(wps[-1], p["arm"]) if wps else None
        g, cur = (None if t is None else t.gripper), float(self._cmd_grip[p["arm"]])
        closing = g is not None and g < 0.5 <= cur
        opening = g is not None and g >= 0.5 > cur
        if closing:
            record(self, "pre_close")
        elif opening:
            record(self, "pre_open")
        result = execute(self, waypoints)
        if closing:
            record(self, "post_close")
            p["after_close"] = True
        elif opening:
            record(self, "post_open")
        elif p["after_close"] and t is not None and t.pose is not None:
            record(self, "post_lift")
            p["after_close"] = False
        return result

    TeacherPolicy.reset = policy_reset
    AbcBackend.execute = probed_execute


def _one(spec: dict[str, Any], out: str, max_turns: int) -> dict[str, Any]:
    import make_teacher_dataset as mtd

    _install_probe(str(Path(out) / "moments.jsonl"), spec["id"])
    return mtd._run_one(spec, str(Path(out) / "gen"), 0.0, max_turns, False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--records", required=True, help="teacher episodes.jsonl file(s), comma-separated"
    )
    p.add_argument("--rungs", default="grasp_lift,carry_to,full")
    p.add_argument("--per-family", type=int, default=20)
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    (out / "gen").mkdir(parents=True, exist_ok=True)
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in a.records.split(","):
        for line in open(path):
            r = json.loads(line)
            s = r.get("summary") or {}
            if (
                not s
                or s["terminal_reason"] == "infrastructure_failure"
                or "state_bin" in r
                or r.get("aided")
                or r["rung"] not in a.rungs.split(",")
            ):
                continue
            pools[r["family"]].append({k: v for k, v in r.items() if k not in _RESULT_KEYS})
    rng = random.Random(0)
    specs = [
        s
        for fam in sorted(pools)
        for s in rng.sample(pools[fam], min(a.per_family, len(pools[fam])))
    ]
    done = set()
    if (out / "episodes.jsonl").exists():
        done = {json.loads(line)["id"] for line in open(out / "episodes.jsonl")}
    todo = [s for s in specs if s["id"] not in done]
    print(
        f"wrist-visibility episodes={len(specs)} todo={len(todo)} families={ {f: min(a.per_family, len(v)) for f, v in sorted(pools.items())} }",
        flush=True,
    )
    with (
        mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool,
        open(out / "episodes.jsonl", "a") as f,
    ):
        jobs = [pool.apply_async(_one, (s, str(out), a.max_turns)) for s in todo]
        for s, job in zip(todo, jobs, strict=True):
            try:
                rec = job.get(timeout=1800)
            except Exception as e:  # one lost episode, not the run
                rec = {**s, "error": f"{type(e).__name__}: {e}"[:300]}
            f.write(
                json.dumps(
                    {
                        k: rec.get(k)
                        for k in ("id", "family", "rung", "task", "summary", "events", "error")
                    }
                )
                + "\n"
            )
            f.flush()
    _table(out)


def _median(xs: list) -> Any:
    return sorted(xs)[len(xs) // 2]


def _table(out: Path) -> None:
    eps = {json.loads(line)["id"]: json.loads(line) for line in open(out / "episodes.jsonl")}
    by = defaultdict(lambda: defaultdict(list))
    for line in open(out / "moments.jsonl"):
        m = json.loads(line)
        e = eps.get(m["episode"])
        if e is None:
            continue
        by[(e["family"], m["moment"])]["top"].append(m["top"]["visible"])
        by[(e["family"], m["moment"])]["top_px"].append(m["top"]["px"])
        by[(e["family"], m["moment"])]["wrist_px"].append(m["wrist"]["px"])
        by[(e["family"], m["moment"])]["between"].append(m["wrist"]["between_px"])
    rows = []
    for (fam, moment), v in sorted(by.items()):
        n = len(v["top"])
        rows.append(
            {
                "family": fam,
                "moment": moment,
                "n": n,
                "top_visible_median": _median(v["top"]),
                "top_half_or_more": round(sum(x >= 0.5 for x in v["top"]) / n, 3),
                "top_under_quarter": round(sum(x < 0.25 for x in v["top"]) / n, 3),
                "wrist_target_seen": round(sum(x >= 50 for x in v["wrist_px"]) / n, 3),
                "wrist_between_fingers": round(sum(x >= 50 for x in v["between"]) / n, 3),
                "wrist_between_px_median": _median(v["between"]),
            }
        )
    (out / "table.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print("visibility " + json.dumps(r))


if __name__ == "__main__":
    main()
