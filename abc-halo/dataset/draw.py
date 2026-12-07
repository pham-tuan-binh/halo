"""Step 1, draw a scene: the config's mix turned into episode specs.

Episode i depends only on (generator_seed, i) and on the (task, seed) pairs drawn before it, so the first N specs
of any longer run are the same, and machine I of K plays the specs with i % K == I.
"""

from __future__ import annotations

import collections
import random
from typing import Any

#: Rungs whose episodes grasp something (the wrist turns and their stale-reading share apply).
GRASP_RUNGS = ("grasp_lift", "carry_to", "full", "full_bottle")
#: How each start kind of the mix begins: from the reset, or from a start state the teacher makes.
_START = {
    "scratch": None,
    "goal": "goal",
    "offnominal": "offnominal",
    "approach": "offnominal",
    "midtask": "midtask",
}


def _pick(rng: random.Random, weights: dict[Any, float]) -> Any:
    keys = list(weights)
    return rng.choices(keys, weights=[float(weights[k]) for k in keys])[0]


def task_pools(cfg: dict[str, Any]) -> dict[tuple[str, str], dict[str, list[str]]]:
    """(start kind, rung) -> family -> task names, for the families the config names."""
    from abc_rl.tasks import get_task, rung_tasks
    from abc_rl.teacher.midtask_starts import BOTTLE_TASKS
    from abc_rl.teacher.privileged import SCRATCH_FULL_TASKS

    pools: dict[tuple[str, str], dict[str, list[str]]] = {}
    for kind, rungs in cfg["mix"].items():
        for rung in rungs:
            if rung == "full":
                tasks = [get_task(t) for t in SCRATCH_FULL_TASKS]
            elif rung == "full_bottle":
                tasks = [get_task(t) for t in BOTTLE_TASKS]
            else:
                tasks = list(rung_tasks("core", rungs=(rung,)))
            by: dict[str, list[str]] = collections.defaultdict(list)
            for t in tasks:
                if t.family in cfg["families"]:
                    by[t.family].append(t.name)
            pools[(kind, rung)] = {f: sorted(v) for f, v in sorted(by.items())}
    return pools


def draw_specs(cfg: dict[str, Any], n: int) -> list[dict[str, Any]]:
    """The first ``n`` episode specs of the config."""
    from abc_rl.tasks import get_task

    pools = task_pools(cfg)
    cells = {(k, r): float(w) for k, rungs in cfg["mix"].items() for r, w in rungs.items()}
    lo, hi = cfg["seeds"]["train"]
    used: set[tuple[str, int]] = set()
    specs = []
    for i in range(n):
        rng = random.Random(f"{cfg['generator_seed']}:{i}")
        kind, rung = _pick(rng, cells)
        family = rng.choice(sorted(pools[(kind, rung)]))
        while True:
            task = rng.choice(pools[(kind, rung)][family])
            seed = rng.randrange(lo, hi)
            if seed not in get_task(task).excluded_seeds and (task, seed) not in used:
                break
        used.add((task, seed))
        spec = {
            "index": i,
            "task": task,
            "family": family,
            "rung": "full" if rung.startswith("full") else rung,
            "seed": seed,
            "perturbation": _pick(rng, cfg["perturbations"]),
            "split": "validation" if seed % int(cfg["seeds"]["validation_every"]) == 0 else "train",
            "start_kind": kind,
            "start": _START[kind],
            "start_sub": None,
            "landing_offset_m": float(
                _pick(
                    rng,
                    {
                        float(k): v
                        for k, v in cfg["landing_offset_m"][
                            "grasp" if rung in GRASP_RUNGS else "reach"
                        ].items()
                    },
                )
            ),
            "target_mode": "carried" if rng.random() < float(cfg["carried_share"]) else "reread",
            "stale_read_units": 0.0,
        }
        if kind == "goal":
            spec["start_sub"] = _pick(rng, cfg["goal_kinds"])
        elif kind == "offnominal":
            spec["start_sub"] = _pick(rng, cfg["offnominal_kinds"])
        elif kind == "approach":
            spec["start_sub"] = "hover"
        stale = cfg["stale_first_read"]["grasp" if rung in GRASP_RUNGS else "reach"]
        injected = cfg["wrist"]["recovery"] not in (None, "off", False) or rung not in GRASP_RUNGS
        share = float((stale.get("share_by_family") or {}).get(family, stale["share"]))
        if kind != "goal" and rung != "touch" and rng.random() < share and injected:
            spec["stale_read_units"] = float(round(rng.uniform(*stale["units"])))
            spec["target_mode"] = "carried"
        name = f"{kind}.{task}-s{seed}-{spec['perturbation']}"
        spec["id"] = (
            name
            + (f"-{spec['start_sub']}" if spec["start_sub"] else "")
            + ("-misread" if spec["stale_read_units"] else "")
        )
        specs.append(spec)
    return specs
