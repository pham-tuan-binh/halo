"""Check that an optimized ABC checkout and profile give the same episodes as a reference.

For each task and seed, one worker process records the initial state, a full model
fingerprint, the state and native evaluator output after a fixed motion script, and
hashes of the top camera RGB and depth. The reference run uses a fresh simulator per
episode; the candidate runs every seed of a task in one process (reused simulators,
seeds out of order and repeated). Any difference is printed and fails the check.

    python packages/abc-rl/tests/equivalence.py --reference-root ~/abc --candidate-root ~/abc-fast \\
        --tasks inhand_transfer_item_to_other_side,spell_cat --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_sim import TASKS, _motion_script  # noqa: E402


def _hash(arr) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def _full_model_hash(model) -> str:
    import numpy as np

    h = hashlib.sha256()
    for name in sorted(dir(model)):
        # Asset paths (and their offsets) depend on where the checkout lives.
        if name.startswith("_") or name in (
            "paths",
            "mesh_pathadr",
            "tex_pathadr",
            "hfield_pathadr",
        ):
            continue
        v = getattr(model, name, None)
        if isinstance(v, np.ndarray) and v.size:
            h.update(name.encode())
            h.update(np.ascontiguousarray(v).view(np.uint8).tobytes())
    for attr in ("opt", "stat"):
        h.update(repr(getattr(model, attr)).encode())
    return h.hexdigest()[:16]


def episode_record(task: str, seed: int, *, render: bool) -> dict[str, Any]:
    from abc_rl.backend import AbcBackend

    b = AbcBackend(task, seed, physics_budget=10_000_000)
    m, d = b.sim.model, b.sim.data
    rec: dict[str, Any] = {
        "initial_state_hash": b.scene_config()["initial_state_hash"],
        "model": _full_model_hash(m),
        "instruction": b.instruction,
        "evaluate_reset": b.evaluate(),
        "env_reused": b.env_reused,
    }
    if render:
        f = b.render("top", depth=True)
        rec["rgb"], rec["depth"] = _hash(f.rgb), _hash(f.depth)
        rec["external"] = _hash(b.render_external(size=(360, 480)))
    for wps in _motion_script(b):
        r = b.execute(wps)
        rec.setdefault("status", []).append(r.status)
    rec["qpos_after"] = _hash(d.qpos)
    rec["qvel_after"] = _hash(d.qvel)
    rec["evaluate_after"] = b.evaluate()
    rec["physics_steps"] = b.physics_steps
    b.close()
    return rec


def worker(a: argparse.Namespace) -> None:
    from abc_rl import fast

    fast.configure(a.profile)
    out = {}
    for seed in [int(s) for s in a.seeds.split(",")]:
        out.setdefault(str(seed), []).append(episode_record(a.task, seed, render=not a.no_render))
    print(json.dumps(out))


def _run(root: str, profile: str, task: str, seeds: list[int], *, render: bool) -> dict:
    env = {**os.environ, "ABC_ROOT": str(Path(root).expanduser())}
    cmd = [sys.executable, __file__, "_worker", "--task", task, "--profile", profile]
    cmd += ["--seeds", ",".join(map(str, seeds))] + ([] if render else ["--no-render"])
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not lines:
        raise RuntimeError(f"{task} under {root} ({profile}) failed: {p.stderr[-3000:]}")
    return json.loads(lines[-1])


def compare(a: argparse.Namespace) -> int:
    seeds = [int(s) for s in a.seeds.split(",")]
    # Candidate order: shuffled and repeated, so reused simulators see every transition.
    order = seeds[1:] + seeds[:1] + seeds[::-1]
    failures = 0
    for task in a.tasks.split(",") if a.tasks else TASKS:
        ref: dict[str, list] = {}
        for seed in seeds:  # one process per episode
            ref.update(_run(a.reference_root, "isolated", task, [seed], render=not a.no_render))
        cand = _run(a.candidate_root, a.profile, task, order, render=not a.no_render)
        diffs = []
        for seed, recs in cand.items():
            want = {k: v for k, v in ref[seed][0].items() if k != "env_reused"}
            for i, got in enumerate(recs):
                for k, v in want.items():
                    if got.get(k) != v:
                        diffs.append(f"seed {seed} run {i} {k}: {v!r} != {got.get(k)!r}")
        reused = sum(r["env_reused"] for recs in cand.values() for r in recs)
        total = sum(len(recs) for recs in cand.values())
        verdict = "identical" if not diffs else f"{len(diffs)} differences"
        print(f"task={task} episodes={total} reused={reused} result={verdict}", flush=True)
        for line in diffs[:20]:
            print(f"  {line}")
        failures += bool(diffs)
    return 1 if failures else 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    w = sub.add_parser("_worker")
    w.add_argument("--task", required=True)
    w.add_argument("--seeds", required=True)
    w.add_argument("--profile", default="default")
    w.add_argument("--no-render", action="store_true")
    p.add_argument("--reference-root", default=os.environ.get("ABC_REFERENCE_ROOT"))
    p.add_argument("--candidate-root", default=os.environ.get("ABC_ROOT"))
    p.add_argument("--profile", default="default", help="candidate abc_rl.fast profile")
    p.add_argument("--tasks", default="")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args()
    if a.cmd == "_worker":
        worker(a)
        return
    if not a.reference_root or not a.candidate_root:
        p.error(
            "--reference-root and --candidate-root (or ABC_REFERENCE_ROOT / ABC_ROOT) are required"
        )
    sys.exit(compare(a))


if __name__ == "__main__":
    main()
