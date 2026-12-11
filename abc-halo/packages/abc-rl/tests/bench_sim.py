"""Benchmark ABC-Sim episodes through ``AbcBackend``: memory, reset, physics, rendering, scaling.

Every measurement runs in a fresh worker process so import time, peak RSS and
leaks are not shared between tasks. Results are JSON lines.

    python packages/abc-rl/tests/bench_sim.py tasks --out runs/bench/tasks.jsonl            # every task, one at a time
    python packages/abc-rl/tests/bench_sim.py tasks --tasks inhand_transfer_item_to_other_side --cycles 3
    python packages/abc-rl/tests/bench_sim.py scaling --procs 1,2,4,8,16 --out runs/bench/scaling.jsonl
    python packages/abc-rl/tests/bench_sim.py episode --repeats 3 --out runs/bench/episode.jsonl
    python packages/abc-rl/tests/bench_sim.py table runs/bench/tasks.jsonl                  # markdown table

``--profile`` selects an ``abc_rl.fast`` profile; ``--label`` tags rows (e.g. the ABC revision).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# The survey's core and stretch tasks plus the held-out dish rack (docs/abc_task_survey.md, section 7).
TASKS = (
    "inhand_transfer_item_to_other_side",
    "put_plastic_bottles_in_bin",
    "throw_plastic_bottles_in_bin",
    "grab_specific_object_from_clutter",
    "put_relative",
    "spell_cat",
    "count_into_opaque_box",
    "sort_lego_blocks",
    "sweep_away_paper_scraps_from_table",
    "set_up_chess_pieces_on_board",
    "sort_nuts_and_bolts",
    "conveyor_pick",
    "load_plates_into_dish_rack",
)
_HERE = Path(__file__).resolve().parent


def _rss_mb() -> tuple[float, float]:
    """Current and peak resident set size of this process in MB (VmRSS, VmHWM)."""
    fields = {}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("VmRSS", "VmHWM")):
                key, value = line.split(":")
                fields[key] = int(value.split()[0]) / 1024.0
    return round(fields["VmRSS"], 1), round(fields["VmHWM"], 1)


def _timed(fn, n: int) -> float:
    """Mean wall time of ``fn()`` in milliseconds over ``n`` calls after one warm-up."""
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return round((time.perf_counter() - t) / n * 1000.0, 3)


def _model_bytes(m) -> dict[str, float]:
    import mujoco

    mb = 1024.0 * 1024.0
    mesh = (
        4 * 3 * (m.nmeshvert + m.nmeshnormal) + 4 * 2 * m.nmeshtexcoord + 4 * 9 * m.nmeshface
    ) + 4 * m.nmeshgraph
    return {
        "model_mb": round(mujoco.mj_sizeModel(m) / mb, 1),
        "mesh_mb": round(mesh / mb, 1),
        "texture_mb": round(m.ntexdata / mb, 1),
        "data_arena_mb": round((m.narena + m.nbuffer) / mb, 1),
        "nmesh": int(m.nmesh),
        "ntex": int(m.ntex),
        "ngeom": int(m.ngeom),
        "nbody": int(m.nbody),
        "nq": int(m.nq),
    }


def _motion_script(backend) -> list:
    """Both arms down to the table front, grippers closed and opened, then home: generic for every scene."""
    from abc_harness.contract import ArmTarget, Pose, Waypoint
    from abc_rl.backend import top_down_quat

    q = tuple(float(v) for v in top_down_quat(0.0))

    def both(x, z, grip):
        return Waypoint(
            left=ArmTarget(Pose((x, 0.20, z), q), grip),
            right=ArmTarget(Pose((x, -0.20, z), q), grip),
        )

    return [
        [both(0.30, 0.14, 1.0)],
        [both(0.35, 0.06, 1.0)],
        [both(0.35, 0.06, 0.0)],
        [both(0.30, 0.14, 1.0)],
        [backend.home_waypoint()],
    ]


def _run_script(backend) -> tuple[int, float]:
    steps0, t = backend.physics_steps, time.perf_counter()
    for wps in _motion_script(backend):
        r = backend.execute(wps)
        if r.status != "ok":
            raise RuntimeError(f"motion script failed: {r.status} {r.message}")
    return backend.physics_steps - steps0, time.perf_counter() - t


def _make_backend(task: str, seed: int, **kw):
    from abc_rl.backend import AbcBackend

    return AbcBackend(task, seed, physics_budget=10_000_000, **kw)


def worker_task(a: argparse.Namespace) -> dict[str, Any]:
    """One task in this process: import, construct, step, render, evaluate, leak."""
    out: dict[str, Any] = {"task": a.task, "profile": a.profile, "host": os.uname().nodename}
    t = time.perf_counter()
    from abc_rl import fast, upstream

    fast.configure(a.profile)
    import mujoco  # noqa: F401
    from abc_rl.backend import AbcBackend  # noqa: F401
    from abc_rl.backend.cameras import CameraRig
    from abc_rl.diagnostics import MujocoContactProbe

    upstream.import_abc_sim()
    out["import_s"] = round(time.perf_counter() - t, 3)
    out["rss_import_mb"] = _rss_mb()[0]

    t = time.perf_counter()
    b = _make_backend(a.task, a.seed, enable_depth=True)
    out["construct_first_s"] = round(time.perf_counter() - t, 3)
    out["rss_construct_mb"], out["peak_construct_mb"] = _rss_mb()
    out.update(_model_bytes(b.sim.model))
    out["initial_state_hash"] = b.scene_config()["initial_state_hash"]

    # Physics: the bare backend, then with the env's per-control-step work added piece by piece.
    probe = MujocoContactProbe(b.sim.model, b.sim.data, r".*")
    steps, wall = _run_script(b)
    out["sim_s_script"] = round(steps * b.physics_dt_s, 2)
    out["steps_per_s"] = round(steps / wall)
    out["rtf"] = round(steps * b.physics_dt_s / wall, 2)
    b.on_control_step = lambda be: be.evaluate()
    steps, wall = _run_script(b)
    out["steps_per_s_eval"] = round(steps / wall)

    def eval_probe(be):
        be.evaluate()
        probe.sample(be.time_s, be.physics_steps)

    b.on_control_step = eval_probe
    steps, wall = _run_script(b)
    out["steps_per_s_eval_probe"] = round(steps / wall)
    last = {"t": -1.0}

    def eval_probe_video(be):
        eval_probe(be)
        if be.time_s - last["t"] >= 0.1 - 1e-9:  # EnvConfig.video_fps = 10
            be.render_external(size=(360, 480))
            last["t"] = be.time_s

    b.on_control_step = eval_probe_video
    steps, wall = _run_script(b)
    out["steps_per_s_eval_probe_video"] = round(steps / wall)
    b.on_control_step = None
    out["rss_after_motion_mb"], out["peak_after_motion_mb"] = _rss_mb()

    # Per-call costs.
    out["evaluate_ms"] = _timed(b.evaluate, 200)
    out["probe_ms"] = _timed(lambda: probe.sample(b.time_s, b.physics_steps), 200)
    out["get_state_ms"] = _timed(b.get_state, 200)
    out["render_top_640_rgb_ms"] = _timed(lambda: b.render("top"), a.renders)
    out["render_top_640_rgbd_ms"] = _timed(lambda: b.render("top", depth=True), a.renders)
    small = CameraRig(b.sim.model, (240, 320), b.world_from_W())
    d = b.sim.data
    out["render_top_320_rgb_ms"] = _timed(
        lambda: small.render(d, "top", depth=False, time_s=0.0), a.renders
    )
    out["render_top_320_rgbd_ms"] = _timed(
        lambda: small.render(d, "top", depth=True, time_s=0.0), a.renders
    )
    small.close()
    out["render_external_ms"] = _timed(lambda: b.render_external(size=(360, 480)), a.renders)
    out["rss_after_render_mb"], out["peak_after_render_mb"] = _rss_mb()
    t = time.perf_counter()
    b.close()
    out["close_s"] = round(time.perf_counter() - t, 3)
    out["rss_after_close_mb"] = _rss_mb()[0]

    # Repeated construct + close: reset time after warm caches, and RSS growth per episode.
    times, rss, reused = [], [], []
    for i in range(a.cycles):
        t = time.perf_counter()
        b = _make_backend(a.task, a.seed + 1 + i, enable_depth=True)
        b.render("top")
        times.append(round(time.perf_counter() - t, 3))
        reused.append(bool(getattr(b, "env_reused", False)))
        b.close()
        rss.append(_rss_mb()[0])
    out["construct_repeat_s"] = times
    out["env_reused"] = reused
    out["rss_cycles_mb"] = rss
    out["peak_mb"] = _rss_mb()[1]
    return out


def worker_spin(a: argparse.Namespace) -> dict[str, Any]:
    """Construct, then repeat the motion script until ``--seconds`` elapse; for scaling runs."""
    from abc_rl import fast

    fast.configure(a.profile)
    b = _make_backend(a.task, a.seed, enable_depth=False)
    if a.eval:
        b.on_control_step = lambda be: be.evaluate()
    deadline = time.perf_counter() + a.seconds
    steps, wall = 0, 0.0
    while time.perf_counter() < deadline:
        s, w = _run_script(b)
        steps, wall = steps + s, wall + w
    b.close()
    return {"steps": steps, "wall_s": round(wall, 3), "peak_mb": _rss_mb()[1]}


def worker_episode(a: argparse.Namespace) -> dict[str, Any]:
    """One full scripted episode through ``AbcCodeEnv`` with the given env config."""
    from abc_rl import fast

    fast.configure(a.profile)
    from abc_rl.env import AbcCodeEnv, EnvConfig
    from abc_rl.runner import make_policy, run_episode

    config = EnvConfig(**json.loads(a.env_config))
    walls, summaries = [], []
    with tempfile.TemporaryDirectory() as tmp, AbcCodeEnv(config) as env:
        for i in range(a.episodes):  # one persistent worker serving several episodes
            t = time.perf_counter()
            s = run_episode(
                env,
                make_policy(a.policy),
                a.episode_task,
                a.seed,
                out_dir=Path(tmp) / f"run{i}",
                policy_spec=a.policy,
            )
            walls.append(round(time.perf_counter() - t, 2))
            summaries.append(s.to_dict())
    d = summaries[-1]
    return {
        "policy": a.policy,
        "seed": a.seed,
        "env_config": json.loads(a.env_config),
        "episodes": a.episodes,
        "wall_s": walls[-1],
        "walls_s": walls,
        "success": d.get("success"),
        "turns": d.get("turns"),
        "physics_steps": d.get("physics_steps"),
        "same_outcome": len(
            {(x.get("success"), x.get("turns"), x.get("physics_steps")) for x in summaries}
        )
        == 1,
        "terminal_reason": d.get("terminal_reason"),
        "peak_mb": _rss_mb()[1],
    }


def _spawn(args: list[str], *, env: dict[str, str] | None = None) -> subprocess.Popen:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def _collect(p: subprocess.Popen, timeout_s: float) -> dict[str, Any]:
    try:
        stdout, stderr = p.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        p.kill()
        return {"error": f"timeout after {timeout_s} s"}
    lines = [ln for ln in stdout.splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not lines:
        return {"error": f"exit {p.returncode}: {stderr.strip()[-2000:]}"}
    return json.loads(lines[-1])


def _append(path: str | None, row: dict[str, Any]) -> None:
    print(json.dumps(row), flush=True)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")


def cmd_tasks(a: argparse.Namespace) -> None:
    for task in a.tasks.split(",") if a.tasks else TASKS:
        args = ["_task", "--task", task, "--seed", str(a.seed), "--profile", a.profile]
        args += ["--cycles", str(a.cycles), "--renders", str(a.renders)]
        row = _collect(_spawn(args), a.timeout_s)
        _append(a.out, {"task": task, "profile": a.profile, "label": a.label, **row})


def cmd_scaling(a: argparse.Namespace) -> None:
    for n in [int(x) for x in a.procs.split(",")]:
        args = ["_spin", "--task", a.task, "--seconds", str(a.seconds), "--profile", a.profile]
        args += ["--eval"] if a.eval else []
        procs = [_spawn([*args, "--seed", str(i)]) for i in range(n)]
        rows = [_collect(p, 600) for p in procs]
        ok = [r for r in rows if "error" not in r]
        total = sum(r["steps"] / r["wall_s"] for r in ok)
        row = {
            "label": a.label,
            "task": a.task,
            "profile": a.profile,
            "eval": a.eval,
            "procs": n,
            "ok": len(ok),
            "steps_per_s_total": round(total),
            "steps_per_s_per_proc": round(total / max(1, len(ok))),
            "peak_mb_max": max((r["peak_mb"] for r in ok), default=None),
            "cpus": os.cpu_count(),
            "errors": [r["error"][-300:] for r in rows if "error" in r],
        }
        _append(a.out, row)


def cmd_episode(a: argparse.Namespace) -> None:
    configs = {
        "default": {},
        "training": {"record_video": False},
        "training_lean": {"record_video": False, "diagnostics": False},
    }
    for name in a.configs.split(","):
        for _ in range(a.repeats):
            args = ["_episode", "--policy", a.policy, "--episode-task", a.episode_task]
            args += ["--seed", str(a.seed), "--profile", a.profile]
            args += ["--env-config", json.dumps(configs[name]), "--episodes", str(a.episodes)]
            env = dict(os.environ)
            if a.lp_threads == "auto":  # share the cores between the concurrent software renderers
                env["LP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 1) // a.parallel))
            elif a.lp_threads:
                env["LP_NUM_THREADS"] = a.lp_threads
            t = time.perf_counter()
            procs = [_spawn(args, env=env) for _ in range(a.parallel)]
            rows = [_collect(p, a.timeout_s) for p in procs]
            wall = time.perf_counter() - t
            ok = [r for r in rows if "error" not in r]
            row = dict(ok[0] if ok else rows[0])
            row.update(
                parallel=a.parallel,
                lp_num_threads=env.get("LP_NUM_THREADS"),
                batch_wall_s=round(wall, 1),
                episodes_per_hour=round(len(ok) * a.episodes * 3600 / wall),
                ok=len(ok),
            )
            _append(a.out, {"config": name, "profile": a.profile, "label": a.label, **row})


def cmd_table(a: argparse.Namespace) -> None:
    cols = a.columns.split(",")
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for path in a.files:
        for line in open(path):
            row = json.loads(line)
            print("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, *, task: bool = True):
        sp.add_argument("--profile", default="default", help="abc_rl.fast profile")
        sp.add_argument("--label", default="", help="free text stored in every row")
        sp.add_argument("--seed", type=int, default=0)
        if task:
            sp.add_argument("--task", default="inhand_transfer_item_to_other_side")

    sp = sub.add_parser("tasks", help="per-task worker for each task")
    common(sp, task=False)
    sp.add_argument("--tasks", default="", help=f"comma list (default: {len(TASKS)} survey tasks)")
    sp.add_argument("--cycles", type=int, default=5, help="extra construct/close cycles")
    sp.add_argument("--renders", type=int, default=10)
    sp.add_argument("--timeout-s", type=float, default=1200)
    sp.add_argument("--out")
    sp.set_defaults(fn=cmd_tasks)

    sp = sub.add_parser("scaling", help="N concurrent processes stepping physics")
    common(sp)
    sp.add_argument("--procs", default="1,2,4,8,16")
    sp.add_argument("--seconds", type=float, default=30.0)
    sp.add_argument("--eval", action="store_true", help="evaluate every control step")
    sp.add_argument("--out")
    sp.set_defaults(fn=cmd_scaling)

    sp = sub.add_parser("episode", help="full scripted episodes through AbcCodeEnv")
    common(sp, task=False)
    sp.set_defaults(seed=5)
    sp.add_argument("--policy", default="scripted:handover")
    sp.add_argument("--episode-task", default="handover")
    sp.add_argument("--configs", default="default,training,training_lean")
    sp.add_argument("--repeats", type=int, default=1)
    sp.add_argument("--parallel", type=int, default=1, help="concurrent worker processes")
    sp.add_argument("--episodes", type=int, default=1, help="episodes per worker process")
    sp.add_argument("--lp-threads", default="", help="LP_NUM_THREADS for llvmpipe, or 'auto'")
    sp.add_argument("--timeout-s", type=float, default=1800)
    sp.add_argument("--out")
    sp.set_defaults(fn=cmd_episode)

    sp = sub.add_parser("table", help="markdown table from JSON lines")
    sp.add_argument("files", nargs="+")
    sp.add_argument(
        "--columns",
        default="task,construct_first_s,peak_mb,steps_per_s,steps_per_s_eval_probe_video,render_top_640_rgb_ms",
    )
    sp.set_defaults(fn=cmd_table)

    for name, fn in (("_task", worker_task), ("_spin", worker_spin), ("_episode", worker_episode)):
        sp = sub.add_parser(name)
        common(sp)
        sp.add_argument("--cycles", type=int, default=5)
        sp.add_argument("--renders", type=int, default=10)
        sp.add_argument("--seconds", type=float, default=30.0)
        sp.add_argument("--eval", action="store_true")
        sp.add_argument("--policy", default="scripted:handover")
        sp.add_argument("--episode-task", default="handover")
        sp.add_argument("--env-config", default="{}")
        sp.add_argument("--episodes", type=int, default=1)
        sp.set_defaults(fn=lambda a, fn=fn: print(json.dumps(fn(a)), flush=True))

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
