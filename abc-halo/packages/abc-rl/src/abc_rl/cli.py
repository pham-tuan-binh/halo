"""Command line entry point ``abc-rl``: run, batch, replay, rerun, summarize."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

from abc_harness.contract import EpisodeLimits, SessionLimits

from .env import AbcCodeEnv, EnvConfig
from .runner import (
    aggregate,
    format_table,
    make_policy,
    parse_seeds,
    policy_import_errors,
    register_policy,
    registered_policies,
    run_batch,
    run_episode,
)
from .tasks import TASKS, get_task
from .trace import load_episode, new_run_id

_GOLD = {"handover": "scripted:handover", "bottle_placement": "scripted:bottle_place"}
# Seeds the gold controller attempts. Handover seeds 0-4 hold cans and a cheese grater
# lost at spawn, which scripted:handover declines, so gold and no-op would both score 0.
_VALIDATE_SEEDS = {"handover": "5,7,8,11,12", "bottle_placement": "0-2"}
_TASK_HELP = f"task name, one of {sorted(TASKS)}"


def _parse_value(v: str) -> Any:
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def _parse_kv(items: list[str] | None, flag: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"Expected {flag} key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = _parse_value(v)
    return out


def _parse_size(s: str) -> tuple[int, int]:
    try:
        h, w = s.lower().split("x")
        return int(h), int(w)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Expected HxW like 480x640, got {s!r}") from None


def _seeds(s: str) -> str:
    try:
        parse_seeds(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return s


def _task(s: str) -> str:
    try:
        return get_task(s).name
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _run_dir(s: str) -> Path:
    if not (Path(s) / "episode.json").is_file():
        raise argparse.ArgumentTypeError(f"Expected a run directory with episode.json, got {s!r}")
    return Path(s)


class ReplayCellsPolicy:
    """Re-issue the cells recorded in an ``episode.json`` trace, in order."""

    def __init__(self, cells: list[str], name: str = "replay") -> None:
        self.cells = list(cells)
        self.name = name
        self._i = 0

    def reset(self, observation: Any) -> None:
        self._i = 0

    def act(self, observation: Any) -> str | None:
        if self._i >= len(self.cells):
            return None
        self._i += 1
        return self.cells[self._i - 1]


def _replay_factory(spec_rest: str = "", **_: Any) -> ReplayCellsPolicy:
    doc = load_episode(spec_rest)
    # Empty and rejected cells consumed a turn too, so they are replayed as recorded.
    cells = [t["input_cell"] for t in doc.get("turns", []) if t.get("input_cell") is not None]
    return ReplayCellsPolicy(cells, name=f"replay:{spec_rest}")


def _cells_factory(spec_rest: str = "", **_: Any) -> ReplayCellsPolicy:
    text = Path(spec_rest).read_text()
    cells = [c.strip("\n") for c in re.split(r"^# %%.*$", text, flags=re.M)]
    return ReplayCellsPolicy([c for c in cells if c.strip()], name=f"cells:{Path(spec_rest).name}")


register_policy("replay", _replay_factory, prefix=True)
register_policy("cells", _cells_factory, prefix=True)


# --------------------------------------------------------------------------- #
def _add_env_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--fake", action="store_true", help="kinematic fake backend, no simulator")
    p.add_argument(
        "--sandbox",
        default="subprocess",
        choices=["subprocess", "inprocess"],
        help="cell interpreter; inprocess is not isolated, for tests",
    )
    p.add_argument("--depth", action="store_true", help="allow robot.look(camera, depth=True)")
    p.add_argument("--image-size", default="480x640", type=_parse_size, help="camera images, HxW")
    p.add_argument(
        "--auto-views", default="top", help="comma-separated cameras shown after every cell"
    )
    p.add_argument("--no-video", action="store_true", help="skip the third-person video")
    p.add_argument(
        "--video-size", default="360x480", type=_parse_size, help="third-person video, HxW"
    )
    p.add_argument(
        "--settle-s",
        type=float,
        default=0.5,
        help="uncharged settle before the settled score at episode end",
    )
    p.add_argument("--max-turns", type=int, help="turn budget (default: the task's)")
    p.add_argument(
        "--max-physics-steps", type=int, help="physics step budget (default: the task's)"
    )
    p.add_argument("--cell-timeout-s", type=float, help="interpreter compute limit per cell")
    p.add_argument("--option", action="append", help="reset option key=value (bottle_count=2)")
    p.add_argument(
        "--policy-arg", action="append", help="policy factory kwarg key=value (JSON values)"
    )
    p.add_argument("--bridge-dir", help="shorthand for --policy-arg bridge_dir=<dir>")


def _env_config(a: argparse.Namespace) -> EnvConfig:
    return EnvConfig(
        image_size=a.image_size,
        enable_depth=a.depth,
        auto_views=tuple(v for v in a.auto_views.split(",") if v),
        sandbox=a.sandbox,
        record_video=not a.no_video,
        video_size=a.video_size,
        settle_s=a.settle_s,
        backend="fake" if a.fake else "abc",
    )


def _make_policy(spec: str, **kwargs: Any) -> Any:
    try:
        return make_policy(spec, **kwargs)
    except ValueError as e:
        raise SystemExit(f"abc-rl: {e}") from None


def _limits(a: argparse.Namespace, task: str) -> EpisodeLimits:
    d = get_task(task).default_limits
    session = d.session
    if a.cell_timeout_s is not None:
        session = SessionLimits(**{**session.to_dict(), "cell_compute_timeout_s": a.cell_timeout_s})
    return EpisodeLimits(
        max_turns=a.max_turns if a.max_turns is not None else d.max_turns,
        max_physics_steps=(
            a.max_physics_steps if a.max_physics_steps is not None else d.max_physics_steps
        ),
        session=session,
    )


def _policy_kwargs(a: argparse.Namespace) -> dict[str, Any]:
    kw = _parse_kv(a.policy_arg, "--policy-arg")
    if a.bridge_dir:
        kw["bridge_dir"] = a.bridge_dir
    return kw


def _print_summary(d: dict[str, Any]) -> None:
    keys = (
        "terminal_reason",
        "success",
        "native_reward",
        "settled_reward",
        "ever_success",
        "handover_verdict",
        "turns",
        "physics_steps",
        "wall_time_s",
        "run_dir",
    )
    print(
        " ".join(
            f"{k}={d.get(k)!r}" if isinstance(d.get(k), str) else f"{k}={d.get(k)}" for k in keys
        )
    )


def cmd_run(a: argparse.Namespace) -> int:
    """Run one episode and write its replay; exit 2 on infrastructure failure."""
    from .replay import write_replay

    policy = _make_policy(a.policy, **_policy_kwargs(a))
    out = Path(a.out) if a.out else Path(a.runs_root) / new_run_id(a.task, a.seed, a.policy)
    env = AbcCodeEnv(_env_config(a))
    s = run_episode(
        env,
        policy,
        a.task,
        a.seed,
        _limits(a, a.task),
        out,
        options=_parse_kv(a.option, "--option"),
        policy_spec=a.policy,
    )
    if (out / "episode.json").exists():
        write_replay(out)
    _print_summary(s.to_dict())
    print(f"replay={out / 'replay.html'}")
    return 0 if not s.infrastructure_failure else 2


def cmd_batch(a: argparse.Namespace) -> int:
    """Run seeds in sequence; write replays, ``summary.json`` and ``index.html``."""
    from .replay import write_index, write_replay

    _make_policy(a.policy, **_policy_kwargs(a))  # fail before the first seed on a bad spec
    res = run_batch(
        a.policy,
        a.task,
        a.seeds,
        config=_env_config(a),
        limits=_limits(a, a.task),
        out_root=a.runs_root,
        options=_parse_kv(a.option, "--option"),
        policy_kwargs=_policy_kwargs(a),
        batch_id=a.batch_id,
    )
    dirs = [Path(e["run_dir"]) for e in res["episodes"] if e.get("run_dir")]
    for d in dirs:
        if (d / "episode.json").exists():
            write_replay(d)
    root = Path(a.runs_root) / res["batch_id"]
    write_index([d for d in dirs if (d / "episode.json").exists()], root / "index.html")
    print(format_table(res["episodes"]))
    print(" ".join(f"{k}={v}" for k, v in res["aggregate"].items()))
    print(f"summary={root / 'summary.json'} index={root / 'index.html'}")
    return 0


def cmd_replay(a: argparse.Namespace) -> int:
    """Rewrite ``replay.html`` for each run directory, optionally an index page."""
    from .replay import write_index, write_replay

    for d in a.run_dirs:
        p = write_replay(d, inline=a.inline)
        print(f"replay={p}")
    if a.index:
        print(f"index={write_index(a.run_dirs, a.index, inline=a.inline)}")
    return 0


def _turn_signature(t: dict[str, Any]) -> dict[str, Any]:
    cell = t.get("cell") or {}
    return {
        "cell_status": cell.get("status"),
        "physics_steps": t.get("physics_steps"),
        "reward": None if t.get("reward") is None else round(float(t["reward"]), 4),
        "motions": [m.get("status") for m in cell.get("motions") or []],
        "stdout": cell.get("stdout"),
    }


def cmd_rerun(a: argparse.Namespace) -> int:
    """Re-execute recorded cells and compare outcome and per-turn signatures."""
    from .replay import write_replay

    src = a.run_dir
    doc = load_episode(src)
    cfg = _recorded_env_config(doc.get("env_config") or {})
    cfg = dataclasses.replace(
        cfg,
        sandbox=a.sandbox or cfg.sandbox,
        record_video=cfg.record_video and not a.no_video,
        backend="fake" if a.fake else cfg.backend,
    )
    lim = doc.get("limits") or {}
    limits = EpisodeLimits(
        max_turns=int(lim.get("max_turns", 12)),
        max_physics_steps=int(lim.get("max_physics_steps", 60_000)),
        session=SessionLimits(**(lim.get("session") or {})),
    )
    out = Path(a.out) if a.out else src / "rerun" / new_run_id()
    policy = make_policy(f"replay:{src}")
    s = run_episode(
        AbcCodeEnv(cfg),
        policy,
        doc["task"],
        int(doc["seed"]),
        limits,
        out,
        options=doc.get("options") or None,
        policy_spec=f"replay:{src.name}",
    )
    new = load_episode(out)
    write_replay(out)
    old_s, new_s = doc.get("summary") or {}, new.get("summary") or {}
    diffs: list[str] = []
    for k in (
        "terminal_reason",
        "success",
        "ever_success",
        "handover_verdict",
        "turns",
        "physics_steps",
    ):
        if old_s.get(k) != new_s.get(k):
            diffs.append(f"{k}: {old_s.get(k)!r} -> {new_s.get(k)!r}")
    if abs(float(old_s.get("native_reward") or 0) - float(new_s.get("native_reward") or 0)) > a.tol:
        diffs.append(f"native_reward: {old_s.get('native_reward')} -> {new_s.get('native_reward')}")
    for to, tn in zip(doc.get("turns", []), new.get("turns", []), strict=False):
        so, sn = _turn_signature(to), _turn_signature(tn)
        for k in so:
            if so[k] != sn[k] and not (k == "reward" and abs((so[k] or 0) - (sn[k] or 0)) <= a.tol):
                diffs.append(f"turn {to.get('turn')} {k}: {so[k]!r} -> {sn[k]!r}")
    report = {
        "source": str(src),
        "rerun": str(out),
        "reproduced": not diffs,
        "diffs": diffs,
        "summary": s.to_dict(),
    }
    (out / "rerun_report.json").write_text(json.dumps(report, indent=1))
    print(f"reproduced={not diffs} n_diffs={len(diffs)} rerun_dir={out}")
    for d in diffs[:50]:
        print(f"diff {d}")
    return 0 if not diffs else 1


def _recorded_env_config(recorded: dict[str, Any]) -> EnvConfig:
    """``EnvConfig`` from ``episode.json``; factories are not serializable and stay default."""
    kw: dict[str, Any] = {}
    for f in dataclasses.fields(EnvConfig):
        if f.name in recorded and not f.name.endswith("_factory"):
            v = recorded[f.name]
            kw[f.name] = tuple(v) if isinstance(v, list) else v
    return EnvConfig(**kw)


def cmd_validate(a: argparse.Namespace) -> int:
    """Gold-versus-no-op check: the gold policy must beat a policy that does nothing."""
    cfg = _env_config(a)
    _make_policy(a.gold, **_policy_kwargs(a))
    root = Path(a.runs_root) / (a.batch_id or new_run_id(a.task, None, "validate"))
    root.mkdir(parents=True, exist_ok=True)
    rows = {}
    for label, spec in (("gold", a.gold), ("noop", "noop")):
        res = run_batch(
            spec,
            a.task,
            a.seeds,
            config=cfg,
            limits=_limits(a, a.task),
            out_root=root,
            options=_parse_kv(a.option, "--option"),
            policy_kwargs=_policy_kwargs(a) if label == "gold" else None,
            batch_id=label,
        )
        rows[label] = res["aggregate"]
        print(
            f"validate policy={spec} " + " ".join(f"{k}={v}" for k, v in res["aggregate"].items())
        )
    gold_reward = rows["gold"]["mean_native_reward"] or 0.0
    noop_reward = rows["noop"]["mean_native_reward"] or 0.0
    ok = gold_reward > noop_reward + a.margin
    record = {
        "task": a.task,
        "seeds": parse_seeds(a.seeds),
        "gold": a.gold,
        "margin": a.margin,
        "passed": ok,
        "gold_mean_native_reward": gold_reward,
        "noop_mean_native_reward": noop_reward,
        "aggregate": rows,
    }
    (root / "validate.json").write_text(json.dumps(record, indent=1))
    print(f"validate passed={ok} gold_reward={gold_reward} noop_reward={noop_reward}")
    print(f"validate_record={root / 'validate.json'}")
    return 0 if ok else 1


def cmd_summarize(a: argparse.Namespace) -> int:
    """Print a table and aggregate over every ``episode.json`` under a directory."""
    from .replay import write_index

    root = Path(a.runs_dir)
    rows, dirs = [], []
    for p in sorted(root.rglob("episode.json")):
        if "rerun" in p.parent.parts[len(root.parts) :]:
            continue
        doc = load_episode(p.parent)
        s = doc.get("summary")
        if s:
            rows.append(s)
            dirs.append(p.parent)
    print(format_table(rows))
    agg = aggregate(rows)
    print(" ".join(f"{k}={v}" for k, v in agg.items()))
    if a.json:
        Path(a.json).write_text(json.dumps({"aggregate": agg, "episodes": rows}, indent=1))
    if a.index:
        print(f"index={write_index(dirs, a.index)}")
    return 0


def cmd_policies(a: argparse.Namespace) -> int:
    """List policy specs; namespaces that fail to import go to stderr."""
    print("\n".join(registered_policies()))
    for ns, err in policy_import_errors().items():
        print(f"{ns}:* unavailable: {err}", file=sys.stderr)
    return 0


class _DefaultsHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Append ``(default: X)`` only when there is a default and the help does not state one."""

    def _get_help_string(self, action: argparse.Action) -> str:
        text = action.help or ""
        # Identity checks: ``0 in (None, False)`` is true and would hide "--seed (default: 0)".
        if "default" in text or any(action.default is v for v in (None, False, argparse.SUPPRESS)):
            return text
        return super()._get_help_string(action)


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for every ``abc-rl`` subcommand."""
    ap = argparse.ArgumentParser(
        prog="abc-rl", description="Run, record, replay and score ABC code-as-policy episodes."
    )
    ap.add_argument("-v", "--verbose", action="store_true", help="log at INFO level")
    sub = ap.add_subparsers(dest="cmd", required=True)
    fmt = _DefaultsHelpFormatter

    p = sub.add_parser(
        "run", help="run one episode; write its trace and replay", formatter_class=fmt
    )
    p.add_argument("--task", required=True, type=_task, help=_TASK_HELP)
    p.add_argument("--policy", required=True, help="policy spec; list them with abc-rl policies")
    p.add_argument("--seed", type=int, default=0, help="scene seed")
    p.add_argument("--out", help="run directory (default: <runs-root>/<run_id>)")
    p.add_argument("--runs-root", default="runs", help="parent of generated run directories")
    _add_env_args(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser(
        "batch",
        help="run seeds in sequence; write summary.json and index.html",
        formatter_class=fmt,
    )
    p.add_argument("--task", required=True, type=_task, help=_TASK_HELP)
    p.add_argument("--policy", required=True, help="policy spec; list them with abc-rl policies")
    p.add_argument("--seeds", default="0-4", type=_seeds, help="0-9 or 0,3,5 (inclusive)")
    p.add_argument("--runs-root", default="runs", help="parent of the batch directory")
    p.add_argument("--batch-id", help="batch directory name (default: generated)")
    _add_env_args(p)
    p.set_defaults(fn=cmd_batch)

    p = sub.add_parser("replay", help="write replay.html for run directories", formatter_class=fmt)
    p.add_argument("run_dirs", nargs="+", type=_run_dir, help="directories with episode.json")
    p.add_argument("--inline", action="store_true", help="embed images and video as data URIs")
    p.add_argument("--index", help="also write a list and compare page to this path")
    p.set_defaults(fn=cmd_replay)

    p = sub.add_parser(
        "rerun",
        help="re-execute the recorded cells; exit 0 when the outcome reproduces",
        formatter_class=fmt,
    )
    p.add_argument("run_dir", type=_run_dir, help="directory with episode.json")
    p.add_argument("--out", help="rerun directory (default: <run_dir>/rerun/<run_id>)")
    p.add_argument("--fake", action="store_true", help="force the kinematic fake backend")
    p.add_argument(
        "--sandbox", choices=["subprocess", "inprocess"], help="override the recorded sandbox"
    )
    p.add_argument("--no-video", action="store_true", help="skip the third-person video")
    p.add_argument("--tol", type=float, default=1e-4, help="native reward tolerance")
    p.set_defaults(fn=cmd_rerun)

    p = sub.add_parser(
        "summarize",
        help="table and aggregate over every episode.json under a directory",
        formatter_class=fmt,
    )
    p.add_argument("runs_dir", help="searched recursively; rerun directories are skipped")
    p.add_argument("--json", help="also write the table and aggregate to this JSON file")
    p.add_argument("--index", help="also write a list and compare page to this path")
    p.set_defaults(fn=cmd_summarize)

    p = sub.add_parser(
        "validate",
        help="gold policy versus no-op on the same seeds; exit 0 when gold wins",
        formatter_class=fmt,
    )
    p.add_argument("--task", required=True, type=_task, help=_TASK_HELP)
    p.add_argument(
        "--gold",
        default=None,
        help=f"gold policy spec (default: {', '.join(f'{k}={v}' for k, v in _GOLD.items())})",
    )
    p.add_argument(
        "--seeds",
        default=None,
        type=_seeds,
        help="0-9 or 0,3,5 (inclusive); default: "
        + ", ".join(f"{k}={v}" for k, v in _VALIDATE_SEEDS.items()),
    )
    p.add_argument("--runs-root", default="runs", help="parent of the validation directory")
    p.add_argument(
        "--batch-id", help="validation directory name (default: generated); holds gold/ and noop/"
    )
    p.add_argument("--margin", type=float, default=0.1, help="required mean reward gap")
    _add_env_args(p)
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("policies", help="list registered policy specs")
    p.set_defaults(fn=cmd_policies)
    return ap


def main(argv: list[str] | None = None) -> int:
    """Console entry point; returns the process exit code."""
    a = build_parser().parse_args(argv)
    if a.cmd == "validate":
        a.gold = a.gold or _GOLD[a.task]
        a.seeds = a.seeds or _VALIDATE_SEEDS[a.task]
    logging.basicConfig(
        level=logging.INFO if a.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
