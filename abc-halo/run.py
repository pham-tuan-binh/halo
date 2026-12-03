#!/usr/bin/env python
"""abc-halo task runner: one target per pipeline stage, each writing ``run.json`` beside its outputs.

    python abc-halo/run.py setup --assets --halo-cpu      # uv workspace, CPU Halo venv, ABC + assets, GL check
    python abc-halo/run.py smoke                          # the whole chain in miniature on CPU, ~2 min
    python abc-halo/run.py data --profile full            # one stage of a profile
    python abc-halo/run.py all --profile smoke-gpu        # every stage of a profile in order, then report
    python abc-halo/run.py eval --profile full --set eval.seeds=[0]
    python abc-halo/run.py judged-eval --model Qwen/Qwen3.5-9B --seed 0   # the manifest's eval command

Stages: setup, data, reset-states, teacher-data, sft, grpo, eval, report. Profiles are
``abc-halo/pipeline/profiles/<name>.toml``. Outputs go to ``--out`` (default
``$ABC_OUT`` or ``~/abc-runs/<profile>``), never inside the repository. Standard library
only; Python >= 3.11.
"""

from __future__ import annotations

import sys

if sys.version_info < (3, 11):  # noqa: UP036  the host python may be older than the workspace's
    raise SystemExit(
        "abc-halo/run.py needs Python >= 3.11 (tomllib); "
        "with uv: uv run --no-project --python 3.12 python abc-halo/run.py ..."
    )

import argparse  # noqa: E402
import os  # noqa: E402
import tomllib  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import stages  # noqa: E402
from pipeline.record import REPO_ROOT, RunRecord  # noqa: E402

PROFILES = Path(__file__).resolve().parent / "pipeline" / "profiles"


def load_profile(name: str) -> dict[str, Any]:
    path = PROFILES / f"{name}.toml"
    if not path.exists():
        known = sorted(p.stem for p in PROFILES.glob("*.toml"))
        raise SystemExit(f"Unknown profile {name!r}; known: {known}")
    return tomllib.loads(path.read_text())


def apply_sets(profile: dict[str, Any], sets: list[str]) -> None:
    """``section.key=value`` overrides; the value is read as TOML (``[0,1]``, ``true``, ``"x"``), else a string."""
    for item in sets:
        key, _, raw = item.partition("=")
        if "." not in key or not raw:
            raise SystemExit(f"Expected --set section.key=value, got {item!r}")
        section, field = key.split(".", 1)
        try:
            value = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            value = raw
        profile.setdefault(section, {})[field] = value


def resolve_out(out: str | None, profile_name: str) -> Path:
    path = (
        Path(out or os.environ.get("ABC_OUT") or f"~/abc-runs/{profile_name}")
        .expanduser()
        .resolve()
    )
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        raise SystemExit(
            f"--out {path} is inside the repository {REPO_ROOT}; write outputs outside it"
        )
    return path


def run_stage(name: str, profile: dict[str, Any], out_root: Path, **kwargs: Any) -> int:
    """Run one stage under a run record; returns 0, 1 (failed) or 3 (not defined yet)."""
    ctx = stages.Context(profile=profile, out_root=out_root, stage=name)
    model = profile.get("model") or None
    section = ctx.section
    seeds = section.get("seeds") if isinstance(section.get("seeds"), list) else None
    ctx.record = RunRecord(
        name,
        ctx.out,
        config={
            "profile": profile.get("name"),
            "stage": section,
            "sdk_profile": profile.get("sdk_profile"),
        },
        pythons={"sim": stages.sim_python(), "halo": stages.halo_python()},
        abc_root=stages.abc_root(),
        model=model,
        seeds=seeds,
    )
    ctx.record.write()
    func = stages.stage_setup if name == "setup" else stages.STAGES[name]
    try:
        func(ctx, **kwargs)
    except stages.StageUndefined as exc:
        ctx.record.note(str(exc))
        ctx.record.finish(3)
        print(f"stage={name} status=undefined {exc}", flush=True)
        return 3
    except (stages.StageFailed, OSError, KeyError) as exc:
        ctx.record.note(f"{type(exc).__name__}: {exc}")
        ctx.record.finish(1)
        print(
            f"stage={name} status=failed {type(exc).__name__}: {exc}", file=sys.stderr, flush=True
        )
        return 1
    ctx.record.finish(0)
    print(f"stage={name} status=ok out={ctx.out}", flush=True)
    return 0


def run_chain(profile: dict[str, Any], out_root: Path, start: str | None, stop: str | None) -> int:
    chain = list(stages.CHAIN)
    first = chain.index(start) if start else 0
    last = chain.index(stop) if stop else len(chain) - 1
    status = 0
    for name in chain[first : last + 1]:
        if name == "report":
            break
        status = run_stage(name, profile, out_root)
        if status:
            break
    run_stage("report", profile, out_root)
    return status


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="target", required=True)

    def common(sp: argparse.ArgumentParser, default_profile: str) -> None:
        sp.add_argument("--profile", default=default_profile, help="pipeline/profiles/<name>.toml")
        sp.add_argument(
            "--out", default=None, help="Output root (default $ABC_OUT or ~/abc-runs/<profile>)."
        )
        sp.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")

    s = sub.add_parser(
        "setup", help="uv workspace, ABC source (+ assets), optional CPU Halo venv, GL check"
    )
    common(s, "smoke")
    s.add_argument("--assets", action="store_true", help="Download ABC's sim assets (~0.5 GB).")
    s.add_argument(
        "--halo-cpu", action="store_true", help="Build abc-halo/.venv-halo (CPU torch + Halo)."
    )
    s.add_argument(
        "--no-sync", action="store_true", help="Skip uv sync (e.g. inside the Halo image)."
    )
    for name in stages.STAGES:
        common(
            sub.add_parser(name, help=(stages.STAGES[name].__doc__ or "").split("\n")[0]), "full"
        )
    a = sub.add_parser("all", help="Every stage of a profile in order, then report")
    common(a, "full")
    a.add_argument("--from", dest="start", choices=stages.CHAIN, default=None)
    a.add_argument("--to", dest="stop", choices=stages.CHAIN, default=None)
    common(
        sub.add_parser("smoke", help="all --profile smoke (CPU, fake backend, stub server)"),
        "smoke",
    )
    common(sub.add_parser("smoke-gpu", help="all --profile smoke-gpu (one small GPU)"), "smoke-gpu")
    j = sub.add_parser(
        "judged-eval", help="The manifest's one eval command (pipeline/judged_eval.py)"
    )
    j.add_argument("rest", nargs=argparse.REMAINDER)

    args = p.parse_args()
    if args.target == "judged-eval":
        from pipeline import judged_eval  # noqa: PLC0415  only this target needs it

        raise SystemExit(judged_eval.main(args.rest))
    profile = load_profile(args.profile)
    apply_sets(profile, args.set)
    out_root = resolve_out(args.out, profile.get("name", args.profile))
    print(f"target={args.target} profile={args.profile} out={out_root}", flush=True)
    if args.target == "setup":
        status = run_stage(
            "setup",
            profile,
            out_root,
            assets=args.assets,
            halo_cpu=args.halo_cpu,
            sync=not args.no_sync,
        )
    elif args.target in ("all", "smoke", "smoke-gpu"):
        start = getattr(args, "start", None)
        stop = getattr(args, "stop", None)
        status = run_chain(profile, out_root, start, stop)
    else:
        status = run_stage(args.target, profile, out_root)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
