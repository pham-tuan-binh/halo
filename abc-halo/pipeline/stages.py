"""The pipeline's stages: each wraps an existing script, with explicit inputs, outputs and a run record.

A stage reads its section of a profile (``pipeline/profiles/<name>.toml``), writes
under ``<out>/<stage>/`` and leaves ``run.json`` there. Scripts run as subprocesses
through one of two interpreters:

- the simulator interpreter (``ABC_PY``; default ``abc-halo/.venv/bin/python`` when it
  exists, else this one): ``make_dataset.py``, ``make_reset_states.py``, teacher
  ``generate``/``check``;
- the Halo interpreter (``HALO_PY``; default ``abc-halo/.venv-halo/bin/python`` when it
  exists, else this one): ``eval_abc.py``, config checks, teacher ``rows``, training.

Inside the Halo image both are ``python``. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pipeline import report as report_mod
from pipeline.fetch_abc import ABC_COMMIT, default_root
from pipeline.record import ABC_HALO, REPO_ROOT, RunRecord
from pipeline.sharded import score_sharded

#: Row fields eval passes into the environment (``eval_abc.sh``'s list).
EVAL_CONTEXT_FIELDS = ("task", "seed", "perturbation", "sdk_profile", "max_physics_steps")


class StageUndefined(RuntimeError):
    """The profile names no recipe for this stage yet."""


class StageFailed(RuntimeError):
    """A command of the stage exited non-zero."""


def _interpreter(env_name: str, venv: str) -> str:
    if os.environ.get(env_name):
        return os.environ[env_name]
    candidate = ABC_HALO / venv / "bin" / "python"
    return str(candidate) if candidate.exists() else sys.executable


def sim_python() -> str:
    return _interpreter("ABC_PY", ".venv")


def halo_python() -> str:
    return _interpreter("HALO_PY", ".venv-halo")


def abc_root() -> Path:
    """The ABC checkout: ``ABC_ROOT``, else ``abc-halo/.abc`` when present, else the fetch default."""
    if os.environ.get("ABC_ROOT"):
        return Path(os.environ["ABC_ROOT"]).expanduser()
    legacy = ABC_HALO / ".abc"
    return legacy if legacy.exists() else default_root()


def assets_present(root: Path) -> bool:
    """Whether the YAM arm meshes (every scene loads them) are unpacked under ``root``."""
    marker = root / "abc_sim" / "models" / "assets" / ".abc_sim_asset_packages"
    return marker.is_dir() and any(marker.iterdir())


@dataclass
class Context:
    """One stage invocation: profile, output root and the record being written."""

    profile: dict[str, Any]
    out_root: Path
    stage: str
    overrides: dict[str, Any] = field(default_factory=dict)
    record: RunRecord | None = None

    @property
    def section(self) -> dict[str, Any]:
        key = self.stage.replace("-", "_")
        merged = dict(self.profile.get(key, {}))
        merged.update(self.overrides)
        return merged

    @property
    def out(self) -> Path:
        return self.out_root / self.stage

    def path(self, stage: str) -> Path:
        return self.out_root / stage

    def run(
        self,
        argv: list[str],
        *,
        log_name: str,
        env: dict[str, str] | None = None,
        check: bool = True,
    ) -> int:
        """Run one command from the repository root, log to ``<out>/logs/<log_name>.log``."""
        logs = self.out / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log = logs / f"{log_name}.log"
        full_env = {**os.environ, **(env or {})}
        print(f"stage={self.stage} run={log_name} log={log}", flush=True)
        t0 = time.monotonic()
        with open(log, "w") as f:
            f.write(f"$ {' '.join(argv)}\n")
            f.flush()
            proc = subprocess.run(
                argv, cwd=REPO_ROOT, env=full_env, stdout=f, stderr=subprocess.STDOUT
            )
        wall = time.monotonic() - t0
        assert self.record is not None
        self.record.add_command(argv, returncode=proc.returncode, wall_s=wall, log=log)
        print(
            f"stage={self.stage} run={log_name} rc={proc.returncode} wall_s={wall:.1f}", flush=True
        )
        if check and proc.returncode != 0:
            tail = log.read_text().splitlines()[-25:]
            raise StageFailed(
                f"{log_name} exited {proc.returncode}; last lines of {log}:\n" + "\n".join(tail)
            )
        return proc.returncode


def _sim_env(ctx: Context) -> dict[str, str]:
    """ABC_ROOT plus a GL backend chosen the way ``abc_halo.runtime`` chooses it."""
    # One llvmpipe thread per simulator: stages run many simulators side by side, and Mesa's default
    # of one render thread per core oversubscribes the host (the training containers set the same).
    env = {"ABC_ROOT": str(abc_root()), "LP_NUM_THREADS": os.environ.get("LP_NUM_THREADS", "1")}
    if not os.environ.get("MUJOCO_GL"):
        probe = subprocess.run(
            [sim_python(), "-c", "from abc_halo.runtime import select_gl_backend as s; print(s())"],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        gl = probe.stdout.strip() or "disable"
        env["MUJOCO_GL"] = gl
        if gl in ("egl", "osmesa"):
            env["PYOPENGL_PLATFORM"] = gl
    return env


def _require_assets(ctx: Context) -> bool:
    """True when the simulator can run; False (with a note) for an ``if_assets`` stage without them."""
    root = abc_root()
    if assets_present(root):
        return True
    if ctx.section.get("if_assets"):
        assert ctx.record is not None
        ctx.record.note(
            f"skipped: no ABC assets under {root} (python abc-halo/run.py setup --assets)"
        )
        print(f"stage={ctx.stage} skipped reason=no_assets abc_root={root}", flush=True)
        return False
    raise StageFailed(
        f"ABC assets missing under {root}: run `python abc-halo/run.py setup --assets`"
    )


# --------------------------------------------------------------------------- stages


def stage_setup(ctx: Context, *, assets: bool, halo_cpu: bool, sync: bool) -> None:
    """uv workspace, optional CPU Halo venv, optional ABC download, then the GL check."""
    uv = shutil.which("uv")
    if sync:
        if uv is None:
            raise StageFailed(
                "uv not found: install it (https://docs.astral.sh/uv/) or pass --no-sync"
            )
        ctx.run([uv, "sync", "--frozen", "--directory", str(ABC_HALO)], log_name="uv-sync")
    if halo_cpu:
        if uv is None:
            raise StageFailed("uv not found: needed to build the CPU Halo venv")
        venv = ABC_HALO / ".venv-halo"
        py = str(venv / "bin" / "python")
        if not venv.exists():
            ctx.run([uv, "venv", "--python", "3.12", str(venv)], log_name="halo-venv")
        ctx.run(
            [
                uv,
                "pip",
                "install",
                "--python",
                py,
                "torch==2.11.*",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
            ],
            log_name="halo-torch-cpu",
        )
        ctx.run(
            [
                uv,
                "pip",
                "install",
                "--python",
                py,
                "--no-deps",
                "-r",
                str(ABC_HALO / "pipeline" / "requirements-halo-cpu.txt"),
            ],
            log_name="halo-deps",
        )
        ctx.run(
            [
                uv,
                "pip",
                "install",
                "--python",
                py,
                "--no-deps",
                "-e",
                str(REPO_ROOT),
                "-e",
                str(ABC_HALO / "packages/abc-harness"),
                "-e",
                str(ABC_HALO / "packages/abc-rl"),
                "-e",
                str(ABC_HALO / "packages/abc-halo-env"),
            ],
            log_name="halo-editable",
        )
    root = abc_root()
    # The source is always needed (the environment checks for abc_sim even on the fake backend);
    # the ~0.5 GB of assets only for the real simulator.
    fetch = [sys.executable, str(ABC_HALO / "pipeline" / "fetch_abc.py"), "--root", str(root)]
    if not (root / "abc_sim" / "__init__.py").exists() or assets:
        ctx.run(fetch if assets else [*fetch, "--source-only"], log_name="fetch-abc")
    check = (
        "import json, sys\n"
        "from abc_halo.runtime import gl_available, select_gl_backend\n"
        "print(json.dumps({'mujoco_gl': select_gl_backend(), 'renders': gl_available()}))\n"
    )
    ctx.run([sim_python(), "-c", check], log_name="gl-check", env={"ABC_ROOT": str(root)})
    log = (ctx.out / "logs" / "gl-check.log").read_text().splitlines()[-1]
    gl = json.loads(log)
    halo_ok = (
        subprocess.run(
            [halo_python(), "-c", "import halo.environments.registry"], capture_output=True
        ).returncode
        == 0
    )
    status = {
        **gl,
        "abc_root": str(root),
        "abc_commit_pinned": ABC_COMMIT,
        "assets": assets_present(root),
        "sim_python": sim_python(),
        "halo_python": halo_python(),
        "halo_importable": halo_ok,
    }
    (ctx.out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print("setup " + " ".join(f"{k}={v}" for k, v in status.items()), flush=True)


def stage_data(ctx: Context) -> None:
    """Task rows (train / eval / heldout) from one generator seed: ``scripts/make_dataset.py``."""
    s = ctx.section
    out = ctx.out / "rows"
    argv = [
        sim_python(),
        str(ABC_HALO / "scripts/make_dataset.py"),
        "--out",
        str(out),
        "--generator-seed",
        str(s["generator_seed"]),
        "--train-rows",
        str(s["train_rows"]),
        "--eval-rows",
        str(s["eval_rows"]),
        "--heldout-rows",
        str(s["heldout_rows"]),
        "--sdk-profile",
        ctx.profile.get("sdk_profile", "minimal"),
    ]
    if s.get("splits"):
        argv += ["--splits", *s["splits"]]
    if s.get("rung_mix"):
        argv += ["--rung-mix", s["rung_mix"]]
    if s.get("sdk_profile_mix"):
        argv += ["--sdk-profile-mix", s["sdk_profile_mix"]]
    if ctx.profile.get("eval_sdk_profile"):
        argv += ["--eval-sdk-profile", ctx.profile["eval_sdk_profile"]]
    if s.get("screen"):
        if not assets_present(abc_root()):
            raise StageFailed("data.screen needs ABC assets: python abc-halo/run.py setup --assets")
        argv.append("--screen")
    ctx.run(argv, log_name="make-dataset", env=_sim_env(ctx))


def stage_reset_states(ctx: Context) -> None:
    """Diverse reset states and their rows: ``scripts/make_reset_states.py`` (owner: resets)."""
    if not _require_assets(ctx):
        return
    s = ctx.section
    argv = [
        sim_python(),
        str(ABC_HALO / "scripts/make_reset_states.py"),
        "--out",
        str(ctx.out / "states"),
        "--seeds",
        str(s["seeds"]),
        "--per-type",
        str(s["per_type"]),
        "--processes",
        str(s.get("processes", 1)),
        "--sdk-profile",
        s.get("sdk_profile", ctx.profile.get("sdk_profile", "minimal")),
        "--perturbation",
        s.get("perturbation", "mild"),
    ]
    if s.get("tasks"):
        argv += ["--tasks", *s["tasks"]]
    if s.get("types"):
        argv += ["--types", *s["types"]]
    ctx.run(argv, log_name="make-reset-states", env=_sim_env(ctx))


def stage_teacher_data(ctx: Context) -> None:
    """Teacher demonstrations, checks, SFT rows: ``scripts/make_teacher_dataset.py`` (owner: teacher)."""
    if not _require_assets(ctx):
        return
    s = ctx.section
    out = ctx.out / "teacher"
    script = str(ABC_HALO / "scripts/make_teacher_dataset.py")
    workers = int(s.get("workers", 1)) or max(1, (os.cpu_count() or 5) - 4)
    env = _sim_env(ctx)
    ctx.run(
        [
            sim_python(),
            script,
            "generate",
            "--out",
            str(out),
            "--episodes",
            str(s["episodes"]),
            "--workers",
            str(workers),
            "--generator-seed",
            str(s.get("generator_seed", 0)),
            "--interface",
            s.get("interface", "minimal"),
            *(["--unaided-share", str(s["unaided_share"])] if "unaided_share" in s else []),
            *(["--max-turns", str(s["max_turns"])] if "max_turns" in s else []),
        ],
        log_name="teacher-generate",
        env=env,
    )
    ctx.run([sim_python(), script, "report", "--out", str(out)], log_name="teacher-report", env=env)
    ctx.run(
        [
            sim_python(),
            script,
            "check",
            "--out",
            str(out),
            "--causal-sample",
            str(s.get("causal_sample", 1)),
            "--workers",
            str(workers),
        ],
        log_name="teacher-check",
        env=env,
    )
    rows = [halo_python(), script, "rows", "--out", str(out)]
    # The rollout contract the rows are rendered through (prompt, images, turns).
    rows_config = s.get("rows_config") or ctx.profile.get("grpo", {}).get("config")
    if rows_config:
        rows += ["--grpo-config", str(ABC_HALO / rows_config)]
    if "max_turns" in s:
        rows += ["--max-turns", str(s["max_turns"])]
    ctx.run(rows, log_name="teacher-rows", env=env)


def _with_dataset(ctx: Context, config: Path, dataset: Path) -> Path:
    """A copy of ``config`` whose ``dataset`` list is ``[dataset]``.

    Halo reads ``dataset`` only from the YAML (a list field takes no CLI override), and the
    pipeline's rows live outside the repository, so the stage trains from a rewritten copy
    kept beside its outputs. Comments and every other key stay as they are.
    """
    lines = config.read_text().splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("dataset:"))
    except StopIteration as exc:
        raise StageFailed(f"{config} has no top-level dataset: key to replace") from exc
    end = start + 1
    while end < len(lines) and lines[end].lstrip().startswith("- "):
        end += 1
    lines[start:end] = ["dataset:", f"- {dataset}"]
    ctx.out.mkdir(parents=True, exist_ok=True)
    copy = ctx.out / f"config-{config.name}"
    copy.write_text("\n".join(lines) + "\n")
    assert ctx.record is not None
    ctx.record.note(f"config {config.relative_to(REPO_ROOT)} with dataset -> {dataset}")
    return copy


def _training_stage(ctx: Context, check_script: str, train: Callable[[Path], None]) -> None:
    s = ctx.section
    mode = s.get("mode", "undefined")
    config = ABC_HALO / s["config"] if s.get("config") else None
    if mode == "undefined":
        raise StageUndefined(
            f"{ctx.stage}: not defined yet: see {config.relative_to(REPO_ROOT) if config else 'its config'}"
            f" (owner: {s.get('owner', 'unassigned')}); profile section [{ctx.stage.replace('-', '_')}]"
        )
    assert config is not None
    if s.get("dataset"):
        config = _with_dataset(ctx, config, ctx.out_root / s["dataset"])
    ctx.run([halo_python(), str(ABC_HALO / check_script), str(config)], log_name="config-check")
    if mode == "train":
        train(config)


def stage_sft(ctx: Context) -> None:
    """Warm start by LoRA SFT on teacher rows (Halo ``scripts/training/sft.py``; owner: teacher)."""

    def train(config: Path) -> None:
        ctx.run(
            [
                halo_python(),
                "scripts/training/sft.py",
                str(config),
                f"--output_dir={ctx.out / 'checkpoints'}",
                "--report_to=none",
            ],
            log_name="sft",
        )

    _training_stage(ctx, "infra/sft/check_sft_config.py", train)


def stage_grpo(ctx: Context) -> None:
    """Environmental GRPO (``train_abc_grpo.py``), trainer on GPU 0, vLLM on GPU 1 (owner: signal, lead)."""

    def train(config: Path) -> None:
        env = {
            "CUDA_VISIBLE_DEVICES": "0",
            "DIST_NCCL_TIMEOUT_MINUTES": "60",
            # Without these the OFI plugin loads and weight-transfer setup blocks (halo-gpu Q10).
            "NCCL_IB_DISABLE": "1",
            "NCCL_NET": "Socket",
            "NCCL_SOCKET_IFNAME": "^docker,veth",
            "NCCL_DEBUG": "WARN",
            **_sim_env(ctx),
        }
        ctx.run(
            [
                halo_python(),
                str(ABC_HALO / "train_abc_grpo.py"),
                str(config),
                f"--output_dir={ctx.out / 'checkpoints'}",
                "--report_to=none",
            ],
            log_name="grpo",
            env=env,
        )

    _training_stage(ctx, "scripts/check_config.py", train)


def _wait_ready(base_url: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=5):
                return
        except (urllib.error.URLError, OSError) as exc:
            if time.monotonic() > deadline:
                raise StageFailed(
                    f"no model server answers at {base_url} ({exc}); start one "
                    "(abc-halo/infra/sky/serve_vllm.sh) or set ABC_EVAL_BASE_URL"
                ) from exc
            time.sleep(2)


def _eval_items(ctx: Context, seed: int, split: str) -> Path:
    """Items of one split from generator seed ``seed``, the same for every model.

    One ``make_dataset.py`` call per split, so a seed reproduces a set drawn the same way
    elsewhere byte for byte (a call that also draws another split draws different rows).
    """
    s = ctx.section
    out = ctx.out / f"items-g{seed}-{split}"
    path = out / f"{split}.jsonl"
    if (out / "manifest.json").exists():
        return path
    argv = [
        sim_python(),
        str(ABC_HALO / "scripts/make_dataset.py"),
        "--out",
        str(out),
        "--splits",
        split,
        "--generator-seed",
        str(seed),
        f"--{split}-rows",
        str(s["rows"]),
        "--sdk-profile",
        ctx.profile.get("sdk_profile", "minimal"),
    ]
    if ctx.profile.get("eval_sdk_profile"):
        argv += ["--eval-sdk-profile", ctx.profile["eval_sdk_profile"]]
    if s.get("rung_mix"):
        argv += ["--rung-mix", s["rung_mix"]]
    if s.get("eval_perturbation"):
        argv += ["--eval-perturbation", s["eval_perturbation"]]
    if s.get("screen"):
        argv.append("--screen")
    ctx.run(argv, log_name=f"items-g{seed}-{split}", env=_sim_env(ctx))
    overrides = s.get("row_overrides") or {}
    if overrides:
        # Smoke only: the fake backend refuses perturbation presets, so its rows say "none".
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        path.write_text("".join(json.dumps({**r, **overrides}) + "\n" for r in rows))
        assert ctx.record is not None
        ctx.record.note(f"row overrides {overrides}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert ctx.record is not None
    ctx.record.note(f"items g{seed} {split}: sha256={digest}")
    return path


def same_items(res: Path, digest: str) -> bool:
    """Whether ``res`` was last scored on items with this sha256; records the digest either way."""
    stamp = res / "items.sha256"
    same = stamp.exists() and stamp.read_text().strip() == digest
    res.mkdir(parents=True, exist_ok=True)
    stamp.write_text(digest + "\n")
    return same


def _env_kwargs(s: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"observation": s.get("observation", "image")}
    for key in ("backend", "sandbox", "image_size"):
        if key in s:
            kwargs[key] = s[key]
    return kwargs


def stage_eval(ctx: Context, *, base_url: str | None = None) -> None:
    """Base vs tuned on eval and held-out items, one item draw per seed: ``eval_abc.py``."""
    s = ctx.section
    models: dict[str, str] = dict(s["models"])
    stub = None
    if s.get("server") == "stub":
        stub = subprocess.Popen(
            [
                sys.executable,
                str(ABC_HALO / "pipeline/stub_server.py"),
                "--port",
                "0",
                "--port-file",
                str(ctx.out / "stub.port"),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ctx.out.mkdir(parents=True, exist_ok=True)
        for _ in range(100):
            if (ctx.out / "stub.port").exists() and (ctx.out / "stub.port").read_text():
                break
            time.sleep(0.1)
        base_url = f"http://127.0.0.1:{(ctx.out / 'stub.port').read_text()}/v1"
    base_url = base_url or os.environ.get("ABC_EVAL_BASE_URL", "http://localhost:8000/v1")
    assert ctx.record is not None
    ctx.record.data["eval"] = {"base_url": base_url, "models": models}
    try:
        _wait_ready(base_url, 60)
        if "tuned" not in models:
            ctx.record.note("no tuned model in the profile: base model only")
        env = _sim_env(ctx)
        training_config = ABC_HALO / s["training_config"]
        for seed in s["seeds"]:
            for split in s["splits"]:
                dataset = _eval_items(ctx, seed, split)
                if not dataset.exists() or not dataset.read_text().strip():
                    ctx.record.note(f"seed {seed}: split {split} has no rows")
                    continue
                for role, model in models.items():
                    res = ctx.out / "results" / role / f"g{seed}" / split
                    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
                    if (res / "results.json").exists() and same_items(res, digest):
                        continue  # resumable: a finished cell on the same items is kept
                    res.mkdir(parents=True, exist_ok=True)

                    def argv(
                        rows: Path, results: Path, trajectories: Path, max_workers: int, model=model
                    ) -> list[str]:
                        return [
                            halo_python(),
                            str(ABC_HALO / "eval_abc.py"),
                            f"--training_config={training_config}",
                            "--env_type=abc_code",
                            f"--dataset={rows}",
                            "--context_fields",
                            *EVAL_CONTEXT_FIELDS,
                            "--group_by=task",
                            f"--base_url={base_url}",
                            f"--model={model}",
                            "--api_key=none",
                            "--num_examples=0",
                            "--num_samples=1",
                            f"--env_kwargs={json.dumps(_env_kwargs(s))}",
                            f"--max_workers={max_workers}",
                            f"--output_path={results}",
                            f"--save_trajectories={trajectories}",
                        ]

                    try:
                        score_sharded(
                            argv,
                            dataset,
                            res,
                            processes=int(s.get("processes", 1)),
                            workers=int(s.get("workers", 4)),
                            env=env,
                            record=ctx.record,
                            log_dir=ctx.out / "logs",
                            log_name=f"eval-{role}-g{seed}-{split}",
                        )
                    except RuntimeError as exc:
                        raise StageFailed(str(exc)) from exc
        summary = report_mod.summarize_eval(ctx.out / "results")
        (ctx.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        if stub is not None:
            stub.send_signal(signal.SIGTERM)
            stub.wait(timeout=10)


def stage_report(ctx: Context) -> None:
    """Tables from every stage's ``run.json`` and the eval's ``metrics.json``."""
    text, data = report_mod.build_report(ctx.out_root)
    ctx.out.mkdir(parents=True, exist_ok=True)
    (ctx.out / "report.md").write_text(text)
    (ctx.out / "report.json").write_text(json.dumps(data, indent=2) + "\n")
    print(text, flush=True)


STAGES: dict[str, Callable[..., None]] = {
    "data": stage_data,
    "reset-states": stage_reset_states,
    "teacher-data": stage_teacher_data,
    "sft": stage_sft,
    "grpo": stage_grpo,
    "eval": stage_eval,
    "report": stage_report,
}
CHAIN = tuple(STAGES)
