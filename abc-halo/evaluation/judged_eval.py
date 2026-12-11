"""The judged eval: score one model (base, or base + LoRA adapter) on the eval set and on fresh items.

    python abc-halo/run.py judged-eval --model Qwen/Qwen3.5-9B --seed 1
    python abc-halo/run.py judged-eval --model Qwen/Qwen3.5-9B --adapter <hf-repo> --seed 1
    python abc-halo/run.py judged-eval --model Qwen/Qwen3.5-9B --seed 1 --base-url http://127.0.0.1:8000/v1

From a Halo checkout root on a GPU host with Docker and the public Halo images
(``whitehalo setup --with-vllm``). The host side serves the model with Halo's vLLM image
(``docker-compose.vllm.yml``) and runs the episodes in a throwaway Halo training
container; inside a Halo container (or with ``--inside``) it runs the episodes directly
against ``--base-url``.

Items: the team's fixed eval set (grpo-pilot's rows: eval split, generator seed 1602,
100 rows) and fresh eval and held-out items drawn the same way from generator seed
``--seed``: reach_above/reach rung tasks, ``mild``, screened in the simulator, in the
unaided deployment profile. Score: per-episode settled improvement over the reset state
(mean reward) and the native success flag (success rate), under the rollout contract of
the training run (``--contract``). An episode the infrastructure lost is counted ``invalid``; the command
fails when more than ``--max-invalid`` of them are.

Nothing is installed into the image. What the image lacks is downloaded onto scratch and
put on a search path: ABC and its assets (``fetch_abc.py``); MuJoCo, Gymnasium and their
small dependencies (``--deps download``: ``pip download`` of pinned wheels, unpacked, on
``PYTHONPATH``); a GL renderer (``--gl-libs download``: pinned Ubuntu packages from
``gl_debs.json``, unpacked with ``dpkg -x``, on ``LD_LIBRARY_PATH``); our packages are
used from the checkout (``PYTHONPATH``). Writes under
``<scratch>/abc-judged/``, never inside the repository; uploads nothing; needs no token.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from evaluation.sharded import score_sharded
from pipeline.fetch_abc import fetch as fetch_abc
from pipeline.record import ABC_HALO, REPO_ROOT, RunRecord, abc_state
from pipeline.report import summarize_eval
from pipeline.stages import same_items

#: Wheels halo:hopper-1.3.0 lacks (it has numpy, scipy, pillow, absl-py, tyro), pinned to
#: abc-halo/uv.lock: 11.4 MB to download, 43 MB unpacked.
RUNTIME_WHEELS = (
    "mujoco==3.8.1",
    "gymnasium==1.4.0",
    "farama-notifications==0.0.6",
    "cloudpickle==3.1.3",
    "pyopengl==3.1.10",
    "glfw==2.11.0",
    "etils==1.15.0",
)
GL_DEBS = Path(__file__).resolve().parent / "gl_debs.json"
#: Halo training images whitehalo 1.3.0 tags, by preference (it pulls the host GPU's architecture).
HALO_IMAGES = ("halo:hopper-1.3.0", "halo:blackwell-1.3.0")
#: The team's fixed eval set: grpo-pilot's before/after eval rows (eval split, generator seed 1602,
#: 100 rows, reach_above/reach 50/50, mild, unaided, screened); its train rows never share a seed.
EVAL_SET_SEED = 1602
EVAL_SET_ROWS = 100
RUNG_MIX = "reach_above=0.5,reach=0.5"
CONTEXT_FIELDS = ("task", "seed", "perturbation", "sdk_profile", "max_physics_steps")
#: The judged rollout contract: contract v3 with a silent 20-turn cap (lead decision, Dec 7). The GRPO pilot's
#: contract, which every judged number before Dec 7 used, stays selectable with --pilot-contract.
DEFAULT_CONTRACT = "configs/signal-v3-cap20.yaml"
PILOT_CONTRACT = "configs/grpo-pilot-9b-reach.yaml"
#: vLLM limits each contract needs on one H100 (images per prompt, context): --max-images / --max-model-len defaults.
#: Cap 20 keeps every image (max_prompt_images 24); its longest measured prompt is 43,651 tokens (Gemma, cap 20).
CONTRACT_SERVING = {DEFAULT_CONTRACT: (24, 65536), PILOT_CONTRACT: (6, 32768)}
#: The deployment profile (no painted fingers, no marker_position): every reported number.
DEFAULT_PROFILE = "minimal_v2_unaided"
#: Per base model: the chat template the model is trained and served with (under jinja-templates/, or a checkout
#: path, which is copied to scratch for the server), vLLM's reasoning parser ("" = none) and the vLLM flags it needs
#: on one H100. --chat-template and --reasoning-parser override; a model not listed needs both. Qwen3.8-27B's
#: linear-attention layers take one Mamba cache block per sequence (357 fit at 0.92 of an H100), below vLLM's default
#: max_num_seqs.
MODEL_SERVING = {
    "Qwen/Qwen3.5-9B": ("qwen3/qwen3.5-native.jinja", "qwen3", ""),
    "Qwen/Qwen3.8-27B": ("qwen3/qwen3.5-native.jinja", "qwen3", "--max-num-seqs 256"),
    "google/gemma-4-26B-A4B-it": ("abc-halo/templates/gemma4-image-nothink.jinja", "", ""),
}


def _scratch() -> Path:
    if os.environ.get("HALO_SCRATCH"):
        return Path(os.environ["HALO_SCRATCH"])
    if os.environ.get("HALO_DATA_ROOT"):
        return Path(os.environ["HALO_DATA_ROOT"])
    out = subprocess.run(
        ["bash", str(ABC_HALO / "infra/sky/scratch.sh")], capture_output=True, text=True, check=True
    )
    return Path(out.stdout.strip())


def _inside_halo_image() -> bool:
    return Path("/workspace/scripts/training").is_dir() and shutil.which("halo") is not None


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in text)


# ----------------------------------------------------------------------------- inside


def _ensure_deps(policy: str, dest: Path) -> list[str]:
    """Search-path entries that make mujoco and gymnasium importable, per ``policy``."""
    # Import only: a missing GL library is the renderer's question (_gl_backend), not this one.
    probe = subprocess.run(
        [sys.executable, "-c", "import mujoco, gymnasium"],
        env={**os.environ, "MUJOCO_GL": "disable"},
        capture_output=True,
    )
    if probe.returncode == 0:
        return []
    if policy == "present":
        raise SystemExit(
            "mujoco/gymnasium are not importable and --deps present forbids fetching them; "
            "use --deps download (pip download into scratch, no install)"
        )
    marker = dest / ".complete"
    if not marker.exists():
        wheels = dest.with_name(dest.name + "-wheels")
        wheels.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--quiet",
                "--no-deps",
                "--only-binary=:all:",
                "--dest",
                str(wheels),
                *RUNTIME_WHEELS,
            ],
            check=True,
        )
        dest.mkdir(parents=True, exist_ok=True)
        for wheel in sorted(wheels.glob("*.whl")):
            # Unpacked, not zip-imported: mujoco's extension modules cannot load from a zip.
            with zipfile.ZipFile(wheel) as zf:
                zf.extractall(dest)
        marker.write_text("\n".join(RUNTIME_WHEELS) + "\n")
    return [str(dest)]


def _python_path(extra: list[str]) -> str:
    ours = [
        str(ABC_HALO / "packages" / p / "src") for p in ("abc-harness", "abc-rl", "abc-halo-env")
    ]
    parts = [*ours, *extra, str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]
    return os.pathsep.join(p for p in parts if p)


def _renders(env: dict[str, str], gl: str) -> bool:
    snippet = (
        "from abc_halo.runtime import gl_available, select_gl_backend\n"
        "print(select_gl_backend(), gl_available())\n"
    )
    probe = subprocess.run(
        [sys.executable, "-c", snippet],
        env={**env, "MUJOCO_GL": gl, "PYOPENGL_PLATFORM": gl},
        capture_output=True,
        text=True,
    )
    return probe.returncode == 0 and probe.stdout.split()[-1:] == ["True"]


def _fetch_debs(group: str, dest: Path) -> Path:
    """Download one package group of ``gl_debs.json`` (SHA-512 checked) and unpack it with ``dpkg -x``."""
    libdir = dest / "usr" / "lib" / "x86_64-linux-gnu"
    marker = dest / f".{group}.complete"
    if marker.exists():
        return libdir
    debs = dest.with_name(dest.name + "-debs")
    debs.mkdir(parents=True, exist_ok=True)
    for pkg in json.loads(GL_DEBS.read_text())[group]:
        path = debs / pkg["url"].rsplit("/", 1)[1]
        if not path.exists():
            with urllib.request.urlopen(pkg["url"], timeout=300) as response:
                path.write_bytes(response.read())
        digest = hashlib.sha512(path.read_bytes()).hexdigest()
        if digest != pkg["sha512"]:
            path.unlink()
            raise SystemExit(f"SHA-512 mismatch for {pkg['url']}: got {digest[:16]}...")
        subprocess.run(["dpkg", "-x", str(path), str(dest)], check=True)
    marker.write_text("ok\n")
    return libdir


def _gl_backend(env: dict[str, str], policy: str, dest: Path, record: RunRecord) -> str:
    """Make a MuJoCo renderer work and return its backend; may extend ``env["LD_LIBRARY_PATH"]``.

    Order: what the container has (``MUJOCO_GL``, else EGL, else OSMesa); with ``--gl-libs
    download`` then glvnd's EGL loader beside the NVIDIA driver's EGL (GPU rendering, needs
    the runtime's ``graphics`` capability and a host driver that ships EGL), then Mesa's
    OSMesa (CPU rendering, works anywhere).
    """
    candidates = [env["MUJOCO_GL"]] if env.get("MUJOCO_GL") else ["egl", "osmesa"]
    for gl in candidates:
        if _renders(env, gl):
            return gl
    if policy == "present":
        raise SystemExit(
            "No MuJoCo renderer works in this container and --gl-libs present forbids fetching one. "
            "See abc-halo/README.md, 'The judged eval and installs nothing'."
        )
    tried = []
    for group, gl in (("egl_glvnd", "egl"), ("osmesa", "osmesa")):
        if gl == "egl" and not Path("/dev/nvidiactl").exists():
            continue
        t0 = time.monotonic()
        libdir = _fetch_debs(group, dest)
        trial = {
            **env,
            "LD_LIBRARY_PATH": os.pathsep.join(
                p for p in (str(libdir), env.get("LD_LIBRARY_PATH", "")) if p
            ),
        }
        if gl == "egl":
            # The NVIDIA runtime mounts its vendor file only with the graphics capability.
            trial.setdefault("__EGL_VENDOR_LIBRARY_DIRS", "/usr/share/glvnd/egl_vendor.d")
        ok = _renders(trial, gl)
        record.note(f"gl-libs {group}: renders={ok} wall_s={time.monotonic() - t0:.0f}")
        tried.append(f"{group}={ok}")
        if ok:
            env.update(
                {
                    k: v
                    for k, v in trial.items()
                    if k in ("LD_LIBRARY_PATH", "__EGL_VENDOR_LIBRARY_DIRS")
                }
            )
            return gl
    raise SystemExit(
        f"No MuJoCo renderer works even with downloaded GL libraries ({', '.join(tried)})"
    )


def _run(argv: list[str], *, env: dict[str, str], log: Path, record: RunRecord) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(log, "w") as f:
        proc = subprocess.run(argv, cwd=REPO_ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    record.add_command(argv, returncode=proc.returncode, wall_s=time.monotonic() - t0, log=log)
    if proc.returncode:
        tail = "\n".join(log.read_text().splitlines()[-25:])
        raise SystemExit(f"{argv[1]} exited {proc.returncode}; last lines of {log}:\n{tail}")


def _contract_for(args: argparse.Namespace, out: Path) -> Path:
    """The contract with the evaluated base model's id and revision: stop tokens and budgets come from its tokenizer."""
    text = (ABC_HALO / args.contract).read_text()
    text, n = re.subn(r"^model_name_or_path:.*$", f"model_name_or_path: {args.model}", text, flags=re.M)
    if n != 1:
        raise SystemExit(f"{args.contract} names no model_name_or_path")
    text = re.sub(r"^model_revision:.*\n", "", text, flags=re.M)
    if args.revision:
        text = text.replace(
            f"model_name_or_path: {args.model}\n",
            f"model_name_or_path: {args.model}\nmodel_revision: {args.revision}\n",
        )
    path = out / "contract.yaml"
    path.write_text(text)
    return path


def _served_template(name: str, scratch: Path) -> str:
    """The server-side path of a template: jinja-templates/ is mounted at /jinja-templates, scratch at its own path."""
    local = REPO_ROOT / name
    if not local.is_file():
        return f"/jinja-templates/{name}"
    dest = scratch / "templates" / local.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local, dest)
    return str(dest)


def run_inside(args: argparse.Namespace) -> int:
    scratch = _scratch()
    out = Path(args.out).resolve()
    if out == REPO_ROOT or REPO_ROOT in out.parents:
        raise SystemExit(f"--out {out} is inside the repository; write outputs outside it")
    model = {
        "id": args.model,
        "revision": args.revision,
        "adapter": args.adapter,
        "served_as": args.served,
    }
    record = RunRecord(
        "judged-eval",
        out,
        config={k: v for k, v in vars(args).items() if k not in ("func",)},
        pythons={"halo": sys.executable},
        abc_root=scratch / "abc",
        model=model,
        seeds=[args.seed],
    )
    record.write()
    status = 1
    try:
        t0 = time.monotonic()
        abc_root = Path(args.abc_root or scratch / "abc")
        fetch_abc(abc_root)
        record.data["abc"] = abc_state(abc_root)
        record.note(f"abc fetch wall_s={time.monotonic() - t0:.0f}")
        t0 = time.monotonic()
        extra = _ensure_deps(args.deps, scratch / "abc-pydeps")
        record.note(f"deps policy={args.deps} paths={extra} wall_s={time.monotonic() - t0:.0f}")
        env = {
            **os.environ,
            "PYTHONPATH": _python_path(extra),
            "ABC_ROOT": str(abc_root),
            "LP_NUM_THREADS": os.environ.get("LP_NUM_THREADS", "1"),
        }
        gl = _gl_backend(env, args.gl_libs, scratch / "abc-gl", record)
        env.update(MUJOCO_GL=gl, PYOPENGL_PLATFORM=gl)
        record.data["gl"] = gl
        record.note(f"gl={gl}")
        # Each part is one make_dataset.py call, so the fixed set is byte-identical to the one the
        # team measured (a call that also drew held-out rows would draw different eval rows).
        parts = {
            "eval": (EVAL_SET_SEED, "eval", EVAL_SET_ROWS),
            "fresh-eval": (args.seed, "eval", args.rows),
            "fresh-heldout": (args.seed, "heldout", args.rows),
        }
        if args.items:
            # A given rows file instead of the three parts, scored under the same contract (selfwin's rollouts).
            parts = {}
        datasets: dict[str, Path] = {"items": Path(args.items).resolve()} if args.items else {}
        for name, (gen_seed, split, rows) in parts.items():
            d = out / "items" / name
            if not (d / "manifest.json").exists():
                _run(
                    [
                        sys.executable,
                        str(ABC_HALO / "dataset/scripts/make_dataset.py"),
                        "--out",
                        str(d),
                        "--splits",
                        split,
                        "--generator-seed",
                        str(gen_seed),
                        f"--{split}-rows",
                        str(rows),
                        "--rung-mix",
                        args.rung_mix,
                        "--eval-perturbation",
                        "mild",
                        "--eval-sdk-profile",
                        args.sdk_profile,
                        "--screen",
                    ],
                    env=env,
                    log=out / "logs" / f"items-{name}.log",
                    record=record,
                )
            datasets[name] = d / f"{split}.jsonl"
            digest = hashlib.sha256(datasets[name].read_bytes()).hexdigest()
            record.note(f"items {name}: generator_seed={gen_seed} rows={rows} sha256={digest}")
        contract = _contract_for(args, out)
        for name in datasets:
            res = out / "results" / "model" / (f"g{parts[name][0]}" if name in parts else "gitems") / name
            digest = hashlib.sha256(datasets[name].read_bytes()).hexdigest()
            if (res / "results.json").exists() and same_items(res, digest):
                continue
            res.mkdir(parents=True, exist_ok=True)

            def argv(rows: Path, results: Path, trajectories: Path, max_workers: int) -> list[str]:
                return [
                    sys.executable,
                    str(ABC_HALO / "evaluation/eval_abc.py"),
                    f"--training_config={contract}",
                    "--env_type=abc_code",
                    f"--dataset={rows}",
                    "--context_fields",
                    *CONTEXT_FIELDS,
                    "--group_by=task",
                    f"--base_url={args.base_url}",
                    f"--model={args.served}",
                    "--api_key=none",
                    "--num_examples=0",
                    "--num_samples=1",
                    f"--env_kwargs={json.dumps({'observation': args.observation})}",
                    f"--max_workers={max_workers}",
                    f"--output_path={results}",
                    f"--save_trajectories={trajectories}",
                ]

            try:
                score_sharded(
                    argv,
                    datasets[name],
                    res,
                    processes=args.processes,
                    workers=args.workers,
                    env=env,
                    record=record,
                    log_dir=out / "logs",
                    log_name=f"eval-{name}",
                )
            except RuntimeError as exc:
                raise SystemExit(str(exc)) from exc
        summary = summarize_eval(out / "results")
        # results/model/g<seed>/<part>: summarize_eval keys cells by role, then part, then seed.
        cells = {
            part: cell
            for part, per_seed in summary["cells"]["model"].items()
            for cell in per_seed.values()
        }
        n = sum(c["n"] for c in cells.values())
        invalid = sum(c["invalid"] for c in cells.values())
        succ = sum(c["success_rate"] * c["n"] for c in cells.values()) / n
        reward = sum(c["mean_reward"] * c["n"] for c in cells.values()) / n
        result = {
            "model": model,
            "seed": args.seed,
            "parts": {
                p: {k: c[k] for k in ("n", "invalid", "mean_reward", "success_rate")}
                for p, c in cells.items()
            },
            "episodes": n,
            "invalid": invalid,
            "success_rate": round(succ, 4),
            "mean_reward": round(reward, 4),
            "gl": gl,
            "contract": args.contract,
            "sdk_profile": args.sdk_profile,
        }
        (out / "judged.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        print(
            f"result metric=success_rate value={result['success_rate']} mean_reward={result['mean_reward']} "
            f"episodes={n} invalid={invalid} seed={args.seed} out={out}"
        )
        status = 0 if invalid <= args.max_invalid * n else 2
        if status:
            record.note(
                f"invalid {invalid}/{n} > {args.max_invalid:.0%}: infrastructure, not policy"
            )
    finally:
        record.finish(status)
    return status


# ----------------------------------------------------------------------------- host


def _wait_health(url: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except (urllib.error.URLError, OSError):
            if time.monotonic() > deadline:
                raise SystemExit(
                    f"the model server did not answer {url} within {timeout_s:.0f} s"
                ) from None
            time.sleep(5)


def _docker() -> list[str]:
    """``ABC_DOCKER`` (e.g. ``sudo -E docker`` where the user is not in the docker group), else ``docker``."""
    return os.environ.get("ABC_DOCKER", "docker").split()


def _halo_image() -> str:
    for image in HALO_IMAGES:
        probe = subprocess.run([*_docker(), "image", "inspect", image], capture_output=True)
        if probe.returncode == 0:
            return image
    raise SystemExit(f"none of {HALO_IMAGES} is present: run `whitehalo setup --with-vllm`")


def _compose(env: dict[str, str], *args: str) -> None:
    subprocess.run(
        [*_docker(), "compose", "-f", str(REPO_ROOT / "docker-compose.vllm.yml"), *args],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )


def run_host(args: argparse.Namespace, rest: list[str]) -> int:
    """Serve the model with Halo's vLLM image, run the inside half in a throwaway Halo container."""
    scratch = _scratch()
    scratch.mkdir(parents=True, exist_ok=True)
    hf_home = os.environ.get("HF_HOME", str(scratch / "hf"))
    served = args.served
    server_env = {
        **os.environ,
        "HALO_SCRATCH": str(scratch),
        "HF_HOME": hf_home,
        "VLLM_MODEL": args.model,
        "VLLM_CUDA_DEVICES": args.server_gpu,
        "VLLM_TOOL_CALLING_FLAGS": "",
        "VLLM_REASONING_PARSER": args.reasoning_parser,
        "VLLM_GPU_MEM": args.server_mem,
    }
    extra = [
        f"--chat-template {_served_template(args.chat_template, scratch)}",
        f"--max-model-len {args.max_model_len}",
        f"--limit-mm-per-prompt.image {args.max_images}",
        f"--served-model-name {args.model}",
    ]
    if args.revision:
        extra.append(f"--revision {args.revision}")
    if args.adapter:
        extra.append(f"--enable-lora --max-lora-rank 64 --lora-modules {served}={args.adapter}")
    if args.server_args:
        extra.append(args.server_args)
    server_env["VLLM_EXTRA_ARGS"] = " ".join(extra)
    started = False
    if not args.base_url:
        print(
            f"judged_eval serve model={args.model} adapter={args.adapter} image=halo vllm",
            flush=True,
        )
        _compose(server_env, "up", "-d", "vllm-server")
        started = True
        _wait_health("http://127.0.0.1:8000/health", args.server_timeout)
    base_url = args.base_url or "http://127.0.0.1:8000/v1"
    try:
        argv = [
            *_docker(),
            "run",
            "--rm",
            "--gpus",
            "all",
            "--ipc=host",
            "--shm-size=32g",
            "--network",
            "host",
            # graphics: lets the NVIDIA runtime mount its EGL library when the host driver ships one.
            "-e",
            "NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics",
            "-e",
            f"HALO_SCRATCH={scratch}",
            "-e",
            f"HF_HOME={hf_home}",
            "-e",
            "HALO_IN_CONTAINER=1",
            "-v",
            f"{REPO_ROOT}:/workspace",
            "-v",
            f"{scratch}:{scratch}",
            "-w",
            "/workspace",
            args.image or _halo_image(),
            "python",
            "abc-halo/run.py",
            "judged-eval",
            "--inside",
            f"--base-url={base_url}",
            *rest,
        ]
        print("judged_eval run " + " ".join(argv), flush=True)
        return subprocess.run(argv).returncode
    finally:
        if started and not args.keep_server:
            _compose(server_env, "down", "vllm-server")


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="run.py judged-eval", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="Hub id of the base model.")
    p.add_argument("--revision", default=None, help="Hub revision of the base model.")
    p.add_argument(
        "--adapter", default=None, help="LoRA adapter (Hub id or path) served beside the base."
    )
    p.add_argument("--seed", type=int, default=1, help="Generator seed of the fresh items.")
    p.add_argument("--rows", type=int, default=50, help="Fresh items per split (eval, held-out).")
    p.add_argument("--rung-mix", default=RUNG_MIX, help="make_dataset.py --rung-mix of every part.")
    p.add_argument(
        "--items",
        default=None,
        help="Score this rows file (make_dataset.py format, a path the container sees) instead of the fixed and fresh parts.",
    )
    p.add_argument(
        "--contract", default=None, help=f"Training config fixing the rollout contract (default {DEFAULT_CONTRACT})."
    )
    p.add_argument(
        "--pilot-contract",
        action="store_true",
        help=f"Use the GRPO pilot's contract ({PILOT_CONTRACT}), the judged default before Dec 7.",
    )
    p.add_argument("--sdk-profile", default=DEFAULT_PROFILE)
    p.add_argument("--observation", default="image", choices=["image", "text"])
    p.add_argument("--workers", type=int, default=48, help="Concurrent episodes in all.")
    p.add_argument(
        "--processes", type=int, default=8, help="eval_abc.py processes the rows are sharded over."
    )
    p.add_argument("--deps", default="download", choices=["download", "present"])
    p.add_argument("--gl-libs", default="download", choices=["download", "present"])
    p.add_argument(
        "--max-invalid", type=float, default=0.05, help="Fail above this share of lost episodes."
    )
    p.add_argument(
        "--base-url", default=None, help="An OpenAI-compatible server already serving the model."
    )
    p.add_argument("--out", default=None, help="Default <scratch>/abc-judged/<model>-s<seed>.")
    p.add_argument("--abc-root", default=None)
    p.add_argument(
        "--inside", action="store_true", help="Run the episodes here (inside the Halo image)."
    )
    p.add_argument("--image", default=None, help=f"Default: the first present of {HALO_IMAGES}.")
    p.add_argument(
        "--chat-template",
        default=None,
        help="Under jinja-templates/, or a checkout path; default: MODEL_SERVING's for --model.",
    )
    p.add_argument(
        "--reasoning-parser", default=None, help="vLLM reasoning parser; default: MODEL_SERVING's."
    )
    p.add_argument(
        "--max-images", type=int, default=None, help="vLLM --limit-mm-per-prompt.image; default: CONTRACT_SERVING's."
    )
    p.add_argument("--server-gpu", default="0")
    p.add_argument("--server-mem", default="0.80")
    p.add_argument("--max-model-len", type=int, default=None, help="Default: CONTRACT_SERVING's.")
    p.add_argument("--server-timeout", type=float, default=1200)
    p.add_argument("--keep-server", action="store_true")
    p.add_argument("--server-args", default="", help="Extra vLLM flags, e.g. '--max-num-seqs 128'.")
    args = p.parse_args(argv)
    if args.pilot_contract and args.contract not in (None, PILOT_CONTRACT):
        p.error("--pilot-contract and --contract name different contracts")
    args.contract = PILOT_CONTRACT if args.pilot_contract else args.contract or DEFAULT_CONTRACT
    images, model_len = CONTRACT_SERVING.get(args.contract, CONTRACT_SERVING[DEFAULT_CONTRACT])
    args.max_images = images if args.max_images is None else args.max_images
    args.max_model_len = model_len if args.max_model_len is None else args.max_model_len
    template, parser, server_args = MODEL_SERVING.get(args.model, (None, None, ""))
    args.server_args = " ".join(a for a in (server_args, args.server_args) if a)
    args.chat_template = args.chat_template or template
    args.reasoning_parser = parser if args.reasoning_parser is None else args.reasoning_parser
    if args.chat_template is None or args.reasoning_parser is None:
        p.error(f"{args.model} is not in MODEL_SERVING: pass --chat-template and --reasoning-parser")
    args.served = "tuned" if args.adapter else args.model
    if args.out is None:
        tag = _slug(args.adapter or args.model)
        args.out = str(_scratch() / "abc-judged" / f"{tag}-s{args.seed}")
    return args


def main(argv: list[str]) -> int:
    args = parse(argv)
    if args.inside or _inside_halo_image():
        if not args.base_url:
            raise SystemExit("inside a container the model must already be served: pass --base-url")
        return run_inside(args)
    rest = [a for a in argv if not a.startswith("--base-url")]
    return run_host(args, rest)
