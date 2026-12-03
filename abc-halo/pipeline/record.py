"""Run records: what produced a stage's outputs, written as ``run.json`` beside them."""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ABC_HALO = Path(__file__).resolve().parents[1]
REPO_ROOT = ABC_HALO.parent

#: Packages whose versions a record keeps, read through the interpreter that ran the stage.
TRACKED_PACKAGES = (
    "abc-harness",
    "abc-rl",
    "abc-halo-env",
    "halo",
    "mujoco",
    "numpy",
    "scipy",
    "pillow",
    "gymnasium",
    "torch",
    "transformers",
    "trl",
    "peft",
    "vllm",
)

_VERSIONS_SNIPPET = """
import importlib.metadata as m, json, sys
out = {}
for name in sys.argv[1:]:
    try:
        out[name] = m.version(name)
    except m.PackageNotFoundError:
        out[name] = None
print(json.dumps(out))
"""


def _git(*args: str, cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=30, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def repo_state() -> dict[str, Any]:
    """Commit of this repository and whether tracked files differ from it."""
    commit = _git("rev-parse", "HEAD", cwd=REPO_ROOT)
    dirty = _git("status", "--porcelain", "--untracked-files=no", cwd=REPO_ROOT)
    files = [line[3:] for line in (dirty or "").splitlines()]
    # A SkyPilot workdir sync drops tracked symlinks and tracked files .gitignore matches
    # (.env.example, skills/checkpoints): they show here as deleted, nothing else changed.
    return {
        "commit": commit,
        "dirty": bool(dirty) if dirty is not None else None,
        "dirty_files": files[:30],
    }


def abc_state(abc_root: Path | None) -> dict[str, Any]:
    """The ABC checkout a stage used: its root and commit (from git or the fetch stamp)."""
    if abc_root is None:
        return {"root": None, "commit": None}
    stamp = abc_root / ".abc_halo_fetch.json"
    commit = None
    if stamp.exists():
        commit = json.loads(stamp.read_text()).get("commit")
    if commit is None and (abc_root / ".git").exists():
        commit = _git("rev-parse", "HEAD", cwd=abc_root)
    return {"root": str(abc_root), "commit": commit}


def package_versions(python: str) -> dict[str, str | None]:
    """Versions of ``TRACKED_PACKAGES`` as ``python`` sees them (``None`` when absent)."""
    try:
        out = subprocess.run(
            [python, "-c", _VERSIONS_SNIPPET, *TRACKED_PACKAGES],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return json.loads(out.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def hardware() -> dict[str, Any]:
    """CPU count, memory and GPUs of the host the stage ran on."""
    info: dict[str, Any] = {
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
    }
    try:
        with open("/proc/meminfo") as f:
            kb = int(next(line for line in f if line.startswith("MemTotal")).split()[1])
        info["memory_gb"] = round(kb / 1024**2, 1)
    except (OSError, StopIteration, ValueError):
        info["memory_gb"] = None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        info["gpus"] = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        info["gpus"] = []
    return info


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class RunRecord:
    """Collects a stage's commands and writes ``<out>/run.json`` at the end, success or not.

    The record is rewritten after every command, so a stage killed midway still leaves
    what it had done and ``exit_status: null``.
    """

    def __init__(
        self,
        stage: str,
        out: Path,
        *,
        config: dict[str, Any],
        pythons: dict[str, str],
        abc_root: Path | None,
        model: dict[str, Any] | None = None,
        seeds: list[int] | None = None,
    ) -> None:
        self.out = out
        self.path = out / "run.json"
        self._t0 = time.monotonic()
        self.data: dict[str, Any] = {
            "stage": stage,
            "argv": [sys.executable, *sys.argv],
            "config": config,
            "repo": repo_state(),
            "abc": abc_state(abc_root),
            # Versions as each interpreter the stage may call sees them (simulator, Halo).
            "packages": {role: package_versions(py) for role, py in pythons.items()},
            "pythons": pythons,
            "model": model,
            "seeds": seeds,
            "hardware": hardware(),
            "start": _now(),
            "end": None,
            "wall_s": None,
            "exit_status": None,
            "commands": [],
            "outputs": [],
            "notes": [],
        }

    def note(self, text: str) -> None:
        self.data["notes"].append(text)
        self.write()

    def add_command(self, argv: list[str], *, returncode: int, wall_s: float, log: Path | None):
        self.data["commands"].append(
            {
                "command": shlex.join(argv),
                "returncode": returncode,
                "wall_s": round(wall_s, 1),
                "log": str(log) if log else None,
            }
        )
        self.write()

    def finish(self, exit_status: int) -> None:
        self.data["end"] = _now()
        self.data["wall_s"] = round(time.monotonic() - self._t0, 1)
        self.data["exit_status"] = exit_status
        self.data["outputs"] = sorted(
            str(p.relative_to(self.out))
            for p in self.out.rglob("*")
            if p.is_file() and p.name != "run.json" and len(p.relative_to(self.out).parts) <= 3
        )[:500]
        self.write()

    def write(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=False) + "\n")
        tmp.replace(self.path)
