"""Locate the pinned ABC-Sim checkout, import it, and report its revision.

ABC is our fork of amazon-far/abc (speed and memory changes, ``FORK_NOTES.md``
there), at ``ABC_ROOT`` (default ``abc-halo/.abc``, or the checkout
``python abc-halo/run.py setup`` fetches). Importing this module sets
``MUJOCO_GL=egl`` when headless and unset, because MuJoCo fixes its GL backend
at first import.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

PINNED_URL = "https://github.com/pham-tuan-binh/abc"
PINNED_REVISION = "2ed89fe"
#: The amazon-far/abc commit the fork branches from.
UPSTREAM_URL = "https://github.com/amazon-far/abc"
UPSTREAM_REVISION = "d0832d1"

# packages/abc-rl/src/abc_rl/upstream.py -> abc-halo/
_WORKSPACE_ROOT = Path(__file__).resolve().parents[4]


class UpstreamError(RuntimeError):
    """ABC checkout or task assets are missing; an infrastructure failure, not a policy one."""


def abc_root() -> Path:
    root = Path(os.environ.get("ABC_ROOT", _WORKSPACE_ROOT / ".abc")).expanduser().resolve()
    if not (root / "abc_sim" / "__init__.py").is_file():
        raise UpstreamError(
            f"Expected an ABC-Sim checkout with abc_sim/__init__.py at {str(root)!r}, got none. "
            f"Run python abc-halo/run.py setup --assets (fetches {PINNED_URL} at {PINNED_REVISION}) or set ABC_ROOT."
        )
    return root


def _ensure_gl_backend() -> None:
    if "MUJOCO_GL" in os.environ:
        return
    headless = (
        sys.platform.startswith("linux")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    )
    if headless:
        os.environ["MUJOCO_GL"] = "egl"
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def import_abc_sim():
    """Return the ``abc_sim`` module, importing it from the pinned checkout."""
    _ensure_gl_backend()
    root = str(abc_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    import abc_sim  # noqa: WPS433

    return abc_sim


@lru_cache(maxsize=1)
def abc_revision() -> dict[str, Any]:
    """Git revision of the ABC checkout and the pin it should match.

    Keys: ``root``, ``rev``, ``short``, ``dirty``, ``remotes`` (name -> URL),
    ``pinned_url``, ``pinned``, ``upstream_url``, ``upstream``, ``matches_pin``.
    """
    root = abc_root()
    info: dict[str, Any] = {
        "root": str(root),
        "pinned_url": PINNED_URL,
        "pinned": PINNED_REVISION,
        "upstream_url": UPSTREAM_URL,
        "upstream": UPSTREAM_REVISION,
        "rev": None,
        "short": None,
        "dirty": None,
        "remotes": {},
    }
    try:
        rev = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        remotes = subprocess.run(
            ["git", "-C", str(root), "remote", "-v"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        info["remotes"] = {
            line.split()[0]: line.split()[1] for line in remotes.splitlines() if "(fetch)" in line
        }
        info.update(rev=rev, short=rev[:7], dirty=bool(status.strip()))
    except (OSError, subprocess.SubprocessError) as exc:  # vendored copy without .git
        info["error"] = f"{type(exc).__name__}: {exc}"
    info["matches_pin"] = bool(info["rev"] and str(info["rev"]).startswith(PINNED_REVISION))
    return info


def versions() -> dict[str, Any]:
    """Dependency versions for the episode trace."""
    import mujoco
    import numpy

    try:
        from abc_harness.contract import CONTRACT_VERSION
    except Exception:  # pragma: no cover
        CONTRACT_VERSION = None
    try:
        from importlib.metadata import version as _v

        abc_rl_version = _v("abc-rl")
    except Exception:  # pragma: no cover
        abc_rl_version = None
    return {
        "abc": abc_revision(),
        "mujoco": mujoco.__version__,
        "numpy": numpy.__version__,
        "python": platform.python_version(),
        "abc_harness_contract": CONTRACT_VERSION,
        "abc_rl": abc_rl_version,
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
    }


def check_task_assets(abc_task: str) -> None:
    """Raise :class:`UpstreamError` with a clear message if ``abc_task``'s assets are missing."""
    abc_sim = import_abc_sim()
    spec = abc_sim.maybe_get_task_spec(abc_task)
    env_task = spec.env_task if spec is not None else abc_task
    env_task = abc_sim.resolve_env_task_name(env_task) or env_task
    scene = abc_sim.get_task_scene_xml(env_task)
    if scene is None:
        raise UpstreamError(
            f"Unknown ABC task {abc_task!r}; known scene tasks: {list(abc_sim.list_scene_task_names())}"
        )
    if not Path(scene).is_file():
        raise UpstreamError(
            f"Scene XML for ABC task {abc_task!r} missing: {scene}. Run ABC's asset preparation (prepare.py)."
        )
    models = Path(scene).parent
    if env_task == "inhand_transfer":
        root = models / "assets" / "task_inhand_transfer"
        if not root.is_dir() or not any(root.iterdir()):
            raise UpstreamError(
                f"In-hand transfer object assets missing under {root}. Run ABC's asset preparation (prepare.py)."
            )


# MuJoCo picks its GL backend when ``mujoco`` is first imported, so decide early.
_ensure_gl_backend()
