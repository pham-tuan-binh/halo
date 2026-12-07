"""Space tests. The scene and comparison tests need MuJoCo only; the session, replay and server tests run the
real simulator and need Halo, ``abc_rl`` and an ABC checkout (``abc-halo/.venv-halo``, ``ABC_ROOT``), and skip
without them."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

SPACE = Path(__file__).resolve().parents[1]
if str(SPACE) not in sys.path:
    sys.path.insert(0, str(SPACE))


def _simulator_available() -> bool:
    if importlib.util.find_spec("halo") is None or importlib.util.find_spec("abc_rl") is None:
        return False
    root = Path(os.environ.get("ABC_ROOT", SPACE.parent / ".abc"))
    return (root / "abc_sim" / "__init__.py").is_file()


needs_simulator = pytest.mark.skipif(
    not _simulator_available(), reason="needs Halo, abc_rl and an ABC checkout (ABC_ROOT)"
)
needs_server = pytest.mark.skipif(
    importlib.util.find_spec("fastapi") is None, reason="needs fastapi (the Space's requirements)"
)
