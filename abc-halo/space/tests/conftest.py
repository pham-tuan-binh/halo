"""Space tests: the dataset index, rendering and build checks need only the standard library and
Pillow; the live-runner tests need Halo importable (``abc-halo/.venv-halo``) and skip otherwise."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SPACE = Path(__file__).resolve().parents[1]
if str(SPACE) not in sys.path:
    sys.path.insert(0, str(SPACE))

HALO_AVAILABLE = importlib.util.find_spec("halo") is not None
