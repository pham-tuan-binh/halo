"""Episode environment and ABC-Sim backend for the abc-harness SDK."""

from __future__ import annotations

import os

# MuJoCo reads MUJOCO_GL when it is first imported, so the headless default
# has to be in place before any submodule pulls mujoco in.
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

__version__ = "0.1.0"
