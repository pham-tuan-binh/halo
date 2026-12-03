"""Shared machinery for scripted controllers that emit SDK cells."""

from __future__ import annotations

import re
from collections.abc import Generator
from pathlib import Path
from typing import Any

from abc_harness.contract import Observation

_CELLS_DIR = Path(__file__).parent / "cells"
_KEY_VALUE = re.compile(r"\b([a-z_]+)=(\S+)")


def load_cell(name: str) -> str:
    """Source of ``cells/<name>.py`` as sent to the robot, without lint pragmas."""
    path = _CELLS_DIR / f"{name}.py"
    if not path.is_file():
        valid = sorted(p.stem for p in _CELLS_DIR.glob("*.py"))
        raise ValueError(f"Unknown cell {name!r}; valid: {valid}")
    lines = path.read_text().splitlines()
    return "\n".join(line for line in lines if not line.startswith("# ruff:")).strip() + "\n"


def parse_feedback(feedback: str) -> dict[str, str]:
    """``key=value`` pairs printed by the cells, last occurrence wins.

    The cells print status lines such as ``pick arm=right gap_m=0.0398
    holding=True``; the policy branches on them exactly as a model reading
    the same feedback would.
    """
    out: dict[str, str] = {}
    for key, value in _KEY_VALUE.findall(feedback or ""):
        out[key] = value.rstrip(",")
    return out


Script = Generator[str, Observation, None]


class ScriptedPolicy:
    """A ``contract.Policy`` whose cells come from a generator.

    ``script()`` yields one cell at a time and receives the observation that
    followed it.  The policy sees only what a model sees: feedback text, cell
    status, images and robot state.
    """

    name = "scripted"
    # The controllers segment objects in the top depth image (a D405-style
    # RGB-D sensor, not privileged state).
    env_overrides: dict[str, Any] = {"enable_depth": True}

    def __init__(self) -> None:
        self._script: Script | None = None
        self._started = False
        self.stage = ""
        self.last_metadata: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {"policy": self.name}

    def script(self, observation: Observation) -> Script:
        raise NotImplementedError

    def reset(self, observation: Observation) -> None:
        self._script = self.script(observation)
        self._started = False
        self.stage = ""

    def act(self, observation: Observation) -> str | None:
        if self._script is None:
            raise RuntimeError("act() called before reset()")
        try:
            if self._started:
                code = self._script.send(observation)
            else:
                self._started = True
                code = next(self._script)
        except StopIteration:
            return None
        self.last_metadata = {"raw_text": code, "stage": self.stage}
        return code
