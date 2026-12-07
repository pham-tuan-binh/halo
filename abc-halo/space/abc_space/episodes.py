"""The one reader of recorded episodes: everything the Space knows about an episode comes through ``read_episode``.

Source: an episode directory as ``abc_rl.trace.TraceRecorder`` writes it (``episode.json`` with every turn's
reply, cell result and the images the policy saw, and ``images/``), which the teacher generator keeps per
episode. A new generator field is read here and nowhere else.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The deployment profile: what every live episode uses.
DEPLOY_PROFILE = "minimal_v2_unaided"


@dataclass(frozen=True)
class EpisodeSource:
    id: str
    task: str
    seed: int
    perturbation: str
    sdk_profile: str
    execution_offset_m: float
    reset: dict[str, Any] | None  # an abc_rl.resets start state, or None for a fresh scene
    instruction: str
    image_root: Path
    reset_images: list[dict[str, Any]]
    #: per turn: reply (plan + cell as written), status, feedback (the cell result), seen_images
    turns: list[dict[str, Any]]
    outcome: dict[str, Any]
    tags: dict[str, Any] = field(default_factory=dict)


def _images(observation: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [
        {
            "camera": im.get("camera"),
            "label": im.get("label"),
            "time_s": im.get("time_s"),
            "path": im.get("path"),
        }
        for im in (observation or {}).get("images") or []
        if im.get("path")
    ]


def read_episode(directory: Path) -> EpisodeSource:
    """The episode recorded in ``directory`` (``episode.json`` + ``images/``)."""
    trace = json.loads((directory / "episode.json").read_text())
    config = trace.get("env_config") or {}
    turns = []
    for t in trace["turns"]:
        output = t.get("policy_output") or {}
        cell = t.get("input_cell") or ""
        turns.append(
            {
                "reply": output.get("raw_text") or f"```python\n{cell}\n```",
                "status": (t.get("cell") or {}).get("status"),
                "feedback": (t.get("observation_after") or {}).get("feedback", ""),
                "seen_images": _images(t.get("seen")),
            }
        )
    final = trace.get("final") or {}
    teacher = ((trace.get("policy") or {}).get("metadata") or {}).get("teacher") or {}
    return EpisodeSource(
        id=str(trace.get("run_id") or directory.name),
        task=str(trace["task"]),
        seed=int(trace["seed"]),
        perturbation=str(config.get("perturbation") or "none"),
        sdk_profile=str(config.get("sdk_profile") or DEPLOY_PROFILE),
        execution_offset_m=float(config.get("execution_offset_m") or 0.0),
        reset=(trace.get("options") or {}).get("reset"),
        instruction=str(trace.get("instruction") or ""),
        image_root=directory,
        reset_images=_images((trace.get("reset") or {}).get("observation")),
        turns=turns,
        outcome={
            k: final.get(k)
            for k in ("terminal_reason", "settled_success", "improvement", "ever_success", "turns")
        },
        tags={
            "policy": (trace.get("policy") or {}).get("name"),
            "interface": teacher.get("interface"),
        },
    )
