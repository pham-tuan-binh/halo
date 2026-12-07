"""The one reader of recorded episodes: everything the Space knows about an episode comes through ``read_episode``.

Two sources, named by a dict: ``{"trace": <dir>}`` is an episode directory as ``abc_rl.trace.TraceRecorder``
writes it (the teacher generator keeps one per episode: ``episode.json`` and ``images/``);
``{"eval": <results dir>, "id": <episode id>}`` is one episode of an eval run (``rollouts.py``: rows,
trajectories with the model's messages and inline images, and the run's ``contract.yaml`` two levels up).
A field a new generator adds is read here and nowhere else.
"""

from __future__ import annotations

import base64
import glob
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The deployment profile: what every live episode uses.
DEPLOY_PROFILE = "minimal_v2_unaided"


@dataclass(frozen=True)
class EpisodeSource:
    id: str
    origin: str  # "teacher" or "model"
    label: str  # who wrote the replies, for the viewer
    task: str
    seed: int
    perturbation: str
    sdk_profile: str
    execution_offset_m: float
    end_on_success: bool | None  # None: the contract's own setting
    max_physics_steps: int | None
    reset: dict[str, Any] | None  # an abc_rl.resets start state, or None for a fresh scene
    instruction: str
    contract: Path | None  # the contract the episode ran under, when the source names one
    #: images of the first observation: camera, label, time_s (when recorded) and bytes or a file path
    reset_images: list[dict[str, Any]]
    #: per turn: reply (plan + cell as written), the recorded result (``feedback`` from a trace, or
    #: ``observation``, the model's next user turn, from an eval) and the images that observation carried
    turns: list[dict[str, Any]]
    outcome: dict[str, Any]
    tags: dict[str, Any] = field(default_factory=dict)


def read_episode(source: dict[str, Any]) -> EpisodeSource:
    if "trace" in source:
        return _read_trace(Path(source["trace"]))
    if "eval" in source:
        return _read_eval(
            Path(source["eval"]), str(source["id"]), str(source.get("label") or "model")
        )
    raise ValueError(f"Expected a source with 'trace' or 'eval', got keys {sorted(source)}")


# --------------------------------------------------------------------------- teacher traces
def _trace_images(observation: dict[str, Any] | None, root: Path) -> list[dict[str, Any]]:
    return [
        {
            "camera": im.get("camera"),
            "label": im.get("label"),
            "time_s": im.get("time_s"),
            "file": root / im["path"],
        }
        for im in (observation or {}).get("images") or []
        if im.get("path")
    ]


def _read_trace(directory: Path) -> EpisodeSource:
    trace = json.loads((directory / "episode.json").read_text())
    config = trace.get("env_config") or {}
    turns = []
    for t in trace["turns"]:
        output = t.get("policy_output") or {}
        after = t.get("observation_after") or {}
        turns.append(
            {
                "reply": output.get("raw_text") or f"```python\n{t.get('input_cell') or ''}\n```",
                "status": (t.get("cell") or {}).get("status"),
                "feedback": after.get("feedback", ""),
                "images": _trace_images(after, directory),
            }
        )
    final = trace.get("final") or {}
    limits = trace.get("limits") or {}
    teacher = ((trace.get("policy") or {}).get("metadata") or {}).get("teacher") or {}
    return EpisodeSource(
        id=str(trace.get("run_id") or directory.name),
        origin="teacher",
        label="scripted teacher",
        task=str(trace["task"]),
        seed=int(trace["seed"]),
        perturbation=str(config.get("perturbation") or "none"),
        sdk_profile=str(config.get("sdk_profile") or DEPLOY_PROFILE),
        execution_offset_m=float(config.get("execution_offset_m") or 0.0),
        end_on_success=bool(config.get("end_on_success", True)),
        max_physics_steps=limits.get("max_physics_steps"),
        reset=(trace.get("options") or {}).get("reset"),
        instruction=str(trace.get("instruction") or ""),
        contract=None,
        reset_images=_trace_images((trace.get("reset") or {}).get("observation"), directory),
        turns=turns,
        outcome={
            "success": final.get("settled_success"),
            "improvement": final.get("improvement"),
            "terminal_reason": final.get("terminal_reason"),
            "turns": len(turns),
        },
        tags={"interface": teacher.get("interface"), "arm": teacher.get("arm")},
    )


# --------------------------------------------------------------------------- eval records
def _find_line(paths: list[str], key: str, value: str) -> dict[str, Any]:
    for path in paths:
        with open(path) as fh:
            for line in fh:
                if f'"{value}"' not in line:
                    continue
                record = json.loads(line)
                if str(record.get(key)) == value:
                    return record
    raise KeyError(f"no record with {key}={value!r} in {len(paths)} files")


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        p.get("text", "")
        for p in content or []
        if p.get("type") == "text" and not p.get("text", "").startswith("[image")
    )


def _message_images(content: Any) -> list[dict[str, Any]]:
    """Inline images of a user message, each with the ``[image: camera <c>, <label>]`` tag before it."""
    out, camera, label = [], None, None
    for p in content if isinstance(content, list) else []:
        text = p.get("text", "") if p.get("type") == "text" else ""
        if text.startswith("[image: camera "):
            camera, _, label = text[len("[image: camera ") : -1].partition(", ")
        elif p.get("type") == "image_url":
            url = (p.get("image_url") or {}).get("url", "")
            if url.startswith("data:image/png;base64,"):
                data = base64.b64decode(url.split(",", 1)[1])
                out.append({"camera": camera, "label": label, "time_s": None, "bytes": data})
    return out


def _read_eval(results: Path, episode_id: str, label: str) -> EpisodeSource:
    """``results`` is a split folder of an eval run (``.../results/model/<g>/<split>``)."""
    shards = sorted(glob.glob(str(results / "shards" / "rows-*.jsonl"))) or [
        str(results / "rows.jsonl")
    ]
    row = _find_line(shards, "id", episode_id)
    trajs = sorted(glob.glob(str(results / "shards" / "trajectories-*.jsonl")))
    traj = _find_line(trajs or [str(results / "trajectories.jsonl")], "id", episode_id)
    messages = traj["messages"]
    users = [m for m in messages if m["role"] == "user"]
    replies = [m for m in messages if m["role"] == "assistant"]
    turns = []
    for i, reply in enumerate(replies):
        after = users[i + 1] if i + 1 < len(users) else None
        turns.append(
            {
                "reply": _message_text(reply["content"]),
                "status": None,
                "observation": _message_text(after["content"]) if after else None,
                "images": _message_images(after["content"]) if after else [],
            }
        )
    info = traj.get("info") or {}
    outcome = info.get("abc_outcome") or {}
    contract = next(
        (p / "contract.yaml" for p in results.parents if (p / "contract.yaml").is_file()), None
    )
    return EpisodeSource(
        id=f"{label}-{episode_id}".replace("/", "-").replace(" ", "-"),
        origin="model",
        label=label,
        task=str(row["task"]),
        seed=int(row["seed"]),
        perturbation=str(row.get("perturbation") or "none"),
        sdk_profile=str(row.get("sdk_profile") or DEPLOY_PROFILE),
        execution_offset_m=0.0,
        end_on_success=None,
        max_physics_steps=int(row["max_physics_steps"]) if row.get("max_physics_steps") else None,
        reset=row.get("reset") or None,
        instruction=str((info.get("abc") or {}).get("instruction") or ""),
        contract=contract,
        reset_images=_message_images(users[0]["content"]),
        turns=turns,
        outcome={
            "success": outcome.get("success"),
            "improvement": outcome.get("improvement"),
            "terminal_reason": outcome.get("terminal_reason"),
            "turns": len(turns),
        },
        tags={"split": row.get("split"), "eval_id": episode_id},
    )
