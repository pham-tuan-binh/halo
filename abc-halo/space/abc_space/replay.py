"""Re-execute a recorded episode through the harness and write what the browser viewer plays.

The episode's recorded replies go through ``AbcCodeEnvironment`` cell by cell, under the contract and the
episode's own settings (task, seed, perturbation, start state, training-time execution offset, no success
detector), while ``TimelineRecorder`` samples every control step. Each turn keeps the recorded result next
to the re-executed one and says whether they differ. Output, under ``--out``:

    scenes/<scene key>/{twin.mjb,scene.json}   assets/<hash>.{bin.gz,jpg,png}   (shared by episodes)
    episodes/<id>/{episode.json,timeline.bin.gz,images/...}

    python -m abc_space.replay <episode dir> --out <bundle root> [--contract configs/signal-v3-cap20.yaml]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .episodes import EpisodeSource, read_episode
from .scene import export_scene
from .timeline import TimelineRecorder

#: Numbers in two result texts closer than this are the same up to the CPU's rounding.
NUMBER_TOLERANCE = 2e-3
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_FENCE = re.compile(r"```(?:python)?\s*\n")


def split_reply(text: str) -> tuple[str, str]:
    """(plan, cell) of an assistant reply: the text before the first code fence, and the code in it."""
    match = _FENCE.search(text)
    if match is None:
        return text.strip(), ""
    body = text[match.end() :]
    return text[: match.start()].strip(), body.split("```", 1)[0].rstrip()


def compare_results(recorded: str, replayed: str) -> dict[str, Any]:
    """``same``, ``rounding`` (only numbers differ, each by at most ``NUMBER_TOLERANCE``) or ``differs``."""
    if recorded == replayed:
        return {"verdict": "same"}
    a, b = _NUMBER.split(recorded), _NUMBER.split(replayed)
    na, nb = _NUMBER.findall(recorded), _NUMBER.findall(replayed)
    if a == b and len(na) == len(nb):
        gap = max(abs(float(x) - float(y)) for x, y in zip(na, nb, strict=True))
        if gap <= NUMBER_TOLERANCE:
            return {"verdict": "rounding", "max_number_gap": gap}
        return {"verdict": "differs", "max_number_gap": gap}
    return {"verdict": "differs"}


def _environment_class() -> type:
    """``ReplayEnvironment`` is built on first use: importing ``abc_halo`` imports Halo."""
    from abc_halo.environment import AbcCodeEnvironment  # noqa: PLC0415

    class ReplayEnvironment(AbcCodeEnvironment):
        """``AbcCodeEnvironment`` that applies the episode's execution offset and records its timeline."""

        def __init__(self, *, recorder: TimelineRecorder, execution_offset_m: float, **kwargs: Any):
            super().__init__(**kwargs)
            self.recorder = recorder
            self.execution_offset_m = float(execution_offset_m)
            self.results: list[dict[str, Any]] = []
            self.backend: Any = None

        def _open_episode(self, ctx: dict[str, Any], executor: Any) -> Any:
            episode, obs, info = super()._open_episode(ctx, executor)
            env = episode.env
            if self.execution_offset_m > 0:
                # AbcCodeEnv.reset applies it right after the start state; nothing between draws from it.
                env.config = replace(env.config, execution_offset_m=self.execution_offset_m)
                env.backend.set_execution_offset(self.execution_offset_m, env.seed)
            self.backend = env.backend
            self.recorder.attach(env.backend)
            step = env.step

            def recorded_step(code: str) -> Any:
                self.recorder.turn += 1
                start = self.recorder.frame()
                out = step(code)
                o, _, terminated, truncated, info = out
                cell = info.get("cell") or {}
                self.results.append(
                    {
                        "feedback": o.feedback,
                        "status": o.cell_status,
                        "frames": [start, self.recorder.frame()],
                        "ended": bool(terminated or truncated),
                        "motions": len(cell.get("motions") or []),
                    }
                )
                return out

            env.step = recorded_step
            return episode, obs, info

    return ReplayEnvironment


def _load_env_config(contract: str) -> dict[str, Any]:
    import abc_halo.environment  # noqa: F401, PLC0415  registers abc_code
    from halo.entrypoints.eval_contract import TrainingContract  # noqa: PLC0415

    return TrainingContract.load(contract).env_config.to_env_config()


def replay_episode(source: EpisodeSource, contract: str, out: Path) -> dict[str, Any]:
    """Re-execute ``source`` and write its bundle under ``out``; returns ``episode.json``'s content."""
    from abc_halo.runtime import select_gl_backend  # noqa: PLC0415

    select_gl_backend()
    recorder = TimelineRecorder()
    env_config = {**_load_env_config(contract), "end_on_success": False}
    env = _environment_class()(
        recorder=recorder, execution_offset_m=source.execution_offset_m, **env_config
    )
    context = {
        "task": source.task,
        "seed": source.seed,
        "perturbation": source.perturbation,
        "sdk_profile": source.sdk_profile,
        **({"reset": source.reset} if source.reset else {}),
    }
    t0 = time.perf_counter()
    try:
        traj = env._reset_single("", context)
        reset_s = time.perf_counter() - t0
        scene_key = _scene_key(env.backend)
        scene = export_scene(env.backend.sim.model, out / "scenes" / scene_key, out / "assets")
        for turn in source.turns:
            step = env._step_single(traj, turn["reply"], {})
            if step.done:
                break
        grade = env._grade_episode(traj)
        outcome = traj.info.get("abc_outcome") or {}
    finally:
        env.close()
    wall_s = time.perf_counter() - t0
    episode_dir = out / "episodes" / source.id
    episode_dir.mkdir(parents=True, exist_ok=True)
    (episode_dir / "timeline.bin.gz").write_bytes(recorder.to_bytes())
    turns = []
    for i, turn in enumerate(source.turns):
        replayed = env.results[i] if i < len(env.results) else None
        plan, cell = split_reply(turn["reply"])
        events = [e for e in recorder.events if e.turn == i + 1]
        turns.append(
            {
                "turn": i + 1,
                "plan": plan,
                "cell": cell,
                "seen_images": _copy_images(turn["seen_images"], episode_dir, source),
                "recorded": {"status": turn["status"], "feedback": turn["feedback"]},
                "replayed": replayed
                and {"status": replayed["status"], "feedback": replayed["feedback"]},
                "comparison": compare_results(turn["feedback"], replayed["feedback"])
                if replayed
                else {"verdict": "not re-executed"},
                "frames": replayed["frames"] if replayed else None,
                "events": [
                    {"kind": e.kind, "start": e.start, "end": e.end, **e.detail} for e in events
                ],
            }
        )
    record = {
        "format": 1,
        "id": source.id,
        "task": source.task,
        "seed": source.seed,
        "perturbation": source.perturbation,
        "sdk_profile": source.sdk_profile,
        "execution_offset_m": source.execution_offset_m,
        "start": source.reset and {k: source.reset.get(k) for k in ("type", "difficulty")},
        "tags": source.tags,
        "instruction": source.instruction,
        "scene": f"scenes/{scene_key}",
        "timeline": {
            "file": "timeline.bin.gz",
            "frames": len(recorder.times),
            "nq": scene["nq"],
            "dtype": "float32",
            "layout": "times[n] then qpos[n][nq]",
        },
        "reset_images": _copy_images(source.reset_images, episode_dir, source),
        "turns": turns,
        "outcome": {
            "recorded": source.outcome,
            "replayed": {
                "improvement": float(grade.objective),
                **{
                    k: outcome.get(k)
                    for k in ("success", "terminal_reason", "done_message", "invalid_reason")
                },
            },
        },
        "replay": {
            "contract": Path(contract).name,
            "reset_s": round(reset_s, 2),
            "wall_s": round(wall_s, 2),
        },
        "bytes": {
            "timeline": (episode_dir / "timeline.bin.gz").stat().st_size,
            "scene_with_assets": scene["bytes"],
        },
    }
    (episode_dir / "episode.json").write_text(json.dumps(record, indent=1))
    return record


def _scene_key(backend: Any) -> str:
    from abc_rl.backend.snapshot import scene_key  # noqa: PLC0415

    return scene_key(backend).replace(":", "-")


def _copy_images(
    paths: list[dict[str, Any]], episode_dir: Path, source: EpisodeSource
) -> list[dict]:
    """The recorded frames the model saw, copied next to the episode (the truth, not a re-render)."""
    out = []
    for image in paths:
        src = source.image_root / image["path"]
        dst = episode_dir / "images" / Path(image["path"]).name
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        out.append({**image, "path": f"images/{dst.name}" if src.is_file() else None})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("episode_dir", type=Path, help="A trace directory: episode.json and images/.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--contract",
        default=str(Path(__file__).resolve().parents[2] / "configs/signal-v3-cap20.yaml"),
    )
    args = p.parse_args()
    record = replay_episode(read_episode(args.episode_dir), args.contract, args.out)
    verdicts = [t["comparison"]["verdict"] for t in record["turns"]]
    print(
        json.dumps(
            {
                "id": record["id"],
                "verdicts": verdicts,
                "outcome": record["outcome"],
                **record["replay"],
                "bytes": record["bytes"],
                "frames": record["timeline"]["frames"],
            }
        )
    )


if __name__ == "__main__":
    main()
