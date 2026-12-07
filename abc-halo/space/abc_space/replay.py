"""Re-execute a recorded episode through the harness and write the bundle the browser viewer plays.

The recorded replies go through ``AbcCodeEnvironment`` cell by cell, under the episode's contract and its
own settings (task, seed, perturbation, start state, training-time execution offset, success detector on or
off), while ``TimelineRecorder`` samples every control step. Each turn keeps the recorded result next to the
re-executed one with a verdict. Images are the recorded ones (what the model saw); their simulator times
come from the re-execution, which takes the same pictures at the same moments. Output under ``out``:

    scenes/<scene key>/{twin.mjb,scene.json}   assets/<hash>.{bin.gz,jpg,png}   (shared by episodes)
    episodes/<id>/{episode.json,timeline.bin.gz,images/...}
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .episodes import EpisodeSource
from .scene import export_scene
from .timeline import TimelineRecorder

_SPACE = Path(__file__).resolve().parents[1]
#: The contract every live episode and every teacher replay runs under (v3, silent 20-turn cap): the Space's
#: own copy, or the monorepo's when run from the checkout.
DEFAULT_CONTRACT = next(
    (
        p
        for p in (
            _SPACE / "contracts" / "signal-v3-cap20.yaml",
            _SPACE.parent / "configs" / "signal-v3-cap20.yaml",
        )
        if p.is_file()
    ),
    _SPACE / "contracts" / "signal-v3-cap20.yaml",
)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_FENCE = re.compile(r"```(?:python)?\s*\n")


def split_reply(text: str) -> tuple[str, str]:
    """(plan, cell) of an assistant reply: the text before the first code fence, and the code in it."""
    match = _FENCE.search(text)
    if match is None:
        return text.strip(), ""
    body = text[match.end() :]
    return text[: match.start()].strip(), body.split("```", 1)[0].rstrip()


def _decimals(number: str) -> int:
    return len(number.partition(".")[2])


def compare_results(recorded: str, replayed: str) -> dict[str, Any]:
    """``same``; ``rounding`` when only numbers differ, each by at most one unit of its last printed digit
    (a value printed as 1.3 here and 1.2 there); ``differs`` otherwise."""
    if recorded == replayed:
        return {"verdict": "same"}
    a, b = _NUMBER.split(recorded), _NUMBER.split(replayed)
    na, nb = _NUMBER.findall(recorded), _NUMBER.findall(replayed)
    if a != b or len(na) != len(nb):
        return {"verdict": "differs"}
    pairs = [(x, y) for x, y in zip(na, nb, strict=True) if x != y]
    gap = max(abs(float(x) - float(y)) for x, y in pairs)
    last_digit = all(
        abs(float(x) - float(y)) <= 10.0 ** -max(_decimals(x), _decimals(y)) + 1e-9
        for x, y in pairs
    )
    return {
        "verdict": "rounding" if last_digit else "differs",
        "max_number_gap": gap,
        "numbers": len(pairs),
    }


def message_text(content: Any) -> str:
    """A chat message's text without its image tags, as ``episodes`` reads recorded ones."""
    if isinstance(content, str):
        return content
    return "\n".join(
        p.get("text", "")
        for p in content or []
        if p.get("type") == "text" and not p.get("text", "").startswith("[image")
    )


def build_environment(
    recorder: TimelineRecorder,
    contract: Path,
    *,
    execution_offset_m: float = 0.0,
    end_on_success: bool | None = None,
) -> Any:
    """An ``AbcCodeEnvironment`` under ``contract`` that records its timeline into ``recorder``.

    Each executed cell appends ``{feedback, status, images, frames}`` to the environment's ``results``.
    """
    import abc_halo.environment  # noqa: PLC0415  registers abc_code; imports Halo
    from halo.entrypoints.eval_contract import TrainingContract  # noqa: PLC0415

    env_config = TrainingContract.load(str(contract)).env_config.to_env_config()
    if end_on_success is not None:
        env_config["end_on_success"] = end_on_success

    class RecordingEnvironment(abc_halo.environment.AbcCodeEnvironment):
        def _open_episode(self, ctx: dict[str, Any], executor: Any) -> Any:
            episode, obs, info = super()._open_episode(ctx, executor)
            env = episode.env
            if execution_offset_m > 0:
                # AbcCodeEnv.reset applies it right after the start state; nothing between draws from it.
                env.config = replace(env.config, execution_offset_m=execution_offset_m)
                env.backend.set_execution_offset(execution_offset_m, env.seed)
            self.backend = env.backend
            self.abc_env = env
            self.last_obs = obs
            self.reset_images = _image_meta(obs.images)
            recorder.attach(env.backend)
            step = env.step

            def recorded_step(code: str) -> Any:
                recorder.turn += 1
                start = recorder.frame()
                out = step(code)
                o, info = out[0], out[4]
                self.last_obs = o
                self.results.append(
                    {
                        "motion_lines": list((info.get("cell") or {}).get("motion_lines") or []),
                        "feedback": o.feedback,
                        "status": o.cell_status,
                        "images": _image_meta(o.images),
                        "frames": [start, recorder.frame()],
                    }
                )
                return out

            env.step = recorded_step
            return episode, obs, info

        def call_in_episode(self, fn: Any, *args: Any) -> Any:
            """Run ``fn`` on the episode's own thread, where its simulator and GL context live."""
            (episode,) = self._abc_episodes.values()
            return episode.executor.submit(fn, *args).result()

    env = RecordingEnvironment(**env_config)
    env.results = []
    return env


def _image_meta(images: Any) -> list[dict[str, Any]]:
    return [
        {"camera": im.camera, "label": im.label, "time_s": float(im.time_s), "array": im.array}
        for im in images
    ]


def _scene_key(backend: Any) -> str:
    from abc_rl.backend.snapshot import scene_key  # noqa: PLC0415

    return scene_key(backend).replace(":", "-")


def _write_images(
    recorded: list[dict[str, Any]] | None,
    replayed: list[dict[str, Any]],
    directory: Path,
    stem: str,
) -> list[dict[str, Any]]:
    """The images of one observation, saved in the bundle and timed by the re-execution.

    ``recorded`` is what the model saw (bytes or a file); ``None`` when the source kept no images, and the
    re-executed frames are written instead, marked ``source: re-executed``.
    """
    from PIL import Image  # noqa: PLC0415

    directory.mkdir(parents=True, exist_ok=True)
    out = []
    for k, image in enumerate(replayed if recorded is None else recorded):
        twin = replayed[k] if k < len(replayed) else {}
        name = f"{stem}_{k}_{image['camera']}.png"
        if recorded is None:
            Image.fromarray(image["array"]).save(directory / name)
        elif "bytes" in image:
            (directory / name).write_bytes(image["bytes"])
        else:
            shutil.copy2(image["file"], directory / name)
        out.append(
            {
                "camera": image["camera"],
                "label": image["label"],
                "time_s": image["time_s"]
                if image.get("time_s") is not None
                else twin.get("time_s"),
                "path": f"images/{name}",
                "source": "recorded" if recorded is not None else "re-executed",
                "matches_replay": twin.get("camera") == image["camera"]
                and twin.get("label") == image["label"],
            }
        )
    return out


def _check_stored_timeline(
    source: EpisodeSource, recorder: TimelineRecorder
) -> dict[str, Any] | None:
    """The re-executed timeline against the one the generator stored, when it stored one."""
    if source.stored_timeline is None:
        return None
    raw = gzip.decompress(source.stored_timeline.read_bytes())
    nq = len(recorder.qpos[0])
    stored = np.frombuffer(raw, dtype="<f4")
    n = stored.size // (nq + 1)
    stored_qpos = stored[n:].reshape(n, nq)
    replayed = np.stack(recorder.qpos).astype("<f4")
    if stored_qpos.shape != replayed.shape:
        return {"identical": False, "frames": [int(n), len(replayed)]}
    gap = float(np.abs(stored_qpos - replayed).max())
    return {"identical": gap == 0.0, "max_abs_qpos_gap": gap, "frames": int(n)}


def _token_counter() -> Any:
    """Exact Gemma 4 text token counts (the tokenizer at the revision the dataset is counted with), or None."""
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(
            "google/gemma-4-26B-A4B-it",
            revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
            local_files_only=True,
        )
    except Exception:  # no local tokenizer: the viewer shows no token counts
        return None
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def replay_episode(
    source: EpisodeSource, out: Path, contract: Path | None = None
) -> dict[str, Any]:
    """Re-execute ``source`` and write its bundle under ``out``; returns ``episode.json``'s content."""
    from abc_halo.runtime import select_gl_backend  # noqa: PLC0415

    select_gl_backend()
    contract = contract or source.contract or DEFAULT_CONTRACT
    recorder = TimelineRecorder()
    env = build_environment(
        recorder,
        contract,
        execution_offset_m=source.execution_offset_m,
        end_on_success=source.end_on_success,
    )
    context = {
        "task": source.task,
        "seed": source.seed,
        "perturbation": source.perturbation,
        "sdk_profile": source.sdk_profile,
        **({"max_physics_steps": source.max_physics_steps} if source.max_physics_steps else {}),
        **({"reset": source.reset} if source.reset else {}),
    }
    t0 = time.perf_counter()
    observations = []
    try:
        (episode_id,), (step0,) = env.reset([""], [context])
        reset_s = time.perf_counter() - t0
        scene_key = _scene_key(env.backend)
        instruction = (step0.trajectory.info.get("abc") or {}).get("instruction", "")
        scene = export_scene(env.backend.sim.model, out / "scenes" / scene_key, out / "assets")
        for turn in source.turns:
            (step,) = env.step([episode_id], [turn["reply"]])
            last = step.trajectory.messages[-1]
            observations.append(message_text(last.content) if last.role == "user" else None)
            if step.done:
                break
        trajectory = step.trajectory
        outcome = trajectory.info.get("abc_outcome") or {}
    finally:
        env.close()
    wall_s = time.perf_counter() - t0
    directory = out / "episodes" / source.id
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    (directory / "timeline.bin.gz").write_bytes(recorder.to_bytes())
    timeline_check = _check_stored_timeline(source, recorder)
    count = _token_counter()
    turns = []
    for i, turn in enumerate(source.turns):
        done = env.results[i] if i < len(env.results) else None
        plan, cell = split_reply(turn["reply"])
        if "feedback" in turn:
            recorded, replayed, compared_on = (
                turn["feedback"],
                done and done["feedback"],
                "cell result",
            )
        else:
            recorded = turn["observation"] or ""
            replayed = observations[i] if i < len(observations) else None
            compared_on = "observation"
        turns.append(
            {
                "turn": i + 1,
                "reply": turn["reply"],
                "plan": plan,
                "cell": cell,
                "status": done["status"] if done else turn["status"],
                "recorded": recorded,
                "replayed": replayed,
                "compared_on": compared_on,
                "comparison": compare_results(recorded, replayed)
                if replayed is not None
                else {"verdict": "not re-executed"},
                "frames": done["frames"] if done else None,
                "motion_lines": done["motion_lines"] if done else [],
                "images": _write_images(
                    turn["images"] if source.images_recorded else None,
                    done["images"] if done else [],
                    directory / "images",
                    f"t{i + 1:02d}",
                ),
                "events": [
                    {"kind": e.kind, "start": e.start, "end": e.end, **e.detail}
                    for e in recorder.events
                    if e.turn == i + 1
                ],
                "tokens": count
                and {"reply": count(turn["reply"]), "observation_text": count(recorded or "")},
            }
        )
    record = {
        "format": 2,
        "id": source.id,
        "origin": source.origin,
        "label": source.label,
        "task": source.task,
        "seed": source.seed,
        "perturbation": source.perturbation,
        "sdk_profile": source.sdk_profile,
        "execution_offset_m": source.execution_offset_m,
        "start": source.reset and {k: source.reset.get(k) for k in ("type", "difficulty")},
        "start_state": source.reset,
        "end_on_success": source.end_on_success,
        "tags": source.tags,
        "instruction": source.instruction or instruction,
        "scene": f"scenes/{scene_key}",
        "timeline": {"file": "timeline.bin.gz", "frames": len(recorder.times), "nq": scene["nq"]},
        "series": recorder.series(),
        "reset_images": _write_images(
            source.reset_images if source.images_recorded else None,
            env.reset_images,
            directory / "images",
            "t00",
        ),
        "images_recorded": source.images_recorded,
        "turns": turns,
        "outcome": {
            "recorded": source.outcome,
            "replayed": {
                "improvement": float(trajectory.total_reward),
                **{
                    k: outcome.get(k)
                    for k in ("success", "terminal_reason", "done_message", "invalid_reason")
                },
            },
        },
        "replay": {
            "timeline_vs_generator": timeline_check,
            "contract": Path(contract).name,
            "reset_s": round(reset_s, 2),
            "wall_s": round(wall_s, 2),
        },
        "bytes": {
            "timeline": (directory / "timeline.bin.gz").stat().st_size,
            "scene_with_assets": scene["bytes"],
        },
    }
    (directory / "episode.json").write_text(json.dumps(record, separators=(",", ":")))
    return record
