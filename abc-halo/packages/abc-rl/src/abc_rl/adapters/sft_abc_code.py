"""SFT rows for the ``abc_code`` Halo environment, in the exact prompts it sends at rollout time.

Each recorded episode (``episode.json`` with its images) is replayed through
``abc_halo.environment.AbcCodeEnvironment`` itself: a stand-in for ``AbcCodeEnv``
serves the recorded observations, and the environment's own ``reset``/``step``
build the system prompt, the user turns, the budget lines and the image-history
view. Row ``k`` is the request the environment would send before turn ``k``
(``EnvStep.observation``, i.e. ``observation_view`` of the trajectory) followed
by the recorded assistant reply, so training and rollout prompts cannot drift
apart. The environment is built from the same ``environment_kwargs`` and
``max_turns`` as the GRPO config that will continue from the warm start.

Rows follow Halo's SFT-VLM format (``agent-docs/data/dataset-formats.md``): one
conversation column holding OpenAI-style messages whose image parts are
``{"type": "image", "image": <path>}``, stored as a JSON string. The last
message of every row is the assistant turn being taught. Halo's VLM collator
trains every assistant turn of a row (``train_on_last_assistant_only`` is
refused on the VLM path), so the earlier assistant turns of row ``k`` are trained
again there; ``manifest.json`` reports that repetition.

Needs Halo importable (``abc-halo/.venv-halo`` or the Halo image).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import random
import re
import shutil
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from abc_harness.contract import ImageRef, Observation, RobotState
from PIL import Image

_DATA_URL = "data:image/png;base64,"
# Qwen3.5 vision tokens: one per 32x32 block after 2x2 merging of 16 px patches.
_PIXELS_PER_IMAGE_TOKEN = 32 * 32
_CHARS_PER_TOKEN = 4


def _array_key(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _observation(record: dict[str, Any], run_dir: Path) -> Observation:
    images = []
    for im in record.get("images") or []:
        array = np.asarray(Image.open(run_dir / im["path"]).convert("RGB"))
        images.append(
            ImageRef(
                camera=im["camera"],
                label=im.get("label", ""),
                time_s=float(im.get("time_s", 0.0)),
                path=im["path"],
                array=array,
                meta=im.get("meta") or {},
            )
        )
    return Observation(
        instruction=record["instruction"],
        turn=int(record["turn"]),
        feedback=record.get("feedback", ""),
        images=images,
        robot_state=RobotState.from_dict(record["robot_state"]),
        turns_remaining=int(record["turns_remaining"]),
        physics_steps_remaining=int(record["physics_steps_remaining"]),
        sdk_description=record.get("sdk_description", ""),
        cell_status=record.get("cell_status"),
    )


@dataclass
class _Config:
    sdk_profile: str


class ReplayEnv:
    """Serves one recorded episode where ``AbcCodeEnvironment`` expects an ``AbcCodeEnv``."""

    def __init__(self, run_dir: Path, episode: dict[str, Any]) -> None:
        self.run_dir = run_dir
        self.episode = episode
        self.config = _Config((episode.get("env_config") or {}).get("sdk_profile", "minimal"))
        self.turn = 0
        self.images: dict[str, str] = {}

    def _obs(self, record: dict[str, Any]) -> Observation:
        obs = _observation(record, self.run_dir)
        for im in obs.images:
            self.images[_array_key(im.array)] = im.path
        return obs

    def reset(self, task: str, seed: int, limits: Any) -> tuple[Observation, dict[str, Any]]:
        ep = self.episode
        if task != ep["task"] or int(seed) != int(ep["seed"]):
            raise ValueError(f"Expected {ep['task']!r} seed {ep['seed']}, got {task!r} seed {seed}")
        reset = ep["reset"]["observation"]
        obs = self._obs({**reset, "sdk_description": ep.get("sdk_description", "")})
        info = {
            "scene_config": ep.get("scene_config") or {},
            "backend_info": ep.get("backend_info") or {},
            "reset_reward": float(((ep.get("final") or {}).get("reset_reward")) or 0.0),
        }
        return obs, info

    def step(self, code: str) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        rec = self.episode["turns"][self.turn]
        if code.strip() != rec["input_cell"].strip():
            raise ValueError(f"Replayed cell {self.turn + 1} differs from the recorded one")
        self.turn += 1
        info = {"terminal_reason": rec.get("terminal_reason")}
        if rec.get("terminated") or rec.get("truncated"):
            info["final"] = self.episode.get("final") or {}
            info["diagnostics"] = {}
        return (
            self._obs(rec["observation_after"]),
            float(rec.get("reward") or 0.0),
            bool(rec.get("terminated")),
            bool(rec.get("truncated")),
            info,
        )

    def budgets(self) -> dict[str, Any]:
        b = self.episode["turns"][max(0, self.turn - 1)].get("budgets") or {}
        return {"physics_steps_remaining": b.get("physics_steps_remaining", 0), **b}

    def end_episode(self) -> dict[str, Any]:
        return {"final": self.episode.get("final") or {}, "terminal_reason": "truncated"}

    def close(self) -> None:
        pass


def build_replay_environment(
    environment_kwargs: dict[str, Any], max_turns: int, run_dir: Path, episode: dict
):
    """``AbcCodeEnvironment`` (same kwargs as the GRPO config) whose episode is the recording."""
    from abc_halo import environment as halo_env  # noqa: PLC0415  (needs Halo)

    from abc_rl.tasks import get_task  # noqa: PLC0415

    class _Replaying(halo_env.AbcCodeEnvironment):
        def _open_episode(self, ctx, executor):
            env = ReplayEnv(run_dir, episode)
            spec = get_task(str(ctx["task"]))
            obs, info = env.reset(spec.name, int(ctx["seed"]), None)
            dt = float(info["backend_info"].get("physics_dt_s") or 0.002)
            return (
                halo_env._Episode(env=env, executor=executor, task=spec, physics_dt_s=dt),
                obs,
                info,
            )

    return _Replaying(**{**environment_kwargs, "max_turns": max_turns})


def _parts(content: Any, images: dict[str, str], prefix: str) -> tuple[Any, list[str]]:
    """OpenAI ``image_url`` data URIs -> Halo ``{"type": "image", "image": path}`` parts."""
    if isinstance(content, str):
        return content, []
    out, used = [], []
    for part in content:
        if part.get("type") != "image_url":
            out.append({"type": "text", "text": part["text"]})
            continue
        url = part["image_url"]["url"]
        if not url.startswith(_DATA_URL):
            raise ValueError(f"Expected a PNG data URI, got {url[:40]!r}")
        array = np.asarray(
            Image.open(io.BytesIO(base64.b64decode(url[len(_DATA_URL) :]))).convert("RGB")
        )
        rel = images.get(_array_key(array))
        if rel is None:
            raise ValueError("An image in the prompt is not one of the episode's recorded images")
        out.append({"type": "image", "image": f"{prefix}/{rel}"})
        used.append(rel)
    return out, used


def episode_tags(episode: dict[str, Any]) -> dict[str, Any]:
    """Columns that let training mix rows: profile, task family, rung, preset, reading source."""
    first = ((episode.get("turns") or [{}])[0].get("policy_output") or {}).get("teacher") or {}
    meta = first.get("episode") or {}
    spec = episode.get("task_spec") or {}
    scene = episode.get("scene_config") or {}
    pert = scene.get("perturbation")
    return {
        "sdk_profile": (episode.get("env_config") or {}).get("sdk_profile"),
        "family": spec.get("family"),
        "rung": spec.get("rung") or "full",  # a catalogue task is the full task
        "perturbation": (pert.get("preset") if isinstance(pert, dict) else pert) or "none",
        # v2 traces carry no tag: their readings were noised at the measured scale.
        "reading_source": meta.get("reading_source", "noised"),
        "noise_scale": float(meta.get("noise_scale", 1.0)),
        "check_view": meta.get("check_view", "top"),
        "origin": "teacher",
        **(meta.get("tags") or {}),
    }


def episode_views(
    run_dir: str | Path,
    *,
    environment_kwargs: dict[str, Any],
    max_turns: int,
    image_prefix: str,
):
    """Yield ``(k, turn, messages, images_used)`` for every turn of a recorded episode: the
    request the environment sends before turn ``k`` (image parts as file paths), replayed
    through ``AbcCodeEnvironment`` itself."""
    run_dir = Path(run_dir)
    episode = json.loads((run_dir / "episode.json").read_text())
    # The replay must reach every recorded turn: an episode generated under a longer silent cap
    # than the contract's (teacher-v6: 20) would otherwise be cut at the contract's max_turns.
    env = build_replay_environment(
        environment_kwargs, max(max_turns, len(episode["turns"])), run_dir, episode
    )
    ctx = {
        "task": episode["task"],
        "seed": episode["seed"],
        "perturbation": (episode.get("options") or {}).get("perturbation"),
        "sdk_profile": (episode.get("env_config") or {}).get("sdk_profile") or env.sdk_profile,
    }
    ids, steps = env.reset([episode["instruction"]], [ctx])
    eid, step = ids[0], steps[0]
    try:
        for k, turn in enumerate(episode["turns"]):
            reply = (turn.get("policy_output") or {}).get("raw_text")
            if not reply:
                raise ValueError(f"Turn {turn['turn']} of {run_dir} has no recorded reply")
            images = env._abc_episodes[env._trajectories[eid].info["abc_episode"]].env.images
            messages, used = [], []
            for m in step.observation:
                content, u = _parts(m["content"], images, image_prefix)
                messages.append({"role": m["role"], "content": content})
                used += u
            yield k, turn, messages, used
            if k + 1 < len(episode["turns"]):
                step = env.step([eid], [reply])[0]
    finally:
        env.cleanup([eid])
        env.close()


def reset_view(
    run_dir: str | Path,
    *,
    environment_kwargs: dict[str, Any],
    max_turns: int,
    image_prefix: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The first request of a recorded episode (system prompt and the reset observation)."""
    run_dir = Path(run_dir)
    episode = json.loads((run_dir / "episode.json").read_text())
    env = build_replay_environment(environment_kwargs, max_turns, run_dir, episode)
    ctx = {
        "task": episode["task"],
        "seed": episode["seed"],
        "sdk_profile": (episode.get("env_config") or {}).get("sdk_profile") or env.sdk_profile,
    }
    ids, steps = env.reset([episode["instruction"]], [ctx])
    try:
        images = env._abc_episodes[env._trajectories[ids[0]].info["abc_episode"]].env.images
        messages, used = [], []
        for m in steps[0].observation:
            content, u = _parts(m["content"], images, image_prefix)
            messages.append({"role": m["role"], "content": content})
            used += u
    finally:
        env.cleanup(ids)
        env.close()
    return messages, used


_COORD_PATTERNS = (
    re.compile(r"\(\s*-?\d{1,4}\s*,\s*-?\d{1,4}\s*\)"),
    re.compile(r"\b([xyuv])=-?\d{1,4}"),
)


def redact_coordinates(text: str) -> str:
    """Image coordinates stated in ``text`` replaced by a neutral token (anti-copying)."""
    text = _COORD_PATTERNS[0].sub("(…)", text)
    return _COORD_PATTERNS[1].sub(lambda m: f"{m.group(1)}=…", text)


#: An image reading stated in a reply: ``(412, 263)`` or ``x=412, y=263``.
_STATED_READING = re.compile(
    r"\(\s*-?\d{1,4}\s*,\s*-?\d{1,4}\s*\)|x\s*=\s*-?\d{1,4}\s*,\s*y\s*=\s*-?\d{1,4}"
)
#: The text ``AbcCodeEnvironment`` puts where it dropped an older turn's image.
_OMITTED_IMAGE = "(image omitted from older turns)"


#: The teacher's stop on the last turn: it relies on the turn count, which contract v3 hides.
LAST_TURN_STOP = "This is the last turn"


def unseen_image_readings(messages: Sequence[dict[str, Any]]) -> list[int]:
    """Indices of assistant turns that state an image reading although the user turn they answer
    holds no image or had one dropped: trained, such a turn teaches coordinates from text alone."""
    bad = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or not _STATED_READING.search(
            str(m["content"]).split("```")[0]
        ):
            continue
        user = next(
            (messages[j] for j in range(i - 1, -1, -1) if messages[j]["role"] == "user"), None
        )
        content = [] if user is None or isinstance(user["content"], str) else user["content"]
        has_image = any(p.get("type") == "image" for p in content)
        dropped = any(p.get("text") == _OMITTED_IMAGE for p in content)
        if not has_image or dropped:
            bad.append(i)
    return bad


def episode_rows(
    run_dir: str | Path,
    *,
    environment_kwargs: dict[str, Any],
    max_turns: int,
    image_prefix: str,
    history_redaction: float = 0.0,
    seed: int = 0,
    full_episode: bool = False,
) -> tuple[list[dict[str, Any]], set[str]]:
    """One row per assistant turn of a recorded teacher episode (``full_episode``: one row, the
    whole episode, for a contract whose history keeps every image, where each per-turn row is a
    prefix of the last); returns rows and image paths used.

    With ``history_redaction`` p, each row (independently, probability p) has the image
    coordinates its earlier assistant turns stated replaced by ``(…)``, so the turn being
    taught cannot copy them and must read the current image. Halo's VLM SFT trains every
    assistant turn of a row, the redacted history turns included.
    """
    run_dir = Path(run_dir)
    episode = json.loads((run_dir / "episode.json").read_text())
    tags = episode_tags(episode)
    rows, used_all = [], set()
    n_turns = len(episode["turns"])
    if environment_kwargs.get("show_turn_budget") is False:
        # Without a turn count the model cannot know a turn is the last: drop that stop.
        n_turns = next(
            (
                k
                for k, t in enumerate(episode["turns"])
                if LAST_TURN_STOP in ((t.get("policy_output") or {}).get("raw_text") or "")
            ),
            n_turns,
        )
    for k, turn, messages, used in episode_views(
        run_dir,
        environment_kwargs=environment_kwargs,
        max_turns=max_turns,
        image_prefix=image_prefix,
    ):
        if k >= n_turns:
            break
        reply = turn["policy_output"]["raw_text"]
        rng = random.Random(f"{seed}:{run_dir.name}:{k}")
        redacted = bool(history_redaction) and k > 0 and rng.random() < history_redaction
        if redacted:
            for m in messages:
                if m["role"] == "assistant" and isinstance(m["content"], str):
                    m["content"] = redact_coordinates(m["content"])
        messages.append({"role": "assistant", "content": reply})
        used_all |= set(used)
        if full_episode and k + 1 < n_turns:
            continue
        replies = sum(m["role"] == "assistant" for m in messages)
        if full_episode and replies != k + 1:
            raise ValueError(
                f"Row of {run_dir.name} holds {replies} replies for {k + 1} recorded turns"
            )
        n_images = sum(
            1
            for m in messages
            if not isinstance(m["content"], str)
            for p in m["content"]
            if p["type"] == "image"
        )
        chars = sum(
            len(m["content"])
            if isinstance(m["content"], str)
            else sum(len(p.get("text", "")) for p in m["content"])
            for m in messages
        )
        h, w = environment_kwargs.get("image_size", (480, 640))
        rows.append(
            {
                "messages": json.dumps(messages),
                "id": f"{run_dir.name}-t{k + 1:02d}",
                "episode": run_dir.name,
                "task": episode["task"],
                "seed": int(episode["seed"]),
                "turn": k + 1,
                "row_kind": "episode",
                **tags,
                "history_redaction": history_redaction,
                "redacted": redacted,
                "phase": ((turn.get("policy_output") or {}).get("teacher") or {}).get("phase"),
                "n_assistant": sum(m["role"] == "assistant" for m in messages),
                "n_images": n_images,
                "unseen_image_readings": len(unseen_image_readings(messages)),
                "tokens_est": chars // _CHARS_PER_TOKEN
                + n_images * h * w // _PIXELS_PER_IMAGE_TOKEN,
            }
        )
    return rows, used_all


def full_history_rows(
    rows: Sequence[dict[str, Any]],
    *,
    system_fn: Any,
    user_text_fn: Any,
    contract: str,
    image_size: Sequence[int] = (480, 640),
) -> list[dict[str, Any]]:
    """One full-history row per episode rebuilt from per-turn rows rendered under a contract
    that dropped older images: the row of turn t holds user turn t with all its images and the
    unredacted reply t. ``system_fn`` and ``user_text_fn`` rewrite the system and user text
    for the target contract; a teacher stop that relies on the turn count is dropped."""
    by_episode: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_episode.setdefault(row["episode"], []).append(row)
    out = []
    for episode, group in by_episode.items():
        group.sort(key=lambda r: int(r["turn"]))
        turns = [int(r["turn"]) for r in group]
        if turns != list(range(1, len(group) + 1)):
            raise ValueError(f"Episode {episode} has turns {turns}, expected 1..{len(group)}")
        first = json.loads(group[0]["messages"])
        messages = [{"role": "system", "content": system_fn(first[0]["content"])}]
        for row in group:
            msgs = json.loads(row["messages"])
            user, reply = msgs[-2], msgs[-1]
            if user["role"] != "user" or reply["role"] != "assistant":
                raise ValueError(f"Row {row['id']} does not end with a user turn and its reply")
            if LAST_TURN_STOP in reply["content"]:
                break
            content = user["content"]
            if isinstance(content, str):
                content = user_text_fn(content)
            else:
                content = [
                    {**p, "text": user_text_fn(p["text"])} if p.get("type") == "text" else p
                    for p in content
                ]
            messages += [{"role": "user", "content": content}, reply]
        if len(messages) < 3:
            continue
        last = group[len(messages) // 2 - 1]
        n_images = sum(
            1
            for m in messages
            if not isinstance(m["content"], str)
            for p in m["content"]
            if p["type"] == "image"
        )
        chars = sum(
            len(m["content"])
            if isinstance(m["content"], str)
            else sum(len(p.get("text", "")) for p in m["content"])
            for m in messages
        )
        out.append(
            {
                **last,
                "messages": json.dumps(messages),
                "id": episode,
                "redacted": False,
                "history_redaction": 0.0,
                "n_assistant": sum(m["role"] == "assistant" for m in messages),
                "n_images": n_images,
                "unseen_image_readings": len(unseen_image_readings(messages)),
                "turn": sum(m["role"] == "assistant" for m in messages),
                "tokens_est": chars // _CHARS_PER_TOKEN
                + n_images * int(image_size[0]) * int(image_size[1]) // _PIXELS_PER_IMAGE_TOKEN,
                "contract": contract,
                "rendered_from": "per-turn rows",
            }
        )
    return out


def _episode_job(
    job: tuple[str, str, str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Worker: one episode's rows, its images copied under ``<out_dir>/images/<episode>``."""
    run_dir, out_dir, root, kw = Path(job[0]), Path(job[1]), job[2], job[3]
    prefix = f"images/{run_dir.name}"
    rows, used = episode_rows(run_dir, image_prefix=f"{root}/{prefix}", **kw)
    for rel in used:
        target = out_dir / prefix / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run_dir / rel, target)
    return rows, used


def write_rows(
    run_dirs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    environment_kwargs: dict[str, Any],
    max_turns: int,
    file_name: str = "train.jsonl",
    image_root: str | None = None,
    history_redaction: float = 0.0,
    workers: int = 1,
    full_episode: bool = False,
    require_seen_images: bool = False,
) -> dict[str, Any]:
    """Write ``<out_dir>/<file_name>`` and copy every referenced image under ``<out_dir>/images``.

    ``workers`` processes replay episodes in parallel; rows keep the order of ``run_dirs``.

    Image parts name ``<image_root>/images/<episode>/...``; ``image_root`` defaults to the
    absolute ``out_dir`` (``abc-halo/infra/sft/relocate_rows.py`` moves rows to another root).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = image_root or str(out_dir.resolve())
    stats = {"episodes": 0, "rows": 0, "images": 0, "tokens_est": [], "assistant_turns_in_rows": 0}
    jobs = [
        (
            str(d),
            str(out_dir),
            root,
            {
                "environment_kwargs": environment_kwargs,
                "max_turns": max_turns,
                "history_redaction": history_redaction,
                "full_episode": full_episode,
            },
        )
        for d in run_dirs
    ]
    unseen = {"rows": 0, "turns": 0}
    lengths: dict[str, list[int]] = {"tokens_est": [], "n_images": []}
    with open(out_dir / file_name, "w") as f, ProcessPoolExecutor(max(1, workers)) as pool:
        for rows, used in pool.map(_episode_job, jobs, chunksize=4):
            for row in rows:
                unseen["rows"] += bool(row["unseen_image_readings"])
                unseen["turns"] += row["unseen_image_readings"]
                lengths["tokens_est"].append(row["tokens_est"])
                lengths["n_images"].append(row["n_images"])
                f.write(json.dumps(row) + "\n")
                stats["tokens_est"].append(row["tokens_est"])
                stats["assistant_turns_in_rows"] += row["n_assistant"]
            stats["episodes"] += 1
            stats["rows"] += len(rows)
            stats["images"] += len(used)
    tokens = stats.pop("tokens_est")
    stats["tokens_est"] = {
        "total": int(sum(tokens)),
        "max_row": int(max(tokens, default=0)),
        "mean_row": int(round(sum(tokens) / len(tokens))) if tokens else 0,
    }
    stats["unseen_image_readings"] = unseen
    stats["row_lengths"] = {
        k: {
            "median": int(np.median(v)) if v else 0,
            "p95": int(np.quantile(v, 0.95)) if v else 0,
            "max": int(max(v, default=0)),
        }
        for k, v in lengths.items()
    }
    stats["full_episode_rows"] = full_episode
    if require_seen_images and unseen["turns"]:
        raise ValueError(
            f"{unseen['turns']} trained turns in {unseen['rows']} rows state an image reading "
            "without that image in the row; render with a contract that keeps every image"
        )
    # Each row trains all its assistant turns; per-turn rows: distinct turns = rows.
    distinct = stats["assistant_turns_in_rows"] if full_episode else stats["rows"]
    stats["assistant_turn_repetition"] = round(
        stats["assistant_turns_in_rows"] / max(1, distinct), 3
    )
    return stats
