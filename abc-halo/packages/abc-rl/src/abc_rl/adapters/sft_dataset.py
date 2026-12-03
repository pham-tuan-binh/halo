"""Supervised fine-tuning rows from recorded episodes, in the VLM policy's own prompt format.

Each turn of an episode becomes one row: ``prompt`` is the OpenAI chat
conversation the VLM policy would send before that turn (system prompt, every
earlier observation and reply, the image history cap), ``completion`` is one
assistant message with a brief plan and one ``python`` block holding the cell
that was executed. The prompt is not rebuilt here: the recorded observations
are fed back through ``VLMPolicy`` with a client that answers with the
recorded replies, and the requests it makes are the rows, so training and
inference prompts cannot drift apart.

Images are file references relative to the output directory
(``images/<parent dir>/<run dir>/<file>.png``), copied next to ``train.jsonl``. Replies of a
scripted policy are the bare cell; the plan is the cell's leading comment
block. Replies of a VLM policy are kept verbatim. Turns that needed a re-ask
are not converted.

    python -m abc_rl.adapters.sft_dataset runs/a runs/b --out runs/posttrain/data/train.jsonl
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from abc_harness.contract import ImageRef, Observation, RobotState

from abc_rl.adapters.mock import MockChatClient
from abc_rl.adapters.openai_compat import OpenAICompatChatClient
from abc_rl.policies.vlm import VLMConfig, VLMPolicy, extract_code

_DATA_URL_PREFIX = "data:image/png;base64,"
# Token estimate for the manifest: 4 characters per text token, and one token
# per 32x32 pixel block (Qwen-style 16 px patches merged 2x2).
_CHARS_PER_TOKEN = 4
_PIXELS_PER_IMAGE_TOKEN = 32 * 32


@dataclass(frozen=True)
class EpisodeRows:
    """Rows of one episode and the manifest entry that describes them."""

    rows: list[dict[str, Any]]
    manifest: dict[str, Any]


def observation_from_dict(d: dict[str, Any]) -> Observation:
    """Rebuild an Observation from its trace record; images keep their relative paths."""
    images = [
        ImageRef(
            camera=im["camera"],
            label=im.get("label", ""),
            time_s=float(im.get("time_s", 0.0)),
            path=im.get("path"),
            meta=im.get("meta") or {},
        )
        for im in d.get("images") or []
    ]
    return Observation(
        instruction=d["instruction"],
        turn=int(d["turn"]),
        feedback=d.get("feedback", ""),
        images=images,
        robot_state=RobotState.from_dict(d["robot_state"]),
        turns_remaining=int(d["turns_remaining"]),
        physics_steps_remaining=int(d["physics_steps_remaining"]),
        sdk_description=d.get("sdk_description", ""),
        cell_status=d.get("cell_status"),
    )


def plan_from_cell(cell: str) -> str:
    """The cell's leading comment block as one paragraph, or a generic line."""
    lines = []
    for line in cell.splitlines():
        stripped = line.strip()
        if not stripped.startswith("#"):
            break
        lines.append(stripped.lstrip("#").strip())
    plan = " ".join(text for text in lines if text)
    return plan or "Run the next step and print what to check."


def assistant_reply(turn: dict[str, Any]) -> str:
    """The training target for one turn: a recorded VLM reply, or plan plus fenced cell."""
    cell = turn["input_cell"]
    raw = (turn.get("policy_output") or {}).get("raw_text") or ""
    extracted = extract_code(raw).code
    if extracted is not None and raw != cell and extracted.strip() == cell.strip():
        return raw
    return f"{plan_from_cell(cell)}\n\n```python\n{cell.rstrip()}\n```"


def _episode_observations(episode: dict[str, Any]) -> list[dict[str, Any]]:
    """Observation records in the order the policy saw them: reset, then after each cell."""
    observations = [episode["reset"]["observation"]]
    observations += [turn["observation_after"] for turn in episode["turns"][:-1]]
    return observations


def _image_index(run_dir: Path, episode: dict[str, Any]) -> dict[str, str]:
    """sha256 of each recorded PNG to its path relative to the run directory."""
    index: dict[str, str] = {}
    for record in _episode_observations(episode):
        for image in record.get("images") or []:
            path = image.get("path")
            if path and (run_dir / path).exists():
                index[hashlib.sha256((run_dir / path).read_bytes()).hexdigest()] = path
    return index


def _with_file_refs(
    messages: list[dict[str, Any]], index: dict[str, str], prefix: str
) -> tuple[list[dict[str, Any]], set[str]]:
    """Replace PNG data URLs by ``<prefix>/<recorded path>``; return the paths used."""
    used: set[str] = set()
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            continue
        for part in content:
            if part.get("type") != "image_url":
                continue
            url = part["image_url"]["url"]
            if not url.startswith(_DATA_URL_PREFIX):
                raise ValueError(f"Expected a PNG data URL, got {url[:40]!r}")
            digest = hashlib.sha256(base64.b64decode(url[len(_DATA_URL_PREFIX) :])).hexdigest()
            if digest not in index:
                raise ValueError(f"Image with sha256 {digest[:12]} is not in the episode images")
            part["image_url"]["url"] = f"{prefix}/{index[digest]}"
            used.add(index[digest])
    return messages, used


def _estimate_tokens(messages: list[dict[str, Any]], pixels_per_image: int) -> int:
    chars = 0
    images = 0
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            chars += len(content)
            continue
        for part in content:
            if part.get("type") == "image_url":
                images += 1
            else:
                chars += len(part.get("text", ""))
    return chars // _CHARS_PER_TOKEN + images * pixels_per_image // _PIXELS_PER_IMAGE_TOKEN


def episode_rows(run_dir: str | Path, *, config: VLMConfig | None = None) -> EpisodeRows:
    """Convert one recorded episode into SFT rows by replaying it through VLMPolicy."""
    run_dir = Path(run_dir)
    episode = json.loads((run_dir / "episode.json").read_text())
    turns = episode["turns"]
    run_id = episode.get("run_id") or run_dir.name
    # Batch runs reuse run ids such as "seed005"; the parent directory keeps image paths unique.
    image_prefix = f"images/{run_dir.resolve().parent.name}/{run_dir.name}"
    for turn in turns:
        if (turn.get("policy_output") or {}).get("reasked"):
            raise ValueError(f"Turn {turn['turn']} of {run_id!r} needed a re-ask; not converted")
    replies = [assistant_reply(turn) for turn in turns]
    client = MockChatClient(replies, model="replay")
    base = config or VLMConfig()
    policy = VLMPolicy(client, VLMConfig(**{**base.to_dict(), "image_dir": str(run_dir)}))
    records = _episode_observations(episode)
    policy.reset(observation_from_dict(records[0]))
    for record, turn in zip(records, turns, strict=True):
        code = policy.act(observation_from_dict(record))
        if code is None or code.strip() != turn["input_cell"].strip():
            raise ValueError(
                f"Replayed cell of turn {turn['turn']} in {run_id!r} differs from the recorded one"
            )
    index = _image_index(run_dir, episode)
    encoder = OpenAICompatChatClient("replay", image_format="png")
    height_px, width_px = (episode.get("env_config") or {}).get("image_size") or (480, 640)
    rows = []
    images_used: set[str] = set()
    for call, reply, turn in zip(client.calls, replies, turns, strict=True):
        prompt, used = _with_file_refs(
            encoder.to_provider(call["system"], call["messages"]), index, image_prefix
        )
        images_used |= used
        completion = [{"role": "assistant", "content": reply}]
        rows.append(
            {
                "prompt": prompt,
                "completion": completion,
                "task": episode["task"],
                "seed": episode["seed"],
                "run_id": run_id,
                "turn": int(turn["turn"]),
                "prompt_tokens_est": _estimate_tokens(prompt, height_px * width_px),
                "completion_tokens_est": len(reply) // _CHARS_PER_TOKEN,
            }
        )
    summary = episode.get("summary") or {}
    manifest = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "task": episode["task"],
        "seed": episode["seed"],
        "policy": (episode.get("policy") or {}).get("name"),
        "success": summary.get("success"),
        "handover_verdict": summary.get("handover_verdict"),
        "n_rows": len(rows),
        "image_prefix": image_prefix,
        "images": sorted(images_used),
        "max_prompt_tokens_est": max((r["prompt_tokens_est"] for r in rows), default=0),
    }
    return EpisodeRows(rows, manifest)


def write_dataset(
    run_dirs: Sequence[str | Path], out_path: str | Path, *, config: VLMConfig | None = None
) -> dict[str, Any]:
    """Write ``out_path`` (JSONL), its images, and ``manifest.json`` next to it."""
    out_path = Path(out_path)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = []
    n_rows = 0
    tokens = []
    with open(out_path, "w") as f:
        for run_dir in run_dirs:
            converted = episode_rows(run_dir, config=config)
            for row in converted.rows:
                f.write(json.dumps(row) + "\n")
                tokens.append(row["prompt_tokens_est"] + row["completion_tokens_est"])
            n_rows += len(converted.rows)
            target = out_dir / converted.manifest["image_prefix"]
            for rel in converted.manifest.pop("images"):
                (target / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(run_dir) / rel, target / rel)
            episodes.append(converted.manifest)
            print(
                f"episode run_id={converted.manifest['run_id']} rows={len(converted.rows)} "
                f"max_prompt_tokens_est={converted.manifest['max_prompt_tokens_est']}"
            )
    manifest = {
        "format": "abc-rl-sft/1",
        "file": out_path.name,
        "n_episodes": len(episodes),
        "n_rows": n_rows,
        "seeds": sorted({(e["task"], e["seed"]) for e in episodes}),
        "tokens_est": {
            "total": sum(tokens),
            "max_row": max(tokens, default=0),
            "mean_row": round(sum(tokens) / len(tokens)) if tokens else 0,
        },
        "vlm_config": (config or VLMConfig()).to_dict(),
        "episodes": episodes,
    }
    (out_dir / f"{out_path.stem}_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"dataset path={out_path} episodes={len(episodes)} rows={n_rows}")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", help="directories with episode.json")
    parser.add_argument("--out", required=True, help="output JSONL path")
    args = parser.parse_args(argv)
    write_dataset(args.run_dirs, args.out)


if __name__ == "__main__":
    main()
