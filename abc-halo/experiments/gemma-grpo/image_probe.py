#!/usr/bin/env python
"""Do the observation images reach Gemma 4 in the trainer's image rows, as the engine saw them?

For each of N abc_code rows, the served model samples one turn on the reset observation (vLLM chat completions with
prompt ids and sampled log-probs, T=1, top_p=1, so processed and raw log-probs agree). Halo's own row builder
(``resolve_image_row_family`` + ``build_turn_images``) rebuilds the turn's images, which also checks the engine's
placeholder count against the trainer's processor. The model then scores the sampled tokens four ways:

    real    the turn's images, its mm_token_type_ids (image tokens attend each other, as the checkpoint declares)
    causal  the same images, mm_token_type_ids zeroed (plain causal attention over the image tokens)
    blank   every image replaced by a black frame of the same size (same placeholders)
    none    no image keys (the placeholders' embeddings only)

and reports the mean |trainer - engine| log-prob per sampled token for each. Images reach the model when ``real`` is
far below ``blank`` and ``none``; ``real`` vs ``causal`` says which attention the engine runs over image tokens.
Run inside the Halo container with the server up, from the checkout root:

    python abc-halo/experiments/gemma-grpo/image_probe.py --config <grpo config> --rows <train.jsonl> --n 4 \
        --url http://localhost:8000 --out <result.json>
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import abc_halo.environment  # noqa: F401  registers abc_code
import requests
import torch
import yaml
from halo.data.vlm_render import decode_image
from halo.environments.episodes.image_parts import compact_trajectory_images, request_image_ids
from halo.environments.episodes.messages import Message
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.engine_wire import build_payload, turn_from_chat_completion
from halo.trainers.grpo.environmental.turn_images import (
    PIXEL_VALUES_KEY,
    TOKEN_TYPES_KEY,
    build_turn_images,
    resolve_image_row_family,
    stack_turn_images,
)
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

VARIANTS = ("real", "causal", "blank", "none")


def _score(model, ids: list[int], keep: int, images: dict | None) -> torch.Tensor:
    """Log-probs of the last ``keep`` of ``ids`` under ``model``, given ``images``' batch keys."""
    input_ids = torch.tensor([ids], device=model.device)
    inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    inputs |= {
        key: value.to(model.device)
        for key, value in (images or {}).items()
        if torch.is_tensor(value)
    }
    with torch.no_grad():
        logits = model(**inputs, logits_to_keep=keep + 1).logits[0, :-1].float()
    return logits.log_softmax(-1).gather(-1, input_ids[0, -keep:, None])[:, 0].cpu()


def _variants(
    family, trajectory, assistant, ids: list[int], prompt_ids: list[int]
) -> dict[str, dict | None]:
    """The four image inputs of one turn row. Raises where the engine's placeholder count is not the processor's."""
    images = build_turn_images(family, trajectory, assistant, prompt_ids, {})
    real = stack_turn_images([images], torch.tensor([ids]), family)
    black = [
        Image.new("RGB", decode_image(trajectory.images[i]).size)
        for i in assistant.prompt_image_ids
    ]
    blank = family.build_images(black)
    if not torch.equal(blank.grid, images.grid):
        raise SystemExit("a black frame of the same size took another patch layout")
    return {
        "real": real,
        "causal": {**real, TOKEN_TYPES_KEY: torch.zeros_like(real[TOKEN_TYPES_KEY])},
        "blank": {**real, PIXEL_VALUES_KEY: blank.pixel_values},
        "none": None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    hub, revision = cfg["model_name_or_path"], cfg.get("model_revision")
    env = build_environment(
        cfg["environment_type"], {"max_turns": cfg["max_turns"], **cfg["environment_kwargs"]}
    )
    processor = AutoProcessor.from_pretrained(hub, revision=revision)
    model = AutoModelForImageTextToText.from_pretrained(
        hub, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    ).eval()
    family = resolve_image_row_family(model, processor.image_processor)
    served = requests.get(f"{args.url}/v1/models", timeout=30).json()["data"][0]["id"]
    rollout = RolloutConfig(
        capture_token_ids=True,
        model_name=served,
        max_tokens=args.max_tokens,
        temperature=1.0,
        top_p=1.0,
    )
    results = []
    for line in Path(args.rows).read_text().splitlines()[: args.n]:
        row = json.loads(line)
        context = {key: row[key] for key in cfg["context_fields"] if key in row}
        _, (step,) = env.reset([row["prompt"]], [context])
        messages = step.observation
        response = requests.post(
            f"{args.url}/v1/chat/completions", json=build_payload(messages, rollout), timeout=600
        )
        response.raise_for_status()
        turn = turn_from_chat_completion(response.json(), rollout)
        trajectory = copy.deepcopy(step.trajectory)
        compact_trajectory_images(trajectory)
        assistant = Message.assistant(turn.text, prompt_image_ids=request_image_ids(messages))
        ids, keep = turn.prompt_token_ids + turn.token_ids, len(turn.token_ids)
        engine = torch.tensor(turn.token_logprobs)
        variants = _variants(family, trajectory, assistant, ids, turn.prompt_token_ids)
        record = {
            "task": row.get("task"),
            "seed": row.get("seed"),
            "images": len(assistant.prompt_image_ids),
            "placeholders": sum(1 for t in turn.prompt_token_ids if t == family.image_token_id),
            "prompt_tokens": len(turn.prompt_token_ids),
            "sampled_tokens": keep,
            "mean_abs_logprob_gap": {
                name: float((_score(model, ids, keep, images) - engine).abs().mean())
                for name, images in variants.items()
            },
        }
        print(json.dumps(record), flush=True)
        results.append(record)
    env.close()
    tokens = sum(r["sampled_tokens"] for r in results)
    summary = {
        name: sum(r["mean_abs_logprob_gap"][name] * r["sampled_tokens"] for r in results) / tokens
        for name in VARIANTS
    }
    Path(args.out).write_text(
        json.dumps({"rows": results, "token_weighted_gap": summary}, indent=1)
    )
    print(json.dumps({"token_weighted_gap": summary}))


if __name__ == "__main__":
    main()
