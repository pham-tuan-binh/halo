#!/usr/bin/env python
"""Activation memory of one GRPO image row against its length, on one GPU: Gemma-4-26B-A4B with Halo's own attention
patches (``apply_family_patches``: sdpa_flex_sliding, wide-head SDPA), a fresh LoRA r64/a128 on the language model's
attention (the RL config's), gradient checkpointing (reentrant, as the trainer), and per length one row of N tokens:
a prompt carrying IMAGES 640x480 frames (contract v3 keeps up to 24) padded with text, plus a 1,536-token completion
whose fp32 log-probs are summed and backpropagated, as the loss forward does (logits kept for the completion only).

The whole model sits on this one GPU (bf16, ~52 GB), so the absolute peak is a single-rank bound. What carries over to
the 6-rank ZeRO-3 run is the growth with length: activations are not sharded. Run inside the Halo container:

    python abc-halo/experiments/gemma-rl/memory_probe.py --lengths 8000 15000 20000 25000 30000 35000 41000 --out <json>
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from halo.model_loading.model_preparation import apply_family_patches
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

HUB, REV = "google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
COMPLETION = 1536


def _row(processor, length: int, images: int, rng: np.random.Generator) -> dict:
    frames = [
        Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)) for _ in range(images)
    ]
    image_token = processor.tokenizer.image_token
    text = " ".join([image_token] * images) + " look"
    enc = processor(text=[text], images=[frames], return_tensors="pt")
    ids = enc["input_ids"][0]
    filler = processor.tokenizer(" the gripper is above the red cube", add_special_tokens=False)[
        "input_ids"
    ]
    need = length - COMPLETION - len(ids)
    if need < 0:
        raise SystemExit(
            f"{images} images take {len(ids)} tokens, over the {length - COMPLETION} prompt budget"
        )
    pad = torch.tensor((filler * (need // len(filler) + 1))[:need])
    completion = torch.tensor(rng.integers(1000, 200000, COMPLETION))
    input_ids = torch.cat([ids, pad, completion])[None]
    image_id = processor.tokenizer.convert_tokens_to_ids(image_token)
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "pixel_values": enc["pixel_values"],
        "image_position_ids": enc["image_position_ids"],
        "mm_token_type_ids": (input_ids == image_id).long(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--lengths", type=int, nargs="+", required=True)
    p.add_argument("--images", type=int, default=24)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    config = AutoConfig.from_pretrained(HUB, revision=REV)
    attn = apply_family_patches(config, "sdpa") or "sdpa"
    model = AutoModelForImageTextToText.from_pretrained(
        HUB, revision=REV, dtype=torch.bfloat16, attn_implementation=attn, device_map="cuda"
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=64,
            lora_alpha=128,
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)",
            task_type="CAUSAL_LM",
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    model.train()
    processor = AutoProcessor.from_pretrained(HUB, revision=REV)
    rng = np.random.default_rng(0)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    results = {
        "attn_implementation": attn,
        "weights_gib": base / 2**30,
        "images": args.images,
        "rows": [],
    }
    print(json.dumps({k: v for k, v in results.items() if k != "rows"}), flush=True)
    for length in args.lengths:
        row = {
            k: v.to("cuda") if torch.is_tensor(v) else v
            for k, v in _row(processor, length, args.images, rng).items()
        }
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            out = model(**row, logits_to_keep=COMPLETION + 1)
            logits = out.logits[0, :-1].float()
            target = row["input_ids"][0, -COMPLETION:]
            logps = logits.log_softmax(-1).gather(-1, target[:, None])
            (-logps.mean()).backward()
            torch.cuda.synchronize()
            rec = {
                "length": length,
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                "activation_gib": round((torch.cuda.max_memory_allocated() - base) / 2**30, 2),
                "seconds": round(time.time() - t0, 1),
                "ok": True,
            }
        except torch.OutOfMemoryError as error:
            rec = {
                "length": length,
                "ok": False,
                "error": str(error)[:200],
                "seconds": round(time.time() - t0, 1),
            }
        model.zero_grad(set_to_none=True)
        out = logits = logps = None
        print(json.dumps(rec), flush=True)
        results["rows"].append(rec)
        if not rec["ok"]:
            break
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
