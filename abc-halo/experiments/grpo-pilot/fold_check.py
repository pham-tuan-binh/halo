#!/usr/bin/env python
"""How much of a LoRA update survives the fold into bf16 weights (what the rollout engine is sent).

    python abc-halo/experiments/grpo-pilot/fold_check.py <checkpoint dir> [--revision REV] [--every 4]

For each adapted weight W (bf16 base) with update d = (B @ A) * alpha / r, the engine gets
bf16(W + d) (Halo's sync folds as PEFT's merge_adapter does). Reports, pooled over the modules read:
|d|/|W|, the share of elements whose bf16 value changes, |e|/|d| and cos(e, d) for e = bf16(W + d) - W,
and the projection <e, d>/|d|^2 (the share of the update that reaches the engine along its direction).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--revision", default=None)
    p.add_argument("--every", type=int, default=4, help="read every n-th adapted module")
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    cfg = json.loads((args.checkpoint / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    base = Path(snapshot_download(cfg["base_model_name_or_path"], revision=args.revision,
                                  allow_patterns=["*.json", "*.safetensors"]))
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    adapter = safe_open(args.checkpoint / "adapter_model.safetensors", "pt")
    a_keys = sorted(k for k in adapter.keys() if ".lora_A." in k)[:: args.every]
    tot = {"dd": 0.0, "ww": 0.0, "ee": 0.0, "ed": 0.0, "changed": 0, "n": 0}
    for ak in a_keys:
        d = adapter.get_tensor(ak.replace("lora_A", "lora_B")).float() @ adapter.get_tensor(ak).float() * scale
        name = ak.split("base_model.model.", 1)[1].replace(".lora_A.weight", ".weight")
        w16 = safe_open(base / index[name], "pt").get_tensor(name)
        w = w16.float()
        e = (w + d).to(torch.bfloat16).float() - w
        tot["dd"] += float((d * d).sum()); tot["ww"] += float((w * w).sum())
        tot["ee"] += float((e * e).sum()); tot["ed"] += float((e * d).sum())
        tot["changed"] += int((e != 0).sum()); tot["n"] += e.numel()
    out = {
        "checkpoint": str(args.checkpoint),
        "modules": len(a_keys),
        "update_rel_norm": (tot["dd"] / tot["ww"]) ** 0.5,
        "elements_changed": tot["changed"] / tot["n"],
        "folded_over_true_norm": (tot["ee"] / tot["dd"]) ** 0.5,
        "cosine": tot["ed"] / (tot["ee"] * tot["dd"]) ** 0.5,
        "projection": tot["ed"] / tot["dd"],
    }
    print(json.dumps(out))
    if args.json:
        args.json.write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
