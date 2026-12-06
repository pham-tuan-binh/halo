#!/usr/bin/env python
"""Independent checks of a train/validation row pair before training (does not trust the build report).

    abc-halo/.venv-halo/bin/python abc-halo/experiments/gemma-v6d/verify_mix.py \
        --train <split/train.jsonl> --val <split/validation.jsonl> --local-images <dir with images/<tag>/...> \
        --eval-rows <fixed eval jsonl> ... --max-length 24576 --out report.json

1. Seeds: no row seed in the eval (10,000-19,999) or held-out (20,000-29,999) bands of make_dataset.py, and no
   (task, seed) shared with the given fixed eval / judged item files.
2. Exact Gemma tokens: the model's tokenizer over our training template's render, plus the processor's own image
   expansion measured per image size (sizes read from the local images; tags without local images are assumed
   640x480, the teacher's camera, and reported as such); + 8 must stay <= --max-length. Compared with tokens_exact.
3. Images: every reference under a local tag resolves; per-tag counts of the rest (resolved on the VM at prep).
4. Splits: no episode or id in both files.
"""

import argparse
import collections
import json
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor

MODEL, REV = "google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
TEMPLATE = Path("abc-halo/templates/gemma4-image-nothink.jinja")
BANDS = {"eval": (10_000, 20_000), "heldout": (20_000, 30_000)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--val", required=True, type=Path)
    p.add_argument("--local-images", type=Path, required=True)
    p.add_argument("--eval-rows", nargs="*", default=[])
    p.add_argument("--max-length", type=int, default=24576)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    tok, tpl = proc.tokenizer, TEMPLATE.read_text()
    delta: dict = {}

    def image_delta(size):
        if size not in delta:
            msg = [{"role": "user", "content": [{"type": "image"}]}]
            text = proc.apply_chat_template(msg, chat_template=tpl, tokenize=False)
            base = len(tok(text, add_special_tokens=False)["input_ids"])
            full = proc(text=text, images=[Image.new("RGB", size)], return_tensors="pt")
            delta[size] = int(full["input_ids"].shape[1]) - base
        return delta[size]

    local_tags = {d.name for d in (a.local_images / "images").iterdir() if d.is_dir()}
    eval_pairs = set()
    for f in a.eval_rows:
        for line in open(f):
            r = json.loads(line)
            eval_pairs.add((r["task"], int(r["seed"])))
    rep = {"rows": {}, "band_hits": collections.Counter(), "eval_pair_hits": [], "over_max": [], "missing_local": [],
           "images_by_tag": collections.Counter(), "sizes": collections.Counter(), "token_diff": collections.Counter(),
           "assumed_640x480_tags": set()}
    ids, eps = {}, {}
    worst = 0
    for split, path in (("train", a.train), ("validation", a.val)):
        n = 0
        for line in open(path):
            r = json.loads(line)
            n += 1
            ids.setdefault(r["id"], set()).add(split)
            eps.setdefault(r["episode"], set()).add(split)
            seed = int(r["seed"])
            for b, (lo, hi) in BANDS.items():
                if lo <= seed < hi:
                    rep["band_hits"][b] += 1
            if (r["task"], seed) in eval_pairs:
                rep["eval_pair_hits"].append(r["id"])
            m = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
            extra = 0
            for x in m:
                if isinstance(x["content"], list):
                    for q in x["content"]:
                        if q.get("type") != "image":
                            continue
                        im = q["image"]
                        rel = im[im.index("/images/") + len("/images/"):]
                        tag = rel.split("/")[0]
                        rep["images_by_tag"][tag] += 1
                        if tag in local_tags:
                            f = a.local_images / "images" / rel
                            if not f.exists():
                                rep["missing_local"].append(str(f))
                                size = (640, 480)
                            else:
                                size = Image.open(f).size
                        else:
                            size = (640, 480)
                            rep["assumed_640x480_tags"].add(tag)
                        rep["sizes"][f"{size[0]}x{size[1]}"] += 1
                        extra += image_delta(size)
            plain = [{**x, "content": [{"type": "image"} if q.get("type") == "image" else q for q in x["content"]]}
                     if isinstance(x["content"], list) else x for x in m]
            ntok = len(tok(tok.apply_chat_template(plain, chat_template=tpl, tokenize=False),
                           add_special_tokens=False)["input_ids"]) + extra
            worst = max(worst, ntok)
            rep["token_diff"][max(-5, min(5, ntok - int(r.get("tokens_exact") or -10**9)))] += 1
            if ntok + 8 > a.max_length:
                rep["over_max"].append((r["id"], ntok))
        rep["rows"][split] = n
    rep["max_tokens_recounted"] = worst
    rep["id_in_both"] = sum(len(v) > 1 for v in ids.values())
    rep["episode_in_both"] = sum(len(v) > 1 for v in eps.values())
    rep["image_tokens_by_size"] = {f"{w}x{h}": d for (w, h), d in delta.items()}
    rep["assumed_640x480_tags"] = sorted(rep["assumed_640x480_tags"])
    rep["missing_local"] = rep["missing_local"][:20] + [f"... {len(rep['missing_local'])} in all"]
    rep["over_max"] = rep["over_max"][:20] + [f"... {len(rep['over_max'])} in all"]
    rep["eval_pair_hits"] = rep["eval_pair_hits"][:20] + [f"... {len(rep['eval_pair_hits'])} in all"]
    rep["token_diff"] = {str(k): v for k, v in sorted(rep["token_diff"].items())}
    a.out.write_text(json.dumps(rep, indent=1, default=list))
    print("verify " + json.dumps(rep, default=list))


if __name__ == "__main__":
    main()
