#!/usr/bin/env python
"""Gather the images a row file references into one directory (hard links, no copy) and count exact tokens.

    abc-halo/.venv-halo/bin/python abc-halo/experiments/gemma-warm/link_rows.py --rows mix/rows.jsonl --out mix \
        --model google/gemma-4-26B-A4B-it --revision <sha> --template abc-halo/templates/gemma4-image-nothink.jinja

Writes ``<out>/train.jsonl`` (image paths under ``<out>/images/``; ``infra/sft/relocate_rows.py`` re-roots them on a
VM) and ``<out>/tokens.json``: every row's exact token count under the model's tokenizer and training template, image
placeholders expanded by the processor's own count for each image's size, summarised per source. Nothing is dropped.
"""

import argparse
import collections
import json
import os
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor


def _image_parts(messages):
    return [p for m in messages if isinstance(m["content"], list) for p in m["content"] if p.get("type") == "image"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--template", required=True, type=Path)
    a = p.parse_args()
    processor = AutoProcessor.from_pretrained(a.model, revision=a.revision)
    tok = processor.tokenizer
    template = a.template.read_text()
    image_tokens: dict[tuple[int, int], int] = {}

    def tokens_per_image(path: str) -> int:
        size = Image.open(path).size
        if size not in image_tokens:
            # How many tokens the processor adds when it expands one rendered image placeholder (exact delta).
            msg = [{"role": "user", "content": [{"type": "image"}]}]
            text = processor.apply_chat_template(msg, chat_template=template, tokenize=False)
            base = len(tok(text, add_special_tokens=False)["input_ids"])
            full = processor(text=text, images=[Image.open(path).convert("RGB")], return_tensors="pt")
            image_tokens[size] = int(full["input_ids"].shape[1]) - base
        return image_tokens[size]

    (a.out / "images").mkdir(parents=True, exist_ok=True)
    counts, per_source, linked = [], collections.defaultdict(list), 0
    with open(a.out / "train.jsonl", "w") as f:
        for line in a.rows.read_text().splitlines():
            row = json.loads(line)
            messages = json.loads(row["messages"])
            extra = 0
            for part in _image_parts(messages):
                src = part["image"]
                rel = src[src.index("/images/") + 1 :]
                # Sets share episode names across sources: keep each source's tree apart.
                root = Path(src[: src.index("/images/")])
                dst = a.out / "images" / root.parent.parent.name / root.parent.name / rel
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.link(src, dst)
                    linked += 1
                extra += tokens_per_image(src)
                part["image"] = str(dst)
            plain = [
                {**m, "content": [{"type": "image"} if q.get("type") == "image" else q for q in m["content"]]}
                if isinstance(m["content"], list) else m
                for m in messages
            ]
            n = len(tok(tok.apply_chat_template(plain, chat_template=template, tokenize=False),
                        add_special_tokens=False)["input_ids"]) + extra
            parts = _image_parts(messages)
            root = Path(parts[0]["image"]).relative_to(a.out / "images").parts[:2] if parts else ("none",)
            kind = "perception" if row.get("question") else "episode"
            per_source[f"{kind}:{'/'.join(root)}"].append(n)
            counts.append(n)
            row["messages"] = json.dumps(messages)
            row["tokens_exact"] = n
            f.write(json.dumps(row) + "\n")

    def stats(xs):
        xs = sorted(xs)
        return {"rows": len(xs), "median": xs[len(xs) // 2], "p95": xs[int(len(xs) * 0.95)], "max": xs[-1],
                "mean": round(sum(xs) / len(xs))}

    out = {"model": a.model, "revision": a.revision, "template": str(a.template),
           "image_tokens_by_size": {f"{w}x{h}": t for (w, h), t in image_tokens.items()},
           "all": stats(counts), "by_source": {k: stats(v) for k, v in sorted(per_source.items())},
           "images_linked": linked}
    (a.out / "tokens.json").write_text(json.dumps(out, indent=1))
    print("link_done " + json.dumps(out))


if __name__ == "__main__":
    main()
