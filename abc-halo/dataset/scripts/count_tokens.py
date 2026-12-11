#!/usr/bin/env python
"""Exact token length of every SFT row under one model's tokenizer, chat template and image processor.

    abc-halo/.venv-halo/bin/python abc-halo/dataset/scripts/count_tokens.py --rows a.jsonl b.jsonl --out tokens.json \
        --model google/gemma-4-26B-A4B-it --revision 4d7ae498... --template abc-halo/templates/gemma4-image-nothink.jinja

Each row is rendered with the template (images as placeholders), tokenized without extra special tokens, and every
image adds the exact number of tokens the processor expands one placeholder of that image size into (measured once
per size, as ``experiments/gemma-warm/link_rows.py`` does). Writes per-file and overall median / p95 / p99 / max,
the share over common ``max_length`` values, and (``--per-row``) each row's id and count. Rows are not changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor

_CAPS = (8192, 12288, 16384, 20480, 24576, 32768)


def _stats(xs: list[int]) -> dict[str, int | float | dict[str, float]]:
    xs = sorted(xs)
    if not xs:
        return {"rows": 0}
    q = lambda f: xs[min(len(xs) - 1, int(len(xs) * f))]  # noqa: E731
    return {
        "rows": len(xs),
        "median": q(0.5),
        "p95": q(0.95),
        "p99": q(0.99),
        "max": xs[-1],
        "over": {str(c): round(sum(x > c for x in xs) / len(xs), 4) for c in _CAPS},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", nargs="+", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--template", required=True, type=Path)
    p.add_argument("--per-row", action="store_true")
    p.add_argument(
        "--image-size",
        default="",
        help="WxH every image has (the contract's render size): count without opening the files",
    )
    a = p.parse_args()
    processor = AutoProcessor.from_pretrained(a.model, revision=a.revision)
    tok = processor.tokenizer
    template = a.template.read_text()
    per_size: dict[tuple[int, int], int] = {}

    fixed = tuple(int(v) for v in a.image_size.split("x")) if a.image_size else None

    def image_tokens(path: str) -> int:
        img = Image.new("RGB", fixed) if fixed else Image.open(path)
        if img.size not in per_size:
            msg = [{"role": "user", "content": [{"type": "image"}]}]
            text = processor.apply_chat_template(msg, chat_template=template, tokenize=False)
            base = len(tok(text, add_special_tokens=False)["input_ids"])
            full = processor(text=text, images=[img.convert("RGB")], return_tensors="pt")
            per_size[img.size] = int(full["input_ids"].shape[1]) - base
        return per_size[img.size]

    report: dict[str, object] = {
        "model": a.model,
        "revision": a.revision,
        "template": str(a.template),
    }
    every, rows_out = [], []
    by_file = {}
    for path in a.rows:
        counts = []
        for line in path.open():
            row = json.loads(line)
            messages = json.loads(row["messages"])
            extra = 0
            plain = []
            for m in messages:
                if isinstance(m["content"], list):
                    for q in m["content"]:
                        if q.get("type") == "image":
                            extra += image_tokens(q["image"])
                    m = {
                        **m,
                        "content": [
                            {"type": "image"} if q.get("type") == "image" else q
                            for q in m["content"]
                        ],
                    }
                plain.append(m)
            text = tok.apply_chat_template(plain, chat_template=template, tokenize=False)
            n = len(tok(text, add_special_tokens=False)["input_ids"]) + extra
            counts.append(n)
            if a.per_row:
                rows_out.append({"file": str(path), "id": row.get("id"), "tokens": n})
        by_file[str(path)] = _stats(counts)
        every += counts
    report["image_tokens_by_size"] = {f"{w}x{h}": t for (w, h), t in per_size.items()}
    report["all"] = _stats(every)
    report["by_file"] = by_file
    if a.per_row:
        report["per_row"] = rows_out
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print("tokens " + json.dumps({k: v for k, v in report.items() if k != "per_row"}))


if __name__ == "__main__":
    main()
