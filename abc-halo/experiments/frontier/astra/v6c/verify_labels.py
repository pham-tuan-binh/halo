"""Recount two fixed JSONL.xz splits, check every Gemma completion span and exercise real image collation."""

import argparse
import hashlib
import json
import lzma
import multiprocessing
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sources import SOURCES
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT.parent))
from halo.data.collators.vlm import VLMDataCollator  # noqa: E402
from halo.data.pipeline.vlm_rows import build_vlm_row_processor  # noqa: E402

REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
MARKER = "<|turn>model\n"
PREFIX = MARKER + "<|channel>thought\n<channel|>"


def check(row, real=False, image_root=None, receipt=None):
    messages = json.loads(row["messages"])
    replies = [m["content"].strip() for m in messages if m["role"] == "assistant"]
    history = []
    paths = []
    for msg in messages:
        parts = msg["content"]
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        for p in parts:
            if p["type"] == "image":
                paths.append(p["image"])
        history.append(
            {
                "role": msg["role"],
                "content": [{"type": "image"} if p["type"] == "image" else p for p in parts],
            }
        )
    assert len(paths) == row["n_images"] and len(replies) == row["n_assistant"], row["id"]
    canonical = tokenizer.apply_chat_template(messages, tokenize=False)
    base = tokenizer.backend_tokenizer.encode(canonical, add_special_tokens=False).ids
    assert len(base) + len(paths) * (len(image_ids) - 1) == row["tokens_exact"], row["id"]

    # Halo normalizes string content to multipart and can append its model's turn closer.
    rendered = collator._render(history, {})
    sparse = (
        base
        if rendered == canonical
        else tokenizer.backend_tokenizer.encode(rendered, add_special_tokens=False).ids
    )
    expanded = []
    for token in sparse:
        if token == processor.image_token_id:
            expanded.extend(image_ids)
        else:
            expanded.append(token)
    assert sparse.count(processor.image_token_id) == len(paths) and len(expanded) <= 24576, row[
        "id"
    ]
    ids = torch.tensor([expanded])
    mask = collator._build_labels(ids, torch.ones_like(ids))
    if real:
        with tempfile.TemporaryDirectory(dir=image_root) as tmp:
            local = fetch_images(paths, Path(tmp))
            for msg in messages:
                if isinstance(msg["content"], list):
                    for p in msg["content"]:
                        if p["type"] == "image":
                            p["image"] = str(local[p["image"]])
            example = build_vlm_row_processor("messages")({"messages": json.dumps(messages)})
            batch = collator([example])
            assert torch.equal(batch["input_ids"], ids) and torch.equal(mask, batch["labels"]), row[
                "id"
            ]
    trained = mask[0].numpy() != -100
    edges = np.diff(trained.astype(int), prepend=0, append=0)
    spans = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))
    assert len(spans) == len(replies), row["id"]
    for (a, b), reply in zip(spans, replies, strict=True):
        body = tokenizer.backend_tokenizer.decode(expanded[a:b], skip_special_tokens=False)
        assert body == PREFIX + reply + "<turn|>", (row["id"], a, b, body[:95])
    if receipt is not None:
        assert real and len(paths) == len(example["images"])
        end = int(spans[-1][1])
        receipt.update(
            row=row["id"],
            images=len(paths),
            canonical_tokens=row["tokens_exact"],
            actual_tokens=len(expanded),
            remaining_tokens=24576 - len(expanded),
            assistant_spans=len(spans),
            trained_tokens=int(trained.sum()),
            final_label_end_exclusive=end,
            final_label_token=tokenizer.decode([expanded[end - 1]], skip_special_tokens=False),
            untrained_trailing_text=tokenizer.decode(expanded[end:], skip_special_tokens=False),
            real_input_ids_and_labels_match=True,
        )
    return len(spans), len(expanded), int(trained.sum()), row["tokens_exact"]


def fetch_images(paths, tmp):
    """Read the smoke row's exact asset files from the original roots."""
    local, remote = {}, {}
    for path in set(paths):
        relative = Path(path).relative_to("/MIX/images")
        tag = relative.parts[0]
        rest = relative.relative_to(tag)
        if tag == "gwarm":
            local[path] = ROOT / "data/gemma-warm/images" / rest
        elif Path(path).is_file():
            local[path] = Path(path)
        else:
            name = rest.name
            if name in remote and remote[name] != (tag, rest):
                raise ValueError(f"Conflicting basenames in sample: {rest}")
            remote[name] = (tag, rest)
            local[path] = tmp / name
    if remote:
        uris = [
            f"gs://abc-teacher-v6-0/{SOURCES[tag]}/sft-c3/images/{r}" for tag, r in remote.values()
        ]
        subprocess.run(["gcloud", "storage", "cp", "-q", *uris, str(tmp)], check=True)
    return local


def check_line(line):
    return check(json.loads(line))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=4)
    targets = p.add_mutually_exclusive_group()
    targets.add_argument(
        "--real-row", help="Check only this exact row ID using its original images."
    )
    targets.add_argument(
        "--real-near-limit",
        action="store_true",
        help="Collate every row in either split for which canonical length plus eight exceeds 24,576.",
    )
    args = p.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)
    processor = AutoProcessor.from_pretrained(
        "google/gemma-4-26B-A4B-it", revision=REV, local_files_only=True
    )
    tokenizer = processor.tokenizer
    processor.chat_template = tokenizer.chat_template = (
        ROOT / "templates/gemma4-image-nothink.jinja"
    ).read_text()
    tokenizer.eos_token = "<turn|>"
    collator = VLMDataCollator(
        processor, tokenizer, 24576, train_on_completions_only=True, response_prompt_template=MARKER
    )
    image_ids = processor(
        text=processor.image_token,
        images=[Image.new("RGB", (640, 480))],
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"][0].tolist()
    paths = [args.directory / (name + ".jsonl.xz") for name in ("train", "validation")]
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if args.real_row or args.real_near_limit:
        matches = []
        for path in paths:
            with lzma.open(path, "rt") as f:
                for row in map(json.loads, f):
                    if row["id"] == args.real_row or (
                        args.real_near_limit and row["tokens_exact"] + 8 > 24576
                    ):
                        matches.append((path, row))
        if args.real_row and len(matches) != 1:
            raise ValueError(f"Expected one row with ID {args.real_row!r}, found {len(matches)}")
        receipts = []
        for path, row in matches:
            receipt = {"split": path.name, "sha256": digests[path.name]}
            check(row, True, args.directory, receipt)
            receipts.append(receipt)
        assert digests == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        if args.real_row:
            result = receipts[0]
            report_name = "real-row-audit.json"
        else:
            subdir = args.directory / "near-limit"
            subdir.mkdir(exist_ok=True)
            for receipt in receipts:
                rid = hashlib.sha256(receipt["row"].encode()).hexdigest()
                (subdir / (rid + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")
            result = {"sha256": digests, "rows": receipts}
            report_name = "near-limit-audit.json"
        (args.directory / report_name).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
        sys.exit(0)
    report = {
        "sha256": digests,
        "splits": {},
        "real_image_smoke": {},
        "image_size": [640, 480],
        "image_expansion_tokens": len(image_ids) - 1,
    }
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for name in ("train", "validation"):
            path = args.directory / (name + ".jsonl.xz")
            counts = Counter()
            with lzma.open(path, "rt") as f:
                for turns, tokens, trained, canonical in pool.imap(check_line, f, chunksize=16):
                    counts.update(
                        rows=1,
                        assistant_spans=turns,
                        actual_tokens=tokens,
                        trained_tokens=trained,
                        recorded_tokens_verified=canonical,
                    )
                    counts["max_actual_tokens"] = max(counts["max_actual_tokens"], tokens)
            report["splits"][name] = counts
            print(name, dict(counts), flush=True)
    # Exercise every source on a complete real row and compare the entire runtime ID and label arrays.
    with lzma.open(args.directory / "train.jsonl.xz", "rt") as f:
        for line in f:
            row = json.loads(line)
            tag = row["mix_tag"]
            if tag not in report["real_image_smoke"]:
                spans, tokens, _, _ = check(row, True, args.directory)
                report["real_image_smoke"][tag] = {
                    "row": row["id"],
                    "assistant_spans": spans,
                    "actual_tokens": tokens,
                }
    assert digests == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (args.directory / "labels.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
