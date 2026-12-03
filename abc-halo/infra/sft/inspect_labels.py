#!/usr/bin/env python
"""Show which tokens of a teacher SFT row carry loss, through Halo's own VLM row map and collator.

    abc-halo/.venv-halo/bin/python abc-halo/infra/sft/inspect_labels.py abc-halo/data/teacher-v1/sft/train.jsonl [row]

Builds the row exactly as ``scripts/training/sft.py`` does on the VLM path (``build_vlm_row_processor``,
then ``VLMDataCollator`` with ``train_on_completions_only`` and the config's assistant marker), under the
Qwen3.5 processor and the chat template the config forces. Prints every trained span and checks that
trained tokens are exactly the assistant replies (plus each turn's closing token) and that no image
or user token is trained (Halo's padded span policy also trains the assistant marker itself). Needs only CPU and the model's processor files from the Hub.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from halo.data.collators.vlm import VLMDataCollator  # noqa: E402
from halo.data.pipeline.vlm_rows import build_vlm_row_processor  # noqa: E402
from halo.kernels.logprobs import LABEL_IGNORE_INDEX  # noqa: E402
from transformers import AutoProcessor  # noqa: E402

MODEL = "Qwen/Qwen3.5-9B"
TEMPLATE = Path(__file__).resolve().parents[3] / "jinja-templates/qwen3/qwen3.5-native.jinja"
MARKER = "<|im_start|>assistant\n"


def main() -> None:
    rows_path = Path(sys.argv[1])
    index = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    row = json.loads(rows_path.read_text().splitlines()[index])
    processor = AutoProcessor.from_pretrained(MODEL)
    template = TEMPLATE.read_text()
    processor.chat_template = template
    tokenizer = processor.tokenizer
    tokenizer.chat_template = template
    tokenizer.eos_token = "<|im_end|>"
    example = build_vlm_row_processor("messages")(row)
    collator = VLMDataCollator(
        processor, tokenizer, 16384, train_on_completions_only=True, response_prompt_template=MARKER
    )
    batch = collator([example])
    ids, labels = batch["input_ids"][0].tolist(), batch["labels"][0].tolist()
    spans, start = [], None
    for i, lab in enumerate(labels + [LABEL_IGNORE_INDEX]):
        if lab != LABEL_IGNORE_INDEX and start is None:
            start = i
        elif lab == LABEL_IGNORE_INDEX and start is not None:
            spans.append((start, i))
            start = None
    replies = [m["content"] for m in json.loads(row["messages"]) if m["role"] == "assistant"]
    image_ids = set(collator.image_token_ids)
    trained_images = sum(
        1
        for i, lab in zip(ids, labels, strict=True)
        if lab != LABEL_IGNORE_INDEX and i in image_ids
    )
    print(
        f"row={row['id']} tokens={len(ids)} trained={sum(b - a for a, b in spans)} spans={len(spans)} "
        f"assistant_turns={len(replies)} image_tokens={sum(i in image_ids for i in ids)} trained_image_tokens={trained_images}"
    )
    ok = len(spans) == len(replies) and trained_images == 0
    for (a, b), reply in zip(spans, replies, strict=False):
        text = tokenizer.decode(ids[a:b])
        body = text.removeprefix(MARKER).split("</think>\n\n", 1)[-1].removesuffix("<|im_end|>")
        same = body.strip() == reply.strip()
        ok &= same
        print(
            f"--- span {a}:{b} ({b - a} tokens) matches_reply={same}\n{text[:160]!r} ... {text[-60:]!r}"
        )
    print("labels_ok" if ok else "labels_MISMATCH")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
