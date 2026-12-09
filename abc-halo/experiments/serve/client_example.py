#!/usr/bin/env python
"""Send one first turn to the served model and print its reply and the Python cell in it. Needs only `openai`.

    export ABC_API_KEY=...            # the key the server was started with
    python client_example.py --base-url http://<ip>:8000/v1 --model abc-one --image top.png

`--image` is the top-camera picture of the scene at the start (640 x 480 PNG or JPEG). The turn text is a real first
turn from our eval (`first_turn.json`); replace its task sentence and robot state with your own. The system prompt is
`system_prompt.txt`. Sampling is what we evaluate with: temperature 0.7, top-p 0.95, at most 1,536 new tokens.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
from pathlib import Path

from openai import OpenAI

HERE = Path(__file__).resolve().parent
SAMPLING = {"temperature": 0.7, "top_p": 0.95, "max_tokens": 1536}
# Sampler filters off, sent explicitly so the server does not take other values from the model's generation config.
EXTRA_BODY = {"top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}


def image_part(path: Path) -> dict:
    """An image as an OpenAI content part: a base64 data URI."""
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def user_turn(text: str, images: list[tuple[str, Path]]) -> dict:
    """One user turn: the text, then for each image its label line and the image, in that order."""
    content = [{"type": "text", "text": text}]
    for label, path in images:
        content += [{"type": "text", "text": label}, image_part(path)]
    return {"role": "user", "content": content}


def extract_cell(reply: str) -> str | None:
    """The Python cell: the first ```python fenced block of the reply."""
    m = re.search(r"```python\n(.*?)```", reply, re.S)
    return m.group(1) if m else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base-url", required=True, help="e.g. http://<ip>:8000/v1")
    p.add_argument("--model", default="abc-one")
    p.add_argument("--image", required=True, type=Path, help="the top-camera image at the start")
    p.add_argument("--turn", default=HERE / "first_turn.json", type=Path)
    p.add_argument("--api-key-env", default="ABC_API_KEY", help="environment variable holding the key")
    p.add_argument("--dump-request", type=Path, help="also write the request (images shortened) to this file")
    a = p.parse_args()

    turn = json.loads(a.turn.read_text())
    messages = [
        {"role": "system", "content": (HERE / "system_prompt.txt").read_text()},
        user_turn(turn["text"], [(turn["images"][0]["label"], a.image)]),
    ]
    if a.dump_request:
        short = json.loads(json.dumps(messages))
        for part in short[1]["content"]:
            if part["type"] == "image_url":
                part["image_url"]["url"] = part["image_url"]["url"][:40] + "..."
        a.dump_request.write_text(json.dumps({"model": a.model, "messages": short, **SAMPLING, **EXTRA_BODY}, indent=1))

    client = OpenAI(base_url=a.base_url, api_key=os.environ.get(a.api_key_env, "EMPTY"))
    out = client.chat.completions.create(model=a.model, messages=messages, extra_body=EXTRA_BODY, **SAMPLING)
    reply = out.choices[0].message.content or ""
    print("=== reply ===\n" + reply)
    cell = extract_cell(reply)
    print("=== cell to run ===\n" + (cell if cell is not None else "(no ```python block: send the reply back as a "
                                     "turn whose result says the cell was missing)"))
    if out.usage:
        print(f"=== tokens: prompt {out.usage.prompt_tokens}, reply {out.usage.completion_tokens} ===")


if __name__ == "__main__":
    main()
