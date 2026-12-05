#!/usr/bin/env python
"""One image request to the served model, thinking off as the rollouts send it: does the served template take an
image, and does the reply come back as plain content (no reasoning leak)? Writes the reply and its usage as JSON.

    python abc-halo/baseline-sample/bigbase/smoke.py --model google/gemma-4-26B-A4B-it --out smoke.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
from openai import OpenAI
from PIL import Image


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    img = np.full((480, 640, 3), 230, np.uint8)
    img[300:340, 420:470] = (220, 30, 30)  # red box centred at x=445, y=320
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    start = time.perf_counter()
    reply = client.chat.completions.create(
        model=args.model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {
                        "type": "text",
                        "text": "The image is 640x480 pixels. Give the pixel centre (x, y) of the red box "
                        "as `x, y` and nothing else.",
                    },
                ],
            }
        ],
        max_tokens=256,
        temperature=0.7,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    msg = reply.choices[0].message
    out = {
        "model": args.model,
        "content": msg.content,
        "reasoning": getattr(msg, "reasoning_content", None) or (msg.model_extra or {}).get("reasoning"),
        "finish_reason": reply.choices[0].finish_reason,
        "usage": reply.usage.model_dump() if reply.usage else None,
        "latency_s": round(time.perf_counter() - start, 2),
        "truth": [445, 320],
    }
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
