#!/usr/bin/env python
"""OpenRouter access for the baseline study: request options, provider pinning, an image check, spend.

The key is read from ``OPENROUTER_API_KEY`` only and never written anywhere. Every call
goes to the OpenAI-compatible endpoint ``https://openrouter.ai/api/v1``.

    python baseline-sample/openrouter/client.py spend                       # usage and limit in USD
    python baseline-sample/openrouter/client.py check qwen/qwen3.5-9b       # does the provider see the image?
    python baseline-sample/openrouter/client.py check qwen/qwen3.5-9b --provider alibaba

``request_options(provider=...)`` is the ``extra_body`` the probe and the rollouts send:
reasoning off (the training contract samples without thinking), usage accounting on, and,
when a provider is named, that provider only (no fallback), so every answer of a model comes
from one serving stack. The provider that served a reply is ``reply.model_extra["provider"]``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
import urllib.request
from pathlib import Path
from typing import Any

BASE_URL = "https://openrouter.ai/api/v1"
MODELS_FILE = Path(__file__).with_name("models.json")
_COLOURS = {
    "red": (220, 30, 30),
    "green": (30, 170, 40),
    "blue": (30, 60, 220),
    "yellow": (240, 210, 20),
}


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit(
            "OPENROUTER_API_KEY is not set (source halo-private/.env in the shell that runs this)"
        )
    return key


def models() -> list[dict[str, Any]]:
    return json.loads(MODELS_FILE.read_text())


def model_entry(model: str) -> dict[str, Any]:
    for entry in models():
        if entry["id"] == model:
            return entry
    return {"id": model, "provider": None, "reasoning": "off"}


def request_options(
    *,
    provider: str | None = None,
    reasoning: str = "off",
    providers: list[str] | None = None,
    quantization: str | None = None,
) -> dict[str, Any]:
    """``reasoning``: ``off``, or an effort level for endpoints that refuse to disable it."""
    body: dict[str, Any] = {"usage": {"include": True}}
    body["reasoning"] = {"enabled": False} if reasoning == "off" else {"effort": reasoning}
    if providers:
        # Fallback only among the listed providers serving the listed quantisation.
        body["provider"] = {"only": list(providers), "allow_fallbacks": True}
        if quantization and quantization != "unknown":
            body["provider"]["quantizations"] = [quantization]
    elif provider:
        body["provider"] = {"order": [provider], "allow_fallbacks": False}
    return body


def reply_record(reply: Any) -> dict[str, Any]:
    """Provider, cost and token counts of one chat completion."""
    extra = getattr(reply, "model_extra", None) or {}
    usage = reply.usage
    usage_extra = getattr(usage, "model_extra", None) or {}
    details = getattr(usage, "completion_tokens_details", None)
    return {
        "provider": extra.get("provider"),
        "cost_usd": usage_extra.get("cost"),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
    }


def spend() -> dict[str, Any]:
    req = urllib.request.Request(
        f"{BASE_URL}/key", headers={"Authorization": f"Bearer {api_key()}"}
    )
    data = json.loads(urllib.request.urlopen(req, timeout=30).read())["data"]
    return {
        "usage_usd": data.get("usage"),
        "limit_usd": data.get("limit"),
        "limit_remaining_usd": data.get("limit_remaining"),
    }


def _square(colour: tuple[int, int, int], rng: random.Random) -> str:
    from PIL import Image, ImageDraw  # noqa: PLC0415

    image = Image.new("RGB", (640, 480), (245, 245, 245))
    x, y = rng.randint(40, 480), rng.randint(40, 320)
    ImageDraw.Draw(image).rectangle([x, y, x + 120, y + 120], fill=colour)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def image_check(model: str, *, provider: str | None = None) -> dict[str, Any]:
    """Four single-turn questions about a coloured square; a provider that drops images scores ~1/4."""
    from openai import OpenAI  # noqa: PLC0415

    client = OpenAI(base_url=BASE_URL, api_key=api_key(), max_retries=3, timeout=120)
    rng = random.Random(0)
    entry = model_entry(model)
    provider = provider or entry.get("provider")
    reasoning = entry.get("reasoning", "off")
    answers, providers, cost = [], set(), 0.0
    for name, rgb in _COLOURS.items():
        reply = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _square(rgb, rng)}},
                        {
                            "type": "text",
                            "text": "What colour is the square? Answer with one word.",
                        },
                    ],
                }
            ],
            max_tokens=16 if reasoning == "off" else 2048,
            temperature=0.0,
            extra_body=request_options(provider=provider, reasoning=reasoning),
        )
        text = (reply.choices[0].message.content or "").strip().lower()
        rec = reply_record(reply)
        providers.add(rec["provider"])
        cost += rec["cost_usd"] or 0.0
        answers.append({"truth": name, "answer": text[:40], "correct": name in text})
    return {
        "model": model,
        "providers": sorted(p for p in providers if p),
        "correct": sum(a["correct"] for a in answers),
        "of": len(answers),
        "answers": answers,
        "cost_usd": round(cost, 6),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("spend")
    check = sub.add_parser("check")
    check.add_argument("models", nargs="+")
    check.add_argument("--provider", default=None)
    args = p.parse_args()
    if args.cmd == "spend":
        print(json.dumps(spend()))
        return
    for model in args.models:
        try:
            print(json.dumps(image_check(model, provider=args.provider)), flush=True)
        except Exception as exc:  # report and continue with the next model
            print(
                json.dumps({"model": model, "error": f"{type(exc).__name__}: {exc}"[:300]}),
                file=sys.stderr,
                flush=True,
            )


if __name__ == "__main__":
    main()
