#!/usr/bin/env python
"""Send every probe request to every served model; one reply per (request, model).

    python abc-halo/baseline-sample/percept/ask.py --requests <states>/requests.jsonl --models base=Qwen/Qwen3.5-9B b=b \
        --contract abc-halo/configs/grpo-pilot-9b-reach.yaml --out <states>/replies.jsonl

Body fields are the eval loop's (``eval_runner._written_body_fields`` on the contract's rollout config: temperature
0.7, thinking off, max tokens 1,536), as warmstart's probe sends them; image parts become PNG data URIs of the files.
Resumable: (request index, model) pairs already in ``--out`` are skipped.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

_HALO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_HALO_ROOT))

import abc_halo.environment  # noqa: E402, F401  (registers abc_code)
from openai import AsyncOpenAI  # noqa: E402

from halo.entrypoints.eval_contract import load_training_contract  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402
from halo.environments.rollouts import eval_runner  # noqa: E402

_URI: dict[str, str] = {}


def _uri(path: str) -> str:
    if path not in _URI:
        _URI[path] = "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()
    return _URI[path]


def to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            c = [
                {"type": "image_url", "image_url": {"url": _uri(p["image"])}} if p.get("type") == "image" else p
                for p in c
            ]
        out.append({"role": m["role"], "content": c})
    return out


async def main_async(args: argparse.Namespace) -> None:
    contract = load_training_contract(str(args.contract))
    env = build_environment("abc_code", {**contract.env_config.to_env_config(), "observation": "image"})
    rollout = replace(contract.rollout_config(env), request_timeout=900.0)
    extra_body = eval_runner.resolve_eval_extra_body(env, rollout)
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=900, max_retries=3)
    models = dict(m.split("=", 1) for m in args.models)
    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["i"], r["model"]))
    todo = []
    for i, line in enumerate(args.requests.read_text().splitlines()):
        r = json.loads(line)
        if args.variants and r["variant"] not in set(args.variants):
            continue
        for name in models:
            if (i, name) not in done:
                todo.append((i, r, name))
    print(f"ask todo={len(todo)} models={list(models)}", flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    n = 0
    with args.out.open("a") as f:

        async def one(i: int, r: dict[str, Any], name: str) -> None:
            nonlocal n
            messages = to_openai(r["messages"])
            fields = replace(rollout, model_name=models[name])
            keywords, nested = eval_runner._written_body_fields(fields, None, messages, None)
            if r["ask"] != "cell":
                keywords["max_tokens"] = 768
            async with sem:
                try:
                    completion = await eval_runner.chat_completion(
                        client, **keywords, timeout=900.0, extra_body={**nested, **extra_body}
                    )
                    text, err = completion.choices[0].message.content or "", None
                except Exception as e:  # a failed request is recorded, not fatal
                    text, err = "", f"{type(e).__name__}: {e}"[:300]
            rec = {k: v for k, v in r.items() if k != "messages"}
            async with lock:
                f.write(json.dumps({"i": i, "model": name, **rec, "reply": text, "error": err}) + "\n")
                f.flush()
                n += 1
                if n % 500 == 0:
                    print(f"ask n={n}/{len(todo)}", flush=True)

        await asyncio.gather(*[one(i, r, name) for i, r, name in todo])
    env.close()
    print(f"ask_done n={n}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--requests", required=True, type=Path)
    p.add_argument("--models", nargs="+", required=True, help="name=served model id")
    p.add_argument("--contract", required=True, type=Path)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--variants", nargs="*")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--out", required=True, type=Path)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
