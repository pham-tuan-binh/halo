#!/usr/bin/env python
"""Percept's probe requests sent under a contract, reasoning on or off as the contract says; one reply per request.

    python abc-halo/baseline-sample/reasoning/probe_ask.py --requests <states>/requests.jsonl --model gemma=<served id> \
        --contract <out>/contracts/on.yaml --variants h-full h-donor h-prev h-redact q-off --out replies-on.jsonl

percept/ask.py's request (the eval loop's body fields on the contract's rollout config, image parts as PNG data URIs)
with three changes for a reasoning comparison: the body carries the episode's effort level as an eval episode binds
it (so a contract with ``rollout_thinking: true`` and an effort level turns the template's thinking on), every question
gets the contract's ``rollout_max_tokens`` (percept caps the absolute questions at 768, which would cut reasoning), and
each reply records its reasoning text, ``finish_reason`` and token usage. Reply records keep percept's fields, so
percept/score.py scores them. Resumable: requests already in ``--out`` are skipped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

_HALO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_HALO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "percept"))

import abc_halo.environment  # noqa: E402, F401  (registers abc_code)
from ask import to_openai  # noqa: E402  (percept/ask.py: image parts as data URIs)
from openai import AsyncOpenAI  # noqa: E402

from halo.entrypoints.eval_contract import load_training_contract  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402
from halo.environments.rollouts import eval_runner  # noqa: E402
from halo.inference.response import get_reasoning_text  # noqa: E402


async def main_async(args: argparse.Namespace) -> None:
    contract = load_training_contract(str(args.contract))
    env = build_environment("abc_code", {**contract.env_config.to_env_config(), "observation": "image"})
    rollout = replace(contract.rollout_config(env), request_timeout=1800.0)
    extra_body = eval_runner.resolve_eval_extra_body(env, rollout)
    # The level an eval episode binds (None when the contract sets none), so the request matches a rollout turn's.
    _, effort = eval_runner._bind_eval_effort(env, "", {}, rollout)
    name, served = args.model.split("=", 1)
    fields = replace(rollout, model_name=served)
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800, max_retries=3)
    done = set()
    if args.out.exists():
        done = {json.loads(line)["i"] for line in args.out.read_text().splitlines()}
    todo = []
    for i, line in enumerate(args.requests.read_text().splitlines()):
        r = json.loads(line)
        if (not args.variants or r["variant"] in set(args.variants)) and i not in done:
            todo.append((i, r))
    todo = todo[: args.limit] if args.limit else todo
    print(f"ask todo={len(todo)} model={name} level={effort.level} thinking={rollout.thinking} "
          f"max_tokens={rollout.max_tokens}", flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    n = 0
    with args.out.open("a") as f:

        async def one(i: int, r: dict[str, Any]) -> None:
            nonlocal n
            keywords, nested = eval_runner._written_body_fields(fields, effort.level, to_openai(r["messages"]), None)
            async with sem:
                try:
                    c = await eval_runner.chat_completion(
                        client, **keywords, timeout=1800.0, extra_body={**nested, **extra_body}
                    )
                    msg, usage = c.choices[0].message, c.usage
                    out = {
                        "reply": msg.content or "",
                        "reasoning": get_reasoning_text(msg),
                        "finish_reason": c.choices[0].finish_reason,
                        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                        "error": None,
                    }
                except Exception as e:  # a failed request is recorded, not fatal
                    out = {"reply": "", "reasoning": None, "error": f"{type(e).__name__}: {e}"[:300]}
            rec = {k: v for k, v in r.items() if k != "messages"}
            async with lock:
                f.write(json.dumps({"i": i, "model": name, **rec, **out}) + "\n")
                f.flush()
                n += 1
                if n % 500 == 0:
                    print(f"ask n={n}/{len(todo)}", flush=True)

        await asyncio.gather(*[one(i, r) for i, r in todo])
    env.close()
    print(f"ask_done n={n}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--requests", required=True, type=Path)
    p.add_argument("--model", required=True, help="name=served model id")
    p.add_argument("--contract", required=True, type=Path)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--variants", nargs="*")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--limit", type=int, default=None, help="Ask only the first N requests left (a smoke test).")
    p.add_argument("--out", required=True, type=Path)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
