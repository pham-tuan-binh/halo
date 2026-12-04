#!/usr/bin/env python
"""First-turn probe: does a served model read the target off the image, and how well?

    python abc-halo/baseline-sample/warmstart/probe.py --rows <eval.jsonl> --model <served> \
        --contract abc-halo/configs/grpo-pilot-9b-reach.yaml --contract-model Qwen/Qwen3.5-9B --out <dir>

For each row the episode is reset through ``AbcCodeEnvironment`` (the contract's environment kwargs), and the
first request is sent exactly as the eval loop sends it (``eval_runner``'s body fields), ``--samples`` times with
the row's own top image and ``--samples`` times with the reset image of a donor row from another family (same
text). Runner side, the target centre and both grasp points are projected into the top view (``Oracle``) and put
on the prompt's 0-1000 grid. Each reply is parsed for the stated target and gripper readings (the first
``(x, y)`` pair of the plan, and the first pair after "gripper") and the arm the cell moves.

Writes ``<out>/replies.jsonl`` (one line per request) and ``<out>/probe.json`` (summary); the last line printed
is ``probe_done ...``. Nothing here changes the environment or the episode loop.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import re
import statistics
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

_HALO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_HALO_ROOT))

from abc_halo.runtime import select_gl_backend  # noqa: E402

select_gl_backend()

import abc_halo.environment  # noqa: E402, F401  (registers abc_code)
from abc_rl.teacher.privileged import Oracle  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from halo.entrypoints.eval_contract import load_training_contract  # noqa: E402
from halo.environments.episodes.messages import task_prompt  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402
from halo.environments.rollouts import eval_runner  # noqa: E402

_NUM = r"(\d{1,4}(?:\.\d+)?)(?:\s*[-\u2013]\s*(\d{1,4}(?:\.\d+)?))?"
_COORD = re.compile(
    r"\(\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*\)"
    r"|\bx\s*[=:\u2248~]\s*" + _NUM + r"\s*,?\s*(?:and\s+)?y\s*[=:\u2248~]\s*" + _NUM
)
_ARM = re.compile(r"""ARM\s*=\s*['"](left|right)['"]|robot\.move\(\s*(left|right)\s*=|\b(left|right)_gripper\s*=""")


def _value(lo: str, hi: str | None) -> float:
    return (float(lo) + float(hi)) / 2 if hi else float(lo)


def parse_reply(text: str) -> dict[str, Any]:
    """Stated target and gripper readings (grid units, a range read as its middle) and the arm the cell moves.

    A coordinate is the gripper's when "gripper" appears between it and the previous coordinate or sentence
    start; the target is the first coordinate of the plan that is not the gripper's."""
    plan = text.split("```", 1)[0]
    code = text.split("```", 1)[1] if "```" in text else ""
    target = gripper = None
    last = 0
    for m in _COORD.finditer(plan):
        g = m.groups()
        xy = (_value(g[0], g[1]), _value(g[2], g[3])) if g[0] else (_value(g[4], g[5]), _value(g[6], g[7]))
        before = plan[last : m.start()]
        before = re.split(r"[.!?\n]\s", before)[-1]
        if "gripper" in before.lower():
            gripper = gripper or xy
        elif target is None:
            target = xy
        last = m.end()
    arm = _ARM.search(code)
    return {
        "target": target,
        "gripper": gripper,
        "arm": next((x for x in arm.groups() if x), None) if arm else None,
        "has_code": bool(code.strip()),
    }


def _grid(uv: tuple[float, float], hw: tuple[int, int]) -> tuple[float, float]:
    return (round(uv[0] / hw[1] * 1000, 1), round(uv[1] / hw[0] * 1000, 1))


def _dist(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    return round(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5, 1)


def _image_part(messages: list[dict[str, Any]]) -> dict[str, Any]:
    for part in messages[-1]["content"]:
        if isinstance(part, dict) and part.get("type") == "image_url":
            return part
    raise ValueError("first user turn has no image")


def _swap(messages: list[dict[str, Any]], donor: dict[str, Any]) -> list[dict[str, Any]]:
    out = copy.deepcopy(messages)
    content = out[-1]["content"]
    i = next(i for i, p in enumerate(content) if isinstance(p, dict) and p.get("type") == "image_url")
    content[i] = copy.deepcopy(donor)
    return out


async def _first_turn(env: Any, row: dict[str, Any], rollout: Any) -> dict[str, Any]:
    context = {k: row.get(k) for k in ("task", "seed", "perturbation", "sdk_profile", "max_physics_steps", "reset")}
    prompt = task_prompt(row["prompt"])
    context, effort = eval_runner._bind_eval_effort(env, prompt, context, rollout)
    traj = await env._reset_single_async(prompt, context)
    key = traj.info["abc_episode"]
    episode = env._abc_episodes[key]
    try:
        oracle = Oracle(episode.env)
        hw = oracle.image_size()
        truth = {"target": _grid(oracle.project(oracle.target().center), hw)}
        for arm in ("left", "right"):
            truth[f"gripper_{arm}"] = _grid(oracle.project(oracle.tool(arm)), hw)
    finally:
        env._shutdown(env._abc_episodes.pop(key))
    messages = [eval_runner._serialized_message(m) for m in env.observation_view(traj.messages)]
    messages = [{"role": m["role"], "content": m["content"]} for m in messages]
    return {"row": row, "messages": messages, "truth": truth, "level": effort.level}


async def main_async(args: argparse.Namespace) -> None:
    contract = load_training_contract(str(args.contract))
    env_kwargs = {**contract.env_config.to_env_config(), "observation": "image"}
    env = build_environment("abc_code", env_kwargs)
    rollout = replace(contract.rollout_config(env), model_name=args.model, request_timeout=600.0)
    env.verify_backend()
    extra_body = eval_runner.resolve_eval_extra_body(env, rollout)
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=600, max_retries=2)
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    sem = asyncio.Semaphore(args.reset_concurrency)

    async def reset(row: dict[str, Any]) -> dict[str, Any] | None:
        async with sem:
            try:
                return await _first_turn(env, row, rollout)
            except Exception as exc:  # a scene that fails to build is skipped and counted
                print(f"reset_failed id={row['id']} {type(exc).__name__}: {exc}", flush=True)
                return None

    firsts = [f for f in await asyncio.gather(*[reset(r) for r in rows]) if f is not None]
    n = len(firsts)
    req_sem = asyncio.Semaphore(args.request_concurrency)

    async def ask(messages: list[dict[str, Any]], level: Any) -> str:
        keywords, nested = eval_runner._written_body_fields(rollout, level, messages, None)
        async with req_sem:
            completion = await eval_runner.chat_completion(
                client, **keywords, timeout=rollout.request_timeout, extra_body={**nested, **extra_body}
            )
        return completion.choices[0].message.content or ""

    async def probe(i: int) -> list[dict[str, Any]]:
        own = firsts[i]
        # donor: the next row (cyclically) from another family, so the scene differs
        j = next(
            (k % n for k in range(i + 1, i + n) if firsts[k % n]["row"]["family"] != own["row"]["family"]),
            (i + 1) % n,
        )
        donor = firsts[j]
        swapped = _swap(own["messages"], _image_part(donor["messages"]))
        jobs = [("own", own["messages"])] * args.samples + [("swap", swapped)] * args.samples
        texts = await asyncio.gather(*[ask(m, own["level"]) for _, m in jobs])
        out = []
        for (kind, _), text in zip(jobs, texts, strict=True):
            parsed = parse_reply(text)
            out.append(
                {
                    "id": own["row"]["id"],
                    "task": own["row"]["task"],
                    "family": own["row"]["family"],
                    "kind": kind,
                    "donor": donor["row"]["id"],
                    "truth": own["truth"],
                    "donor_truth": donor["truth"],
                    **parsed,
                    "reply": text,
                }
            )
        return out

    replies = [r for group in await asyncio.gather(*[probe(i) for i in range(n)]) for r in group]
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "replies.jsonl", "w") as f:
        for r in replies:
            f.write(json.dumps(r) + "\n")
    summary = summarize(replies)
    summary.update({"rows": len(rows), "reset_ok": n, "samples": args.samples, "model": args.model})
    (args.out / "probe.json").write_text(json.dumps(summary, indent=1))
    env.close()
    print("probe_done " + " ".join(f"{k}={v}" for k, v in summary.items() if not isinstance(v, dict)))


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def _share(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 3) if flags else None


def summarize(replies: list[dict[str, Any]]) -> dict[str, Any]:
    """Reading accuracy on the own image; how readings and arm choice move when the image is swapped."""
    own = [r for r in replies if r["kind"] == "own"]
    swap = [r for r in replies if r["kind"] == "swap"]
    by_id: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in replies:
        by_id.setdefault(r["id"], {"own": [], "swap": []})[r["kind"]].append(r)
    target_err = [d for r in own if (d := _dist(r["target"], r["truth"]["target"])) is not None]
    grip_err = []
    for r in own:
        if r["gripper"] is None:
            continue
        grip_err.append(min(_dist(r["gripper"], r["truth"][f"gripper_{a}"]) for a in ("left", "right")))
    own_own, own_swap, toward_donor, arm_same_own, arm_same_swap, arm_true = [], [], [], [], [], []
    for groups in by_id.values():
        o, s = groups["own"], groups["swap"]
        if len(o) >= 2:
            if (d := _dist(o[0]["target"], o[1]["target"])) is not None:
                own_own.append(d)
            if o[0]["arm"] and o[1]["arm"]:
                arm_same_own.append(o[0]["arm"] == o[1]["arm"])
        for a, b in zip(o, s, strict=False):
            if (d := _dist(a["target"], b["target"])) is not None:
                own_swap.append(d)
            if a["arm"] and b["arm"]:
                arm_same_swap.append(a["arm"] == b["arm"])
        for b in s:
            if b["target"] is not None:
                toward_donor.append(_dist(b["target"], b["donor_truth"]["target"]) < _dist(b["target"], b["truth"]["target"]))
        for a in o:
            if a["arm"]:
                arm_true.append(a["arm"] == ("left" if a["truth"]["target"][0] < 500 else "right"))
    swap_err_donor = [d for b in swap if (d := _dist(b["target"], b["donor_truth"]["target"])) is not None]
    return {
        "replies": len(replies),
        "target_stated_share": _share([r["target"] is not None for r in own]),
        "target_err_median": _median(target_err),
        "target_err_within_50": _share([d <= 50 for d in target_err]),
        "target_err_within_100": _share([d <= 100 for d in target_err]),
        "gripper_stated_share": _share([r["gripper"] is not None for r in own]),
        "gripper_err_median": _median(grip_err),
        "target_shift_own_own_median": _median(own_own),
        "target_shift_own_swap_median": _median(own_swap),
        "swap_reading_closer_to_donor_truth": _share(toward_donor),
        "swap_target_err_vs_donor_median": _median(swap_err_donor),
        "arm_same_own_own": _share(arm_same_own),
        "arm_same_own_swap": _share(arm_same_swap),
        "arm_matches_target_side": _share(arm_true),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", required=True, type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--contract", required=True, type=Path)
    p.add_argument("--contract-model", default=None, help="Hub id for the contract's tokenizer.")
    p.add_argument("--samples", type=int, default=2, help="Requests per row per image (own, swapped).")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--reset-concurrency", type=int, default=8)
    p.add_argument("--request-concurrency", type=int, default=32)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.contract_model:
        text = re.sub(
            r"^model_name_or_path:.*$", f"model_name_or_path: {args.contract_model}", args.contract.read_text(), flags=re.M
        )
        args.out.mkdir(parents=True, exist_ok=True)
        args.contract = args.out / "contract.yaml"
        args.contract.write_text(text)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
