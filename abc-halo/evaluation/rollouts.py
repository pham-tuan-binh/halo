#!/usr/bin/env python
"""Rollout-only experiment driver: GRPO-shaped groups of ``abc_code`` episodes against a served model.

Each row of ``--rows`` is one group: ``--samples`` episodes on the same task, seed and
perturbation. Every episode runs through Halo's own eval episode loop
(``halo.environments.rollouts.eval_runner.run_episode``) with the environment and the
rollout contract built from the training config, exactly as ``eval_abc.py`` does, so
prompts, ``max_turns``, token caps and temperature match the training run.

Added over ``eval_abc.py``: per-turn token usage and latency from the server's replies,
per-episode simulator wall and thread-CPU seconds, per-process RSS and CPU, and the
server's token counters before and after. Episodes are spread over ``--processes`` spawn
processes (as Halo spreads them over Ray actors), ``--concurrency`` at a time in each.

    ~/halo-env/bin/python abc-halo/baseline-sample/rollouts/rollouts.py --rows q1/rows.jsonl --samples 8 \\
        --model Qwen/Qwen3.5-4B --base-url http://localhost:8000/v1 --out runs/q1-4b \\
        --processes 4 --concurrency 8

Expect ``<out>/episodes.jsonl`` (one record per episode), ``<out>/trajectories.jsonl``
(trimmed full trajectories of the first ``--keep-trajectories`` groups per task),
``<out>/workers.jsonl`` and ``<out>/run.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import json
import multiprocessing as mp
import os
import re
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

_HALO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CONFIG = _HALO_ROOT / "abc-halo/configs/grpo-abc-text.yaml"
_ALIVE = Path.home() / "pilot_alive"
_TRIM_CHARS = 6000
_usage: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar(
    "usage", default=None
)


def _contract_for(model: str, config: Path, out: Path) -> Path:
    """A copy of the training config whose model is the served one (stop tokens come from its tokenizer)."""
    text = config.read_text()
    text = re.sub(r"^model_name_or_path:.*$", f"model_name_or_path: {model}", text, flags=re.M)
    path = out / "contract.yaml"
    path.write_text(text)
    return path


def _env_reused(info: dict[str, Any]) -> Any:
    backend = (info.get("scene_config") or {}).get("backend")
    return backend.get("env_reused") if isinstance(backend, dict) else None


def _install_probes() -> None:
    """Wrap the server call and the environment's simulator calls to record usage and timing."""
    import abc_halo.environment as envmod  # noqa: PLC0415
    from halo.environments.rollouts import eval_runner  # noqa: PLC0415

    original_completion = eval_runner.chat_completion

    async def recorded_completion(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        completion = await original_completion(*args, **kwargs)
        sink = _usage.get()
        if sink is not None:
            usage = completion.usage
            sink.append(
                {
                    "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                    "finish_reason": completion.choices[0].finish_reason,
                    "latency_s": round(time.perf_counter() - start, 3),
                    "provider": (getattr(completion, "model_extra", None) or {}).get("provider"),
                    "cost_usd": (getattr(usage, "model_extra", None) or {}).get("cost"),
                }
            )
        return completion

    eval_runner.chat_completion = recorded_completion

    original_open = envmod.AbcCodeEnvironment._open_episode

    def timed_open(self: Any, ctx: dict[str, Any], executor: Any) -> Any:
        start, cpu = time.perf_counter(), time.thread_time()
        episode, obs, info = original_open(self, ctx, executor)
        episode.pilot = {
            "reset_wall_s": time.perf_counter() - start,
            "reset_cpu_s": time.thread_time() - cpu,
            "step_wall_s": 0.0,
            "step_cpu_s": 0.0,
            "calls": 0,
            "env_reused": _env_reused(info),
        }
        return episode, obs, info

    envmod.AbcCodeEnvironment._open_episode = timed_open

    original_call = envmod._Episode.call

    async def timed_call(self: Any, fn: Any, *args: Any) -> Any:
        stats = self.__dict__.setdefault(
            "pilot", {"step_wall_s": 0.0, "step_cpu_s": 0.0, "calls": 0}
        )

        def run() -> Any:
            start, cpu = time.perf_counter(), time.thread_time()
            try:
                return fn(*args)
            finally:
                stats["step_cpu_s"] += time.thread_time() - cpu
                stats["step_wall_s"] += time.perf_counter() - start

        stats["calls"] += 1
        return await original_call(self, run)

    envmod._Episode.call = timed_call

    original_grade = envmod.AbcCodeEnvironment._grade_episode

    def grade(self: Any, trajectory: Any, context: Any = None) -> Any:
        episode = self._abc_episodes.get(trajectory.info.get("abc_episode", ""))
        result = original_grade(self, trajectory, context)
        if episode is not None:
            trajectory.info["pilot_sim"] = {
                k: round(v, 3) if isinstance(v, float) else v
                for k, v in getattr(episode, "pilot", {}).items()
            }
        return result

    envmod.AbcCodeEnvironment._grade_episode = grade


def _trim_content(content: Any) -> Any:
    if isinstance(content, str):
        if len(content) <= _TRIM_CHARS:
            return content
        half = _TRIM_CHARS // 2
        return (
            content[:half]
            + f"\n[... {len(content) - _TRIM_CHARS} chars trimmed ...]\n"
            + content[-half:]
        )
    if isinstance(content, list):
        return [
            {"type": "text", "text": "[image]"}
            if isinstance(p, dict) and p.get("type") == "image_url"
            else {**p, "text": _trim_content(p.get("text", ""))}
            if isinstance(p, dict)
            else p
            for p in content
        ]
    return content


def _trimmed(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "role": m.get("role"),
            "content": _trim_content(m.get("content")),
            **({"reasoning": _trim_content(m["reasoning"])} if m.get("reasoning") else {}),
        }
        for m in trajectory.get("messages", [])
    ]


def _rss_sampler(stop: threading.Event, peak: dict[str, float]) -> None:
    import psutil  # noqa: PLC0415

    me = psutil.Process()
    while not stop.wait(2.0):
        try:
            procs = [me, *me.children(recursive=True)]
            rss = sum(p.memory_info().rss for p in procs if p.is_running())
        except psutil.Error:
            continue
        gb = rss / 2**30
        peak["peak_tree_rss_gb"] = max(peak.get("peak_tree_rss_gb", 0.0), gb)
        peak["samples"] = peak.get("samples", 0) + 1
        peak["mean_tree_rss_gb"] = (
            peak.get("mean_tree_rss_gb", 0.0)
            + (gb - peak.get("mean_tree_rss_gb", 0.0)) / peak["samples"]
        )


async def _run_items(
    args: argparse.Namespace, worker: int, items: list[dict[str, Any]], out: Path
) -> None:
    from halo.entrypoints.eval_contract import load_training_contract  # noqa: PLC0415
    from halo.environments.episodes.messages import task_prompt  # noqa: PLC0415
    from halo.environments.registry import build_environment  # noqa: PLC0415
    from halo.environments.rollouts import eval_runner  # noqa: PLC0415

    contract = load_training_contract(str(args.contract))
    env_kwargs = {**contract.env_config.to_env_config(), **json.loads(args.env_kwargs)}
    env_kwargs["observation"] = args.observation
    env = build_environment("abc_code", env_kwargs)
    rollout = contract.rollout_config(env)
    from dataclasses import replace  # noqa: PLC0415

    rollout = replace(rollout, model_name=args.model)
    if args.request_timeout:
        # A slow study GPU (L4) must not cut turns the training node would finish in time.
        rollout = replace(rollout, request_timeout=float(args.request_timeout))
    env.verify_backend()
    extra_body = eval_runner.resolve_eval_extra_body(env, rollout)
    from openai import AsyncOpenAI  # noqa: PLC0415

    api_key = os.environ.get(args.api_key_env, "EMPTY") if args.api_key_env else "EMPTY"
    client = AsyncOpenAI(base_url=args.base_url, api_key=api_key, timeout=600, max_retries=2)
    semaphore = asyncio.Semaphore(args.concurrency)
    episodes = open(out / f"episodes.{worker}.jsonl", "w")
    trajectories = open(out / f"trajectories.{worker}.jsonl", "w")
    lock = asyncio.Lock()

    async def one(item: dict[str, Any]) -> None:
        row = item["row"]
        context = {
            k: row.get(k)
            for k in (
                "task",
                "seed",
                "perturbation",
                "sdk_profile",
                "depth_source",
                "max_physics_steps",
                "reset",
            )
        }
        async with semaphore:
            usage: list[dict[str, Any]] = []
            _usage.set(usage)
            start = time.perf_counter()
            error = None
            try:
                traj = await eval_runner.run_episode(
                    env,
                    task_prompt(row["prompt"]),
                    context,
                    client,
                    rollout=rollout,
                    extra_body=extra_body,
                )
                sample = eval_runner._sample_record(env, traj, 1.0)
                serial = eval_runner.serialize_trajectory(traj)
                # The serialized message drops a turn's reasoning (to_dict keeps CoT out): keep it beside the content.
                for message, record_ in zip(traj.messages, serial["messages"]):
                    if message.thinking:
                        record_["reasoning"] = message.thinking
            except Exception as exc:  # one bad episode must not sink the batch
                error = f"{type(exc).__name__}: {exc}"[:500]
                traceback.print_exc()
                sample, serial = {"reward": None, "success": None}, {"info": {}, "messages": []}
            wall = time.perf_counter() - start
        info = serial.get("info", {})
        outcome = info.get("abc_outcome") or {}
        abc = info.get("abc") or {}
        record = {
            "group": row["id"],
            "sample": item["sample"],
            "task": row["task"],
            "seed": row["seed"],
            "perturbation": row.get("perturbation"),
            "sdk_profile": row.get("sdk_profile"),
            "depth_source": row.get("depth_source"),
            "observation": args.observation,
            "model": args.model,
            "objective": sample.get("reward"),
            "success": sample.get("success"),
            "invalid": sample.get("error") or info.get("episode_invalid_reason") or error,
            "generation_error": sample.get("generation_error"),
            "native_reward": outcome.get("native_reward"),
            "reset_reward": outcome.get("reset_reward"),
            "improvement": outcome.get("improvement"),
            "terminal_reason": outcome.get("terminal_reason"),
            "handover_verdict": outcome.get("handover_verdict"),
            "cells": outcome.get("cells"),
            "no_code_turns": outcome.get("no_code_turns"),
            "physics_steps": outcome.get("physics_steps"),
            "rung_metrics": outcome.get("rung_metrics"),
            "ever_success": outcome.get("ever_success"),
            "success_at_end": outcome.get("success_at_end"),
            "done_called": outcome.get("done_called"),
            "done_message": outcome.get("done_message"),
            "turns": sum(1 for m in serial.get("messages", []) if m.get("role") == "assistant"),
            "usage": usage,
            # Each assistant turn's full reasoning text (None when no turn reasoned): reasoning/count_tokens.py
            "reasoning": [m.get("reasoning") for m in serial.get("messages", []) if m.get("role") == "assistant"]
            if any(m.get("reasoning") for m in serial.get("messages", []))
            else None,
            "wall_s": round(wall, 2),
            "sim": info.get("pilot_sim"),
            "eval_stats": info.get("eval_stats"),
            "instruction": abc.get("instruction"),
            "perturbation_sample": abc.get("perturbation"),
            "reset_type": row.get("reset_type"),
            "reset_bin": row.get("reset_bin"),
            "worker": worker,
        }
        async with lock:
            episodes.write(json.dumps(record, default=str) + "\n")
            episodes.flush()
            if item["keep"] or (record["objective"] or 0.0) > 0:
                trajectories.write(
                    json.dumps(
                        {
                            **{
                                k: record[k]
                                for k in (
                                    "group",
                                    "sample",
                                    "task",
                                    "seed",
                                    "objective",
                                    "success",
                                    "cells",
                                    "observation",
                                    "model",
                                    "reset_bin",
                                )
                            },
                            "messages": _trimmed(serial),
                        },
                        default=str,
                    )
                    + "\n"
                )
                trajectories.flush()
        _ALIVE.touch(exist_ok=True)
        print(
            f"episode worker={worker} task={record['task']} seed={record['seed']} sample={record['sample']} "
            f"objective={record['objective']} success={record['success']} turns={record['turns']} "
            f"wall_s={record['wall_s']} invalid={record['invalid']!r}",
            flush=True,
        )

    try:
        await asyncio.gather(*[one(item) for item in items])
    finally:
        episodes.close()
        trajectories.close()
        env.close()


def _worker(args: argparse.Namespace, worker: int, items: list[dict[str, Any]], out: Path) -> None:
    sys.path.insert(0, str(_HALO_ROOT))
    from abc_halo.runtime import select_gl_backend  # noqa: PLC0415

    select_gl_backend()
    _install_probes()
    stop, peak = threading.Event(), {}
    sampler = threading.Thread(target=_rss_sampler, args=(stop, peak), daemon=True)
    sampler.start()
    start = time.perf_counter()
    asyncio.run(_run_items(args, worker, items, out))
    stop.set()
    times = os.times()
    summary = {
        "worker": worker,
        "episodes": len(items),
        "wall_s": round(time.perf_counter() - start, 1),
        "cpu_self_s": round(times.user + times.system, 1),
        "cpu_children_s": round(times.children_user + times.children_system, 1),
        **{k: round(v, 3) for k, v in peak.items()},
    }
    with open(out / "workers.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")


def _server_metrics(base_url: str) -> dict[str, float]:
    root = base_url.rstrip("/").removesuffix("/v1")
    wanted = (
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:request_success_total",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
    )
    out: dict[str, float] = {}
    try:
        text = urllib.request.urlopen(f"{root}/metrics", timeout=10).read().decode()
    except OSError:
        return out
    for line in text.splitlines():
        for name in wanted:
            if line.startswith(name):
                out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", required=True, type=Path, help="JSONL rows, one GRPO group each.")
    p.add_argument("--samples", type=int, default=8, help="Episodes per row (group size).")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--observation", choices=["text", "image"], default="text")
    p.add_argument("--sdk-profile", default=None, help="Override every row's sdk_profile.")
    p.add_argument("--perturbation", default=None, help="Override every row's perturbation.")
    p.add_argument(
        "--depth-source", default=None, help="Set every row's depth_source (minimal_depth)."
    )
    p.add_argument("--tasks", nargs="*", default=None, help="Keep only these tasks.")
    p.add_argument("--groups-per-task", type=int, default=None)
    p.add_argument("--training-config", type=Path, default=_DEFAULT_CONFIG)
    p.add_argument(
        "--contract-model",
        default=None,
        help="Hub id for the contract's tokenizer when --model is an API alias.",
    )
    p.add_argument(
        "--request-timeout",
        type=float,
        default=None,
        help="Override the contract's per-request timeout in seconds (slow study GPU).",
    )
    p.add_argument(
        "--api-key-env", default=None, help="Environment variable holding the endpoint's API key."
    )
    p.add_argument(
        "--env-kwargs", default="{}", help="JSON laid over the config's environment_kwargs."
    )
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--concurrency", type=int, default=8, help="Concurrent episodes per process.")
    p.add_argument(
        "--keep-trajectories",
        type=int,
        default=1,
        help="Groups per task whose trajectories are saved.",
    )
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    if args.tasks:
        rows = [r for r in rows if r["task"] in args.tasks]
    per_task: dict[str, int] = {}
    kept = []
    for row in rows:
        n = per_task.get(row["task"], 0)
        if args.groups_per_task is not None and n >= args.groups_per_task:
            continue
        per_task[row["task"]] = n + 1
        if args.sdk_profile:
            row["sdk_profile"] = args.sdk_profile
        if args.depth_source:
            row["depth_source"] = args.depth_source
        if args.perturbation:
            row["perturbation"] = args.perturbation
        row["_rank"] = n
        kept.append(row)
    if not kept:
        raise SystemExit(f"No rows left in {args.rows} for tasks={args.tasks!r}")
    args.out.mkdir(parents=True, exist_ok=True)
    args.contract = _contract_for(args.contract_model or args.model, args.training_config, args.out)
    # Samples of a group interleave over processes, as a group's episodes spread over Ray actors.
    items = [
        {"row": row, "sample": s, "keep": row["_rank"] < args.keep_trajectories and s < 4}
        for s in range(args.samples)
        for row in kept
    ]
    shards = [items[i :: args.processes] for i in range(args.processes)]
    before = _server_metrics(args.base_url)
    start = time.time()
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=_worker, args=(args, i, shard, args.out))
        for i, shard in enumerate(shards)
        if shard
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    wall = time.time() - start
    after = _server_metrics(args.base_url)
    for name in ("episodes", "trajectories"):
        with open(args.out / f"{name}.jsonl", "w") as merged:
            for i in range(args.processes):
                part = args.out / f"{name}.{i}.jsonl"
                if part.exists():
                    merged.write(part.read_text())
                    part.unlink()
    run = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "groups": len(kept),
        "episodes": len(items),
        "wall_s": round(wall, 1),
        "server_delta": {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after},
        "exit_codes": [proc.exitcode for proc in procs],
        "started_unix": start,
    }
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"run_done out={args.out} episodes={len(items)} wall_s={wall:.0f}")


if __name__ == "__main__":
    tempfile.tempdir = tempfile.gettempdir()
    main()
