"""Roll out a served student and snapshot the simulator at the end of every student turn.

The episode runs through ``abc_halo.environment.AbcCodeEnvironment`` itself (the
rollout contract's ``environment_kwargs`` and ``max_turns``), so the student sees the
prompts it was trained on; its replies come from an OpenAI-compatible server (vLLM
serving the adapter as LoRA) with the contract's sampling (temperature, token cap,
thinking off). After each turn the backend's full state is captured
(``backend.snapshot.capture_state``) together with runner-side metrics of where the
student left the gripper: its horizontal distance and direction to the rung target,
height above the target's top, whether the last motion moved it away, whether a
motion was unreachable, whether an object was nudged. These states are where the
teacher demonstrates next (``teacher-v4``). Needs Halo importable.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..backend.snapshot import capture_state
from .privileged import Oracle

#: Feedback text a cell prints when a motion was refused (the SDK's error text).
_UNREACHABLE = ("nreachable", "cannot reach", "not with the requested orientation", "out of reach")


def _metrics(oracle: Oracle, previous: dict[str, Any] | None, feedback: str) -> dict[str, Any]:
    """Where the student left the gripper, measured in the simulator (never shown to anyone)."""
    target = oracle.target()
    c = np.asarray(target.center)
    arms = {}
    for arm in ("left", "right"):
        p = np.asarray(oracle.tool(arm))
        d = c[:2] - p[:2]
        arms[arm] = {
            "dist_xy_cm": round(float(np.hypot(*d)) * 100, 2),
            "dir_deg": round(math.degrees(math.atan2(d[1], d[0])) % 360, 1),
            "above_top_cm": round(float(p[2] - target.top_z_m) * 100, 2),
        }
    arm = min(arms, key=lambda a: arms[a]["dist_xy_cm"])
    score = oracle.rung.evaluate()
    rm = score.get("rung_metrics") or {}
    m = {
        "arm": arm,
        **arms[arm],
        "other_arm_dist_xy_cm": arms["right" if arm == "left" else "left"]["dist_xy_cm"],
        "objective": round(float(score.get("reward") or 0.0), 4),
        "success": bool(score.get("success")),
        "max_displacement_cm": round(float(rm.get("max_displacement_m") or 0.0) * 100, 2),
        "unreachable": any(k in feedback for k in _UNREACHABLE),
    }
    m["moved_away"] = bool(previous and m["dist_xy_cm"] > previous["dist_xy_cm"] + 1.0)
    m["too_high"] = m["above_top_cm"] > 12.0
    m["nudged"] = m["max_displacement_cm"] > 1.5
    return m


def _chat(
    client: Any, model: str, messages: list[dict[str, Any]], sampling: dict[str, Any]
) -> tuple[str, str, int]:
    r = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=sampling["temperature"],
        max_tokens=sampling["max_tokens"],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    choice = r.choices[0]
    return (
        choice.message.content or "",
        choice.finish_reason or "stop",
        int(r.usage.completion_tokens),
    )


def rollout(
    row: dict[str, Any],
    *,
    environment_kwargs: dict[str, Any],
    max_turns: int,
    sampling: dict[str, Any],
    base_url: str,
    model: str,
    out_dir: str | Path,
    sample: int = 0,
) -> dict[str, Any]:
    """One student episode on ``row``; every non-final turn's state goes to ``states/<episode>.jsonl``."""
    from abc_halo.environment import AbcCodeEnvironment  # noqa: PLC0415  (needs Halo)
    from openai import OpenAI  # noqa: PLC0415

    client = OpenAI(base_url=base_url, api_key="none", timeout=sampling.get("timeout_s", 600))
    env = AbcCodeEnvironment(**{**environment_kwargs, "max_turns": max_turns})
    ctx = {
        k: row[k]
        for k in ("task", "seed", "perturbation", "sdk_profile", "max_physics_steps")
        if k in row
    }
    eid = f"{row['task']}-s{row['seed']}-{row.get('perturbation', 'none')}-k{sample}"
    t0 = time.time()
    out = Path(out_dir)
    try:
        ids, steps = env.reset([row.get("prompt", "")], [ctx])
    except Exception as e:  # a scene without a valid rung target: not an episode
        env.close()
        return {"id": eid, "ok": False, "error": f"reset: {type(e).__name__}: {e}"[:300]}
    episode_id, step = ids[0], steps[0]
    record: dict[str, Any] = {
        "id": eid,
        "ok": True,
        "task": row["task"],
        "seed": int(row["seed"]),
        "turns": [],
    }
    previous = None
    tokens = 0
    try:
        for turn in range(1, max_turns + 1):
            traj = env._trajectories[episode_id]
            episode = env._abc_episodes[traj.info["abc_episode"]]
            text, finish, n = _chat(client, model, step.observation, sampling)
            tokens += n
            step = env.step([episode_id], [text], [{"finish_reason": finish}])[0]
            feedback = ""
            last = step.observation[-1]["content"] if step.observation else ""
            if isinstance(last, list):
                feedback = " ".join(p.get("text", "") for p in last if p.get("type") == "text")
            else:
                feedback = str(last)
            oracle = Oracle(episode.env)
            m = _metrics(oracle, previous, feedback)
            m["turn"] = turn
            record["turns"].append(m)
            if step.done:
                break
            # A state the episode goes on from: snapshot it (the next turn's start).
            snap = capture_state(episode.env.backend)
            (out / "states").mkdir(parents=True, exist_ok=True)
            with open(out / "states" / f"{eid}.jsonl", "a") as f:
                f.write(
                    json.dumps(
                        {
                            "state_id": f"{eid}-t{turn}",
                            "task": row["task"],
                            "seed": int(row["seed"]),
                            "perturbation": row.get("perturbation", "none"),
                            "sdk_profile": ctx.get("sdk_profile"),
                            "student_episode": eid,
                            "turn": turn,
                            "metrics": m,
                            "snapshot": snap.to_b64(),
                        }
                    )
                    + "\n"
                )
            previous = m
            if tokens > sampling.get("max_episode_tokens", 15000):
                break
        grade = env._grade_episode(env._trajectories[episode_id])
        record.update(
            {
                "objective": float(grade.objective) if hasattr(grade, "objective") else None,
                "success": bool((record["turns"] or [{}])[-1].get("success")),
                "tokens": tokens,
                "wall_s": round(time.time() - t0, 1),
            }
        )
    except Exception as e:  # a crashed sandbox or server: the episode is dropped, its states kept
        record.update({"ok": False, "error": f"{type(e).__name__}: {e}"[:300]})
    finally:
        env.cleanup([episode_id])
        env.close()
    return record
