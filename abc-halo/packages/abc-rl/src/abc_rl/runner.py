"""Episode loop shared by every policy, and the policy registry.

::

    from abc_rl.runner import register_policy, make_policy
    register_policy("scripted:handover", factory)          # exact spec
    register_policy("vlm", factory, prefix=True)            # "vlm:<rest>" -> factory(spec_rest="<rest>", **kw)
    policy = make_policy("scripted:handover", **kwargs)

``make_policy`` lazily imports the module that owns a spec's namespace
(``scripted`` -> ``abc_rl.policies.scripted``, ``vlm`` -> ``abc_rl.policies.vlm``);
importing that module must call ``register_policy``. A spec can also be a
``module:attr`` entry string (``pkg.mod:ClassOrFactory``) when no registered
name matches.

Optional policy attributes read by the runner: ``env_overrides`` (EnvConfig
fields applied before reset, e.g. ``{"enable_depth": True}``),
``policy.last_metadata`` (dict: ``raw_text``, ``reasoning``, ``usage``,
``latency_s``, ``model``, ... anything JSON-able) and ``policy.metadata``
(static dict recorded once).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import logging
import time
import traceback
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from abc_harness.contract import EpisodeLimits, Policy

from .env import AbcCodeEnv, EnvConfig, InfrastructureError
from .trace import TraceRecorder, new_run_id

log = logging.getLogger(__name__)

PolicyFactory = Callable[..., Policy]
_REGISTRY: dict[str, PolicyFactory] = {}
_PREFIX: dict[str, PolicyFactory] = {}
_IMPORT_ERRORS: dict[str, str] = {}  # namespace -> why its module failed to import
NAMESPACE_MODULES = {
    "scripted": "abc_rl.policies.scripted",
    "vlm": "abc_rl.policies.vlm",
    "replay": "abc_rl.cli",
    "cells": "abc_rl.cli",
}


class NoOpPolicy:
    """Ends the episode without executing a cell; the low anchor of `abc-rl validate`."""

    name = "noop"

    def reset(self, observation: Any) -> None:
        pass

    def act(self, observation: Any) -> None:
        return None


def register_policy(spec: str, factory: PolicyFactory, *, prefix: bool = False) -> None:
    """Register ``factory`` under ``spec``; ``prefix=True`` also matches ``"<spec>:<rest>"``."""
    (_PREFIX if prefix else _REGISTRY)[spec] = factory


def _noop_factory(**_: Any) -> NoOpPolicy:
    return NoOpPolicy()


def registered_policies() -> list[str]:
    """Every registered spec; namespaces whose module fails to import are in ``policy_import_errors``."""
    for ns, mod in NAMESPACE_MODULES.items():
        try:
            importlib.import_module(mod)
            _IMPORT_ERRORS.pop(ns, None)
        except Exception as e:  # reported by policy_import_errors(), not fatal for the listing
            _IMPORT_ERRORS[ns] = f"{type(e).__name__}: {e}"
    return sorted(_REGISTRY) + [f"{p}:*" for p in sorted(_PREFIX)]


def policy_import_errors() -> dict[str, str]:
    """Namespace -> import error from the last ``registered_policies()`` call."""
    return dict(_IMPORT_ERRORS)


_REGISTRY["noop"] = _noop_factory


def _lookup(spec: str) -> tuple[PolicyFactory, str | None] | None:
    if spec in _REGISTRY:
        return _REGISTRY[spec], None
    for p in sorted(_PREFIX, key=len, reverse=True):
        if spec == p or spec.startswith(p + ":"):
            return _PREFIX[p], spec[len(p) + 1 :] if spec != p else ""
    return None


def make_policy(spec: str, **kwargs: Any) -> Policy:
    """Build the policy for ``spec``; an unknown spec lists the registered ones."""
    found = _lookup(spec)
    if found is None:
        ns = spec.split(":", 1)[0]
        mod = NAMESPACE_MODULES.get(ns)
        if mod is not None:
            importlib.import_module(mod)  # let ImportError surface: it explains what is missing
            found = _lookup(spec)
    if found is None and ":" in spec and "." in spec.split(":", 1)[0]:
        mod_name, attr = spec.split(":", 1)
        obj = getattr(importlib.import_module(mod_name), attr)
        return obj(**kwargs)
    if found is None:
        raise ValueError(f"Expected policy spec in {registered_policies()}, got {spec!r}")
    factory, rest = found
    if rest is not None:
        return factory(spec_rest=rest, **kwargs)
    return factory(**kwargs)


# --------------------------------------------------------------------------- #
@dataclass
class EpisodeSummary:
    """One episode's outcome as written to ``summary`` and ``summary.json``."""

    run_id: str
    run_dir: str
    task: str
    seed: int
    policy: str
    terminal_reason: str | None
    success: bool  # terminal_reason == "success"
    native_reward: float  # native reward after the last cell
    settled_reward: float | None = None
    settled_success: bool | None = None
    reset_reward: float | None = None  # native value right after reset
    improvement: float | None = None  # settled reward over the reset baseline, in [0, 1]
    ever_success: bool = False
    handover_verdict: str | None = None
    object_lost_at_reset: bool = False  # upstream spawn launched an object; not attributable
    turns: int = 0
    physics_steps: int = 0
    sim_time_s: float = 0.0
    wall_time_s: float = 0.0
    infrastructure_failure: bool = False
    error: str | None = None
    cell_statuses: list[str] = field(default_factory=list)

    @property
    def reward(self) -> float:
        """Episode reward: native evaluator value after the last cell (not a sum over turns)."""
        return self.native_reward

    @property
    def metrics(self) -> dict[str, float]:
        m = {
            "episode/success": float(self.success),
            "episode/ever_success": float(self.ever_success),
            "episode/settled_success": float(bool(self.settled_success)),
            "episode/settled_reward": float(self.settled_reward or 0.0),
            "episode/reset_reward": float(self.reset_reward or 0.0),
            "episode/improvement": float(self.improvement or 0.0),
            "episode/turns": float(self.turns),
            "episode/physics_steps": float(self.physics_steps),
            "episode/sim_time_s": float(self.sim_time_s),
            "episode/object_lost_at_reset": float(self.object_lost_at_reset),
        }
        if self.handover_verdict is not None:
            m["handover/completed"] = float(self.handover_verdict == "completed")
        return m

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "reward": self.reward, "metrics": self.metrics}


def _policy_name(policy: Any, spec: str | None) -> str:
    return spec or getattr(policy, "name", None) or type(policy).__name__


def run_episode(
    env: AbcCodeEnv,
    policy: Policy,
    task: str,
    seed: int,
    limits: EpisodeLimits | None = None,
    out_dir: str | Path | None = None,
    *,
    options: dict[str, Any] | None = None,
    policy_spec: str | None = None,
    runs_root: str | Path = "runs",
) -> EpisodeSummary:
    """reset -> policy.reset(obs) -> loop act/step/record until terminated/truncated/None."""
    pname = _policy_name(policy, policy_spec)
    overrides = dict(getattr(policy, "env_overrides", None) or {})
    if overrides:
        # Policies may declare sensor needs (e.g. depth); config is only read at reset.
        env.config = dataclasses.replace(env.config, **overrides)
    if out_dir is None:
        out_dir = Path(runs_root) / new_run_id(task, seed, pname)
    out_dir = Path(out_dir)
    rec = TraceRecorder(out_dir, video_fps=env.config.video_fps)
    t0 = time.perf_counter()
    summary = EpisodeSummary(
        run_id=rec.run_id,
        run_dir=str(out_dir),
        task=task,
        seed=int(seed),
        policy=pname,
        terminal_reason=None,
        success=False,
        native_reward=0.0,
    )
    statuses: list[str] = []
    final: dict[str, Any] = {}
    last_info: dict[str, Any] = {}
    try:
        obs, info = env.reset(task=task, seed=seed, limits=limits, options=options)
    except InfrastructureError as e:
        summary.terminal_reason, summary.infrastructure_failure, summary.error = (
            "infrastructure_failure",
            True,
            str(e),
        )
        rec.doc.update({"task": task, "seed": seed, "policy": {"name": pname}, "error": str(e)})
        rec.finish({**summary.to_dict()})
        return summary
    rec.start(
        obs=obs,
        info=info,
        policy_name=pname,
        policy_metadata=getattr(policy, "metadata", None),
        frames=env.pop_video_frames(),
    )
    reward = float((info.get("native") or {}).get("reward") or 0.0)
    lost_at_reset = bool((info.get("scene_config") or {}).get("object_lost_at_reset", False))
    code: str | None = None
    try:
        try:
            policy.reset(obs)
        except Exception as e:
            raise _PolicyCrash(e) from e
        while True:
            try:
                tp = time.perf_counter()
                code = policy.act(obs)
                act_s = time.perf_counter() - tp
            except Exception as e:
                raise _PolicyCrash(e) from e
            meta = dict(getattr(policy, "last_metadata", None) or {})
            meta.setdefault("act_wall_s", round(act_s, 4))
            if code is None:
                rec.record_policy_end("policy_returned_none")
                end = env.end_episode()
                summary.terminal_reason = end.get("terminal_reason") or env.terminal_reason
                final = end.get("final") or {}
                if end.get("diagnostics"):
                    last_info = {**last_info, "diagnostics": end["diagnostics"]}
                break
            obs, reward, terminated, truncated, info = env.step(code)
            last_info = info
            statuses.append(str(obs.cell_status))
            rec.record_step(
                code=code,
                obs=obs,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                info=info,
                policy_output=meta,
                frames=env.pop_video_frames(),
            )
            if terminated or truncated:
                summary.terminal_reason = info.get("terminal_reason")
                final = info.get("final") or {}
                break
    except _PolicyCrash as pc:
        e = pc.__cause__ or pc
        env.mark_infrastructure_failure(repr(e))
        summary.terminal_reason, summary.infrastructure_failure = "infrastructure_failure", True
        summary.error = f"policy/provider: {type(e).__name__}: {e}"
        rec.record_policy_end("policy_exception", traceback.format_exc(limit=5))
    except InfrastructureError as e:
        summary.terminal_reason, summary.infrastructure_failure = "infrastructure_failure", True
        summary.error = str(e)
        partial = getattr(e, "partial_result", None)
        rec.record_infrastructure_failure(
            code=code,
            partial_cell=None if partial is None else partial.to_dict(),
            error=traceback.format_exc(limit=5),
            budgets=env.budgets() if env.task is not None else None,
            time_s=getattr(env.backend, "time_s", None),
        )
    finally:
        frames = env.pop_video_frames()
        diag = last_info.get("diagnostics") or {}
        # Series (held_by strips) are only computed at episode end; a crash skips that.
        if not any("held_by" in o for o in (diag.get("objects") or {}).values()):
            try:
                diag = env.diagnostics_snapshot(series=True) or diag
            except Exception:
                pass
        if diag:
            rec.doc["diagnostics"] = diag
        timeline = env.contact_timeline()
        if timeline is not None and len(timeline):
            rec.write_timeline(timeline.to_dict())
        # When the policy stops (act returned None) the env scores the state once more.
        summary.native_reward = float(final.get("reward_at_end", reward))
        summary.success = summary.terminal_reason == "success"
        summary.ever_success = bool(final.get("ever_success", last_info.get("ever_success", False)))
        summary.settled_reward = final.get("settled_reward")
        summary.settled_success = final.get("settled_success")
        summary.reset_reward = final.get("reset_reward")
        summary.improvement = final.get("improvement")
        summary.handover_verdict = diag.get("handover_verdict")
        summary.object_lost_at_reset = lost_at_reset or bool(diag.get("object_lost_at_reset"))
        # The env's own count includes a cell that crashed and the motions it executed.
        b = env.budgets()
        summary.turns = int(b["turns_used"])
        summary.physics_steps = int(b["physics_steps_used"])
        summary.sim_time_s = float(getattr(env.backend, "time_s", obs.robot_state.time_s))
        summary.wall_time_s = time.perf_counter() - t0
        summary.cell_statuses = statuses
        if final:
            rec.doc["final"] = final
        if env.terminal_reason is not None and summary.terminal_reason is None:
            summary.terminal_reason = env.terminal_reason
        rec.doc["terminal_reason"] = summary.terminal_reason
        rec.finish(summary.to_dict(), frames=frames)
        env.close()
    return summary


class _PolicyCrash(Exception):
    pass


# --------------------------------------------------------------------------- #
def parse_seeds(s: str | Iterable[int]) -> list[int]:
    """``"0-4,7"`` -> ``[0, 1, 2, 3, 4, 7]``; ranges are inclusive."""
    if not isinstance(s, str):
        return [int(x) for x in s]
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        try:
            if "-" in part:
                a, b = part.split("-")
                out.extend(range(int(a), int(b) + 1))
            elif part:
                out.append(int(part))
        except ValueError:
            raise ValueError(f"Expected seeds like '0-9' or '0,3,5', got {s!r}") from None
    return out


def aggregate(summaries: list[EpisodeSummary | dict[str, Any]]) -> dict[str, Any]:
    """Rates and means over valid episodes.

    Infrastructure failures and episodes whose object was lost at reset
    (upstream launches the cheese grater on handover seeds 1, 6, 9) are
    counted but excluded: neither outcome is attributable to the policy.
    """
    rows = [s.to_dict() if isinstance(s, EpisodeSummary) else s for s in summaries]
    infra = [r for r in rows if r.get("infrastructure_failure")]
    lost = [
        r for r in rows if not r.get("infrastructure_failure") and r.get("object_lost_at_reset")
    ]
    valid = [
        r for r in rows if not (r.get("infrastructure_failure") or r.get("object_lost_at_reset"))
    ]
    n = len(valid)
    reasons: dict[str, int] = {}
    verdicts: dict[str, int] = {}
    for r in rows:
        reasons[str(r.get("terminal_reason"))] = reasons.get(str(r.get("terminal_reason")), 0) + 1
    for r in valid:
        if r.get("handover_verdict"):
            verdicts[r["handover_verdict"]] = verdicts.get(r["handover_verdict"], 0) + 1
    return {
        "n_episodes": len(rows),
        "n_valid": n,
        "n_infrastructure_failures": len(infra),
        "n_object_lost_at_reset": len(lost),
        "success_rate": (sum(1 for r in valid if r.get("success")) / n) if n else None,
        "ever_success_rate": (sum(1 for r in valid if r.get("ever_success")) / n) if n else None,
        "mean_native_reward": (sum(float(r.get("native_reward") or 0) for r in valid) / n)
        if n
        else None,
        "mean_turns": (sum(int(r.get("turns") or 0) for r in valid) / n) if n else None,
        "terminal_reasons": reasons,
        "handover_verdicts": verdicts,
    }


def format_table(rows: list[dict[str, Any]]) -> str:
    """Fixed-width text table of episode summaries."""
    cols = [
        "run_id",
        "task",
        "seed",
        "policy",
        "terminal_reason",
        "success",
        "native_reward",
        "ever_success",
        "handover_verdict",
        "turns",
        "physics_steps",
    ]
    data = [
        [str(r.get(c, "")) if not isinstance(r.get(c), float) else f"{r[c]:.3f}" for c in cols]
        for r in rows
    ]
    w = [max(len(c), *(len(d[i]) for d in data)) if data else len(c) for i, c in enumerate(cols)]
    lines = ["  ".join(c.ljust(w[i]) for i, c in enumerate(cols))]
    lines += ["  ".join(d[i].ljust(w[i]) for i in range(len(cols))) for d in data]
    return "\n".join(lines)


def run_batch(
    policy_spec: str,
    task: str,
    seeds: Iterable[int] | str,
    *,
    config: EnvConfig | None = None,
    limits: EpisodeLimits | None = None,
    out_root: str | Path = "runs",
    options: dict | None = None,
    policy_kwargs: dict[str, Any] | None = None,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Sequential batch over seeds; writes ``<out_root>/<batch_id>/summary.json``."""
    batch_id = batch_id or new_run_id(task, None, policy_spec)
    root = Path(out_root) / batch_id
    root.mkdir(parents=True, exist_ok=True)
    summaries: list[EpisodeSummary] = []
    for seed in parse_seeds(seeds):
        env = AbcCodeEnv(config or EnvConfig())
        try:
            policy = make_policy(policy_spec, **(policy_kwargs or {}))
        except Exception as e:
            s = EpisodeSummary(
                run_id=f"s{seed}",
                run_dir="",
                task=task,
                seed=seed,
                policy=policy_spec,
                terminal_reason="infrastructure_failure",
                success=False,
                native_reward=0.0,
                infrastructure_failure=True,
                error=f"policy construction: {e!r}",
            )
            summaries.append(s)
            continue
        s = run_episode(
            env,
            policy,
            task,
            seed,
            limits,
            root / f"seed{seed:03d}",
            options=options,
            policy_spec=policy_spec,
        )
        summaries.append(s)
        log.info("seed %s: %s reward=%.3f", seed, s.terminal_reason, s.native_reward)
    out = {
        "batch_id": batch_id,
        "policy": policy_spec,
        "task": task,
        "aggregate": aggregate(summaries),
        "episodes": [s.to_dict() for s in summaries],
    }
    with open(root / "summary.json", "w") as f:
        json.dump(out, f, indent=1)
    return out
