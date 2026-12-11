"""Halo environment over one ABC-Sim code-as-policy episode (``abc_rl.env.AbcCodeEnv``).

Protocol: plain text. The assistant turn holds a short plan and one ```python
block; the block runs as one cell and its feedback comes back as the next user
turn. No tool schema reaches the server, so it is served without a tool parser.

Episode = one ``AbcCodeEnv`` episode built from the row context (``task``,
``seed``, ``perturbation``, ``sdk_profile``, ``depth_source``, ``max_physics_steps``, and an
optional ``reset`` start state from ``abc_rl.resets``). The grade is
the native evaluator's settled final value measured as improvement over the
reset state, ``clip((final - reset) / (1 - reset), 0, 1)``. A simulator or
sandbox crash, or a scene that lost an object at reset, marks the episode
invalid so it leaves the GRPO group baseline.

Every simulator call of an episode runs on that episode's own worker thread:
physics never blocks the actor's event loop, and a GL context is only ever used
from the thread that made it. ``abc_rl`` and MuJoCo are imported inside that
thread, so this module imports on any node that has Halo.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_SLICES_KEY,
    LAST_TURN_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.registry import register_environment
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

from abc_halo import prompts
from abc_halo.runtime import gl_available, select_gl_backend

logger = logging.getLogger(__name__)

ENVIRONMENT_TYPE = "abc_code"
OBSERVATION_MODES = ("text", "image")
#: Dataset columns the training config must name in ``context_fields``.
CONTEXT_FIELDS = (
    "task",
    "seed",
    "perturbation",
    "sdk_profile",
    "depth_source",
    "max_physics_steps",
    "reset",
)
CELL_STATUSES = ("ok", "error", "unreachable", "timeout", "budget_exhausted", "rejected")
# trajectory.info keys: the handle of the actor-side episode state, and the graded outcome.
_EPISODE_KEY = "abc_episode"
_OUTCOME_KEY = "abc_outcome"
_CLOSE_TIMEOUT_S = 60.0
#: Qwen-VL processors refuse an image with a side under one merged patch or an aspect ratio over 200, and the
#: server answers that request 400, which ends the episode as an error.
_MIN_IMAGE_SIDE_PX = 32
_MAX_IMAGE_ASPECT = 200


@dataclass
class _Episode:
    """Actor-side state of one episode; never pickled (the trajectory holds only its key)."""

    env: Any  # abc_rl.env.AbcCodeEnv
    executor: ThreadPoolExecutor
    task: Any  # abc_rl.tasks.TaskSpec
    physics_dt_s: float
    cell_statuses: dict[str, int] = field(default_factory=lambda: dict.fromkeys(CELL_STATUSES, 0))
    no_code_turns: int = 0
    done_message: str | None = None  # the done(...) message, when a cell called done()
    final: dict[str, Any] | None = None
    handover_verdict: str | None = None
    invalid_reason: str | None = None

    async def call(self, fn: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(self.executor, fn, *args)


class AbcCodeEnvironment(AsyncEnvironmentBase):
    """ABC-Sim bimanual manipulation, one Python cell per turn, graded by the native evaluator."""

    DEFAULT_MAX_TURNS = 12
    LENGTH_CUTOFF_NUDGE = prompts.LENGTH_CUTOFF_NUDGE
    EMPTY_TURN_NUDGE = prompts.EMPTY_TURN_NUDGE

    def __init__(
        self,
        observation: str = "text",
        sdk_profile: str = "minimal",
        perturbation: str = "none",
        sandbox: str = "subprocess",
        image_size: Sequence[int] = (480, 640),
        max_images_per_observation: int = 2,
        image_history_turns: int | str = 2,
        backend: str = "abc",
        enable_depth: bool = False,
        depth_source: str = "estimated",
        show_turn_budget: bool = True,
        end_on_success: bool = True,
        **kwargs: Any,
    ):
        """``observation``: ``text`` (feedback text only) or ``image`` (also the top view and the
        cell's ``show()`` images as ``image_url`` parts). ``sdk_profile`` and ``perturbation`` are
        defaults a row's context overrides. ``image_size`` is (height, width): 480x640 divides
        into whole 32 px patches. ``image_history_turns``: user turns that keep their images in
        image mode (``"all"``: every turn keeps them); older ones become text placeholders.
        ``show_turn_budget: false`` (contract v3) keeps every turn count and the turn cap out of
        the model's text; the cap is still enforced. ``end_on_success: false`` ("deployment mode")
        lets an episode run on past the task's success check: it ends only on done() or the
        (silent, with ``show_turn_budget: false``) cap. ``backend: fake`` runs
        ``abc_rl``'s kinematic stand-in (handover and bottle tasks only) for CPU tests.
        ``enable_depth`` renders depth for the ``full`` profile (scripted controllers).
        ``depth_source`` (``sim``, ``sim_noisy`` or ``estimated``; a row's context overrides it)
        is where the ``minimal_depth`` profile's depth comes from; other profiles ignore it."""
        super().__init__(**kwargs)
        if observation not in OBSERVATION_MODES:
            raise ValueError(
                f"Expected observation in {list(OBSERVATION_MODES)}, got {observation!r}"
            )
        if len(image_size) != 2 or min(int(v) for v in image_size) < 16:
            raise ValueError(f"Expected image_size as (height, width) >= 16 px, got {image_size!r}")
        keep_all = image_history_turns == "all"
        if max_images_per_observation < 1 or not (
            keep_all or (isinstance(image_history_turns, int) and image_history_turns >= 1)
        ):
            raise ValueError(
                "Expected max_images_per_observation >= 1 and image_history_turns >= 1 or 'all', "
                f"got {max_images_per_observation!r} and {image_history_turns!r}"
            )
        self.observation = observation
        self.sdk_profile = sdk_profile
        self.perturbation = perturbation
        self.sandbox = sandbox
        self.backend = backend
        self.enable_depth = bool(enable_depth)
        self.depth_source = depth_source
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.max_images_per_observation = int(max_images_per_observation)
        #: None keeps every user turn's images.
        self.image_history_turns = None if keep_all else int(image_history_turns)
        self.show_turn_budget = bool(show_turn_budget)
        self.end_on_success = bool(end_on_success)
        if observation == "image" and not keep_all:
            # Older frames are dropped from the view, so a turn's prompt is no prefix of the next one's.
            self.rewrites_history_in_view = True
        self._abc_episodes: dict[str, _Episode] = {}

    # ------------------------------------------------------------------ lifecycle
    def verify_backend(self) -> None:
        """Fail the launch when the ABC checkout or a renderer is missing on this node."""
        super().verify_backend()
        select_gl_backend()
        from abc_rl import upstream  # noqa: PLC0415  (after select_gl_backend)

        upstream.abc_root()
        if not gl_available():
            raise RuntimeError(
                "MuJoCo cannot render in this process (MUJOCO_GL="
                f"{os.environ.get('MUJOCO_GL')!r}): a cell that calls robot.look() would "
                "crash its episode. Install a GL backend (abc-halo/infra/sky/halo_container.sh installs "
                "OSMesa) or run the container with NVIDIA_DRIVER_CAPABILITIES including 'graphics'."
            )

    def _reset_single(
        self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None
    ) -> Trajectory:
        """Synchronous driver path (no running event loop)."""
        return asyncio.run(self._reset_single_async(prompt, context))

    def _step_single(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        """Synchronous driver path (no running event loop)."""
        return asyncio.run(self._step_single_async(trajectory, action, context))

    async def _reset_single_async(
        self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None
    ) -> Trajectory:
        ctx = dict(context or {})
        missing = [k for k in ("task", "seed") if ctx.get(k) is None]
        if missing:
            raise ValueError(
                f"Expected {missing} in the row context (context_fields: {list(CONTEXT_FIELDS)}), "
                f"got keys {sorted(ctx)}"
            )
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="abc-episode")
        try:
            episode, obs, info = await asyncio.get_running_loop().run_in_executor(
                executor, self._open_episode, ctx, executor
            )
        except BaseException:
            # Halo's driver cleans up only episodes whose reset returned.
            executor.shutdown(wait=False)
            raise
        key = uuid.uuid4().hex
        self._abc_episodes[key] = episode
        sdk = obs.sdk_description
        system = prompts.system_prompt(
            sdk,
            profile=episode.env.config.sdk_profile,
            observation=self.observation,
            max_images=self.max_images_per_observation,
            show_turn_budget=self.show_turn_budget,
        )
        text = prompts.first_turn_text(
            obs.instruction, self._state_text(obs), self._budget_text(episode, obs, turns_used=0)
        )
        scene = info["scene_config"]
        extra = {
            _EPISODE_KEY: key,
            EPISODE_SLICES_KEY: {
                "task": episode.task.name,
                "family": episode.task.family or episode.task.name,
                "rung": episode.task.rung or "full",
                **_reset_slices(scene.get("reset")),
            },
            "abc": {
                "task": episode.task.name,
                "abc_task": episode.task.abc_task,
                "seed": int(ctx["seed"]),
                "instruction": obs.instruction,
                "sdk_profile": episode.env.config.sdk_profile,
                "perturbation": scene.get("perturbation"),
                "depth_source": scene.get("depth_source"),
                "reset_reward": info["reset_reward"],
                "initial_state_hash": scene.get("initial_state_hash"),
                "prompt_version": prompts.prompt_version(
                    episode.env.config.sdk_profile, show_turn_budget=self.show_turn_budget
                ),
                "reset": scene.get("reset"),
            },
        }
        if episode.task.screen_lost_objects and scene.get("object_lost_at_reset"):
            lost = scene.get("objects_lost_at_reset")
            episode.invalid_reason = f"object_lost_at_reset: {lost}"
        return self._init_trajectory(
            [{"role": "user", "content": self._user_content(text, obs.images)}],
            ctx,
            system_prompt=system,
            extra_info=extra,
        )

    def _open_episode(
        self, ctx: dict[str, Any], executor: ThreadPoolExecutor
    ) -> tuple[_Episode, Any, dict]:
        """Worker thread: build and reset the ``AbcCodeEnv``."""
        select_gl_backend()
        from abc_harness.contract import EpisodeLimits  # noqa: PLC0415  (heavy, after GL selection)
        from abc_rl.env import AbcCodeEnv, EnvConfig  # noqa: PLC0415
        from abc_rl.tasks import get_task  # noqa: PLC0415

        spec = get_task(str(ctx["task"]))
        config = EnvConfig(
            image_size=self.image_size,
            auto_views=("top",) if self.observation == "image" else (),
            sandbox=self.sandbox,
            sdk_profile=str(ctx.get("sdk_profile") or self.sdk_profile),
            perturbation=ctx.get("perturbation") or self.perturbation,
            record_video=False,
            backend=self.backend,
            enable_depth=self.enable_depth,
            depth_source=str(ctx.get("depth_source") or self.depth_source),
            end_on_success=self.end_on_success,
        )
        physics = ctx.get("max_physics_steps") or spec.default_limits.max_physics_steps
        limits = EpisodeLimits(
            max_turns=self.max_turns,
            max_physics_steps=int(physics),
            session=spec.default_limits.session,
        )
        env = AbcCodeEnv(config)
        try:
            options = {"reset": ctx["reset"]} if ctx.get("reset") else None
            obs, info = env.reset(spec.name, int(ctx["seed"]), limits, options)
        except BaseException:
            env.close()
            raise
        dt = float(info["backend_info"].get("physics_dt_s") or 0.002)
        return _Episode(env=env, executor=executor, task=spec, physics_dt_s=dt), obs, info

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        ctx = context or {}
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not action.strip():
            return self._recover_empty_turn(trajectory, last_turn=last_turn)
        episode = self._episode_of(trajectory)
        from abc_rl.policies.text import extract_code  # noqa: PLC0415

        code = extract_code(action).code
        closing = last_turn or trajectory.num_turns >= self.max_turns
        if code is None:
            episode.no_code_turns += 1
            if closing:
                return await self._close(trajectory, episode)
            remaining = episode.env.budgets()["physics_steps_remaining"]
            budget = prompts.budget_text(
                self.max_turns - trajectory.num_turns if self.show_turn_budget else None,
                remaining,
                episode.physics_dt_s,
            )
            trajectory.add_message(
                Message.user(f"{prompts.NO_CODE_FEEDBACK}\n\n# Budgets\n{budget}")
            )
            return StepOutcome(trajectory, 0.0, False, False, {"no_code": True})
        try:
            obs, _, terminated, truncated, info = await episode.call(episode.env.step, code)
        except Exception as exc:  # the simulator or the sandbox failed, not the policy
            return self._infrastructure_failure(trajectory, episode, exc)
        status = obs.cell_status or "error"
        episode.cell_statuses[status] = episode.cell_statuses.get(status, 0) + 1
        cell = info.get("cell") or {}
        if cell.get("done_requested"):
            episode.done_message = str(cell.get("done_message") or "")
        ended = terminated or truncated
        if ended:
            self._record_final(trajectory, episode, info)
        last = not ended and self.max_turns - trajectory.num_turns <= 1
        text = prompts.observation_text(
            trajectory.num_turns,
            obs.feedback,
            self._state_text(obs),
            self._budget_text(episode, obs, turns_used=trajectory.num_turns),
            last=last,
            show_turn_budget=self.show_turn_budget,
        )
        trajectory.add_message(Message.user(self._user_content(text, obs.images)))
        if not ended and closing:
            return await self._close(trajectory, episode)
        return StepOutcome(
            trajectory, 0.0, ended, bool(truncated and not terminated), {"cell_status": status}
        )

    async def _close(self, trajectory: Trajectory, episode: _Episode) -> StepOutcome:
        """End an episode the turn budget cuts: settle and score it on its own thread."""
        try:
            ended = await episode.call(episode.env.end_episode)
        except Exception as exc:
            return self._infrastructure_failure(trajectory, episode, exc)
        self._record_final(trajectory, episode, ended)
        return StepOutcome(trajectory, 0.0, True, True, {})

    def _record_final(
        self, trajectory: Trajectory, episode: _Episode, info: dict[str, Any]
    ) -> None:
        episode.final = dict(info.get("final") or {})
        diagnostics = info.get("diagnostics") or {}
        episode.handover_verdict = diagnostics.get("handover_verdict")
        trajectory.info[COMPLETED_KEY] = info.get("terminal_reason") in ("success", "agent_done")

    def _infrastructure_failure(
        self, trajectory: Trajectory, episode: _Episode, exc: BaseException
    ) -> StepOutcome:
        logger.warning("abc episode %s: infrastructure failure", episode.task.name, exc_info=exc)
        episode.invalid_reason = f"infrastructure_failure: {type(exc).__name__}: {exc}"[:500]
        return StepOutcome(trajectory, 0.0, True, False, {"infrastructure_failure": True})

    def _grade_episode(
        self, trajectory: Trajectory, context: dict[str, Any] | None = None
    ) -> EpisodeGrade:
        episode = self._abc_episodes.get(trajectory.info.get(_EPISODE_KEY, ""))
        if episode is None:
            return self._invalid_grade(trajectory, "episode state missing on this actor")
        if episode.final is None and episode.invalid_reason is None:
            # Closed without a step (a driver-side truncation): settle here, on its thread.
            try:
                ended = episode.executor.submit(episode.env.end_episode).result(_CLOSE_TIMEOUT_S)
                self._record_final(trajectory, episode, ended)
            except Exception as exc:
                episode.invalid_reason = (
                    f"infrastructure_failure: settle raised {type(exc).__name__}: {exc}"
                )
        if episode.invalid_reason is None and episode.final and "settle_error" in episode.final:
            episode.invalid_reason = (
                f"infrastructure_failure: settle_error {episode.final['settle_error']}"
            )
        trajectory.info[_OUTCOME_KEY] = self._outcome(trajectory, episode)
        if episode.invalid_reason is not None:
            return self._invalid_grade(trajectory, episode.invalid_reason)
        return EpisodeGrade(float(episode.final["improvement"]))

    def _outcome(self, trajectory: Trajectory, episode: _Episode) -> dict[str, Any]:
        """JSON record of the graded episode, read by ``rollout_metrics`` and the eval."""
        final = episode.final or {}
        return {
            "task": episode.task.name,
            "success": bool(final.get("settled_success", False)),
            "native_reward": float(final.get("settled_reward") or 0.0),
            "reset_reward": float(final.get("reset_reward") or 0.0),
            "improvement": float(final.get("improvement") or 0.0),
            "terminal_reason": final.get("terminal_reason"),
            "handover_verdict": episode.handover_verdict,
            "physics_steps": int(
                final.get("physics_steps") or episode.env.budgets()["physics_steps_used"]
            ),
            "cells": dict(episode.cell_statuses),
            "no_code_turns": episode.no_code_turns,
            "invalid_reason": episode.invalid_reason,
            "rung_metrics": (final.get("settled_native") or {}).get("rung_metrics"),
            "ever_success": bool(final.get("ever_success", False)),
            "success_at_end": bool(final.get("success_at_end", False)),
            "done_called": episode.done_message is not None,
            "done_message": episode.done_message,
        }

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        outcome = trajectory.info.get(_OUTCOME_KEY)
        metrics["episode/turns"] = float(trajectory.num_turns)
        metrics["episode/invalid"] = float(bool(trajectory.info.get(EPISODE_INVALID_KEY)))
        if not outcome:
            return metrics
        success = float(outcome["success"])
        metrics.update(
            {
                "outcome/success": success,
                SOLVE_RATE_KEY: success,
                "outcome/native_reward": outcome["native_reward"],
                "outcome/reset_reward": outcome["reset_reward"],
                "outcome/improvement": outcome["improvement"],
                "episode/physics_steps": float(outcome["physics_steps"]),
                "episode/no_code_turns": float(outcome["no_code_turns"]),
                "episode/cells": float(sum(outcome["cells"].values())),
                **{f"episode/cells_{k}": float(v) for k, v in outcome["cells"].items()},
            }
        )
        if outcome["handover_verdict"] is not None:
            metrics["outcome/handover_completed"] = float(
                outcome["handover_verdict"] == "completed"
            )
        return metrics

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        key = trajectory.info.get(_EPISODE_KEY) if trajectory is not None else None
        episode = self._abc_episodes.pop(key, None) if key else None
        if episode is not None:
            self._shutdown(episode)

    def close(self) -> None:
        for key in list(self._abc_episodes):
            self._shutdown(self._abc_episodes.pop(key))
        super().close()

    @staticmethod
    def _shutdown(episode: _Episode) -> None:
        """Close the simulator and the sandbox on the episode's thread, then stop the thread."""
        try:
            episode.executor.submit(episode.env.close).result(_CLOSE_TIMEOUT_S)
        except Exception:
            logger.warning("abc episode %s: close failed", episode.task.name, exc_info=True)
        finally:
            episode.executor.shutdown(wait=False)

    # ------------------------------------------------------------------ observation
    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        """Image mode keeps images only in the last ``image_history_turns`` user turns."""
        view = super().observation_view(messages)
        if self.observation != "image" or self.image_history_turns is None:
            return view
        with_images = [
            i for i, m in enumerate(view) if m.role == "user" and _image_parts(m.content)
        ]
        keep = set(with_images[-self.image_history_turns :])
        return [
            m if i in keep or i not in with_images else replace(m, content=_drop_images(m.content))
            for i, m in enumerate(view)
        ]

    def _user_content(self, text: str, images: Sequence[Any]) -> str | list[dict[str, Any]]:
        if self.observation == "text":
            return text
        # The cell's own show() images first, then the fresh top view.
        chosen = list(images)[: self.max_images_per_observation]
        parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for image in chosen:
            label = f", {image.label}" if image.label else ""
            height, width = image.array.shape[:2]
            if min(height, width) < _MIN_IMAGE_SIDE_PX or max(
                height, width
            ) > _MAX_IMAGE_ASPECT * min(height, width):
                parts.append(
                    {
                        "type": "text",
                        "text": f"[image: camera {image.camera}{label}: not shown, {width}x{height} px; "
                        f"show() images at least {_MIN_IMAGE_SIDE_PX} px on each side]",
                    }
                )
                continue
            parts.append({"type": "text", "text": f"[image: camera {image.camera}{label}]"})
            parts.append({"type": "image_url", "image_url": {"url": _png_data_uri(image.array)}})
        return parts

    def _episode_of(self, trajectory: Trajectory) -> _Episode:
        episode = self._abc_episodes.get(trajectory.info.get(_EPISODE_KEY, ""))
        if episode is None:
            raise RuntimeError("abc episode state missing on this actor")
        return episode

    @staticmethod
    def _state_text(obs: Any) -> str:
        from abc_rl.policies.text import format_robot_state  # noqa: PLC0415

        return format_robot_state(obs.robot_state)

    def _budget_text(self, episode: _Episode, obs: Any, *, turns_used: int) -> str:
        return prompts.budget_text(
            self.max_turns - turns_used if self.show_turn_budget else None,
            obs.physics_steps_remaining,
            episode.physics_dt_s,
        )


def _reset_slices(reset: dict[str, Any] | None) -> dict[str, str]:
    """Metric slices of a row restored from an ``abc_rl.resets`` state: type and type:bin."""
    if not reset:
        return {}
    return {"reset_type": reset["type"], "reset_bin": f"{reset['type']}:{reset['difficulty']}"}


def _image_parts(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    return [p for p in content if isinstance(p, dict) and p.get("type") == "image_url"]


def _drop_images(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        p
        if p.get("type") != "image_url"
        else {"type": "text", "text": "(image omitted from older turns)"}
        for p in content
    ]


def _png_data_uri(array: Any) -> str:
    from PIL import Image  # noqa: PLC0415

    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def build_abc_code_environment(env_config: dict[str, Any]) -> AbcCodeEnvironment:
    """Registry factory: forwards every ``environment_kwargs`` key."""
    return AbcCodeEnvironment(**env_config)


register_environment(ENVIRONMENT_TYPE, build_abc_code_environment, override=True)
