"""One live ``abc_code`` episode, streamed turn by turn, through Halo's own rollout loop.

The episode runs exactly as the eval runs it: the training contract YAML (``TrainingContract``)
gives the environment kwargs and the rollout config, ``AbcCodeEnvironment`` builds the prompts and
runs each cell in the sandboxed harness against ABC-Sim, and Halo's ``play_episode`` drives the
turns. ``LiveEnvironment`` only observes: it reports the system prompt, each user turn as the model
receives it, and each result, and records the episode with ``abc_rl.trace.TraceRecorder`` so the
existing replay viewer and video work. Who writes the replies is a ``Controller``: a served model
(OpenAI-compatible endpoint), the privileged teacher, or a recorded episode replayed cell by cell.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The deployment profile: evaluation and demos never use training aids.
DEPLOY_PROFILE = "minimal_v2_unaided"
#: Rungs the teacher can play (``abc_rl.teacher.policy.RUNGS`` minus ``full``, offered per scene).
DEMO_RUNGS = ("reach_above", "reach", "touch", "grasp_lift", "carry_to")
PERTURBATIONS = ("none", "mild", "strong", "heldout")

Event = dict[str, Any]
Sink = Callable[[Event], None]


class EpisodeStopped(RuntimeError):
    """The controller has no further turn (wall-clock cap reached, recording exhausted)."""


# --------------------------------------------------------------------------- task list
def demo_tasks() -> list[str]:
    """Rung tasks of the training families, then the two full tasks the teacher plays."""
    from abc_rl.tasks import RUNG_LADDERS, get_task, rung_task_name  # noqa: PLC0415
    from abc_rl.teacher.privileged import FULL_TASKS  # noqa: PLC0415

    names = []
    for scene, ladder in RUNG_LADDERS.items():
        if get_task(scene).tier == "heldout":
            continue
        names += [rung_task_name(scene, r) for r in ladder if r in DEMO_RUNGS]
    return names + list(FULL_TASKS)


# --------------------------------------------------------------------------- images
def _save_data_uri(uri: str, path: Path) -> Path:
    head, _, data = uri.partition(",")
    path.write_bytes(base64.b64decode(data))
    return path


def user_turn(content: Any, out_dir: Path, stem: str) -> tuple[str, list[tuple[str, str]]]:
    """A user message's text and its images (label, saved PNG path), as the model receives it."""
    if isinstance(content, str):
        return content, []
    texts, images, label = [], [], ""
    for part in content:
        kind = part.get("type")
        if kind == "text":
            t = part.get("text", "")
            if t.startswith("[image") and t.endswith("]"):
                label = t[1:-1]
            else:
                texts.append(t)
        elif kind == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            if url.startswith("data:"):
                path = _save_data_uri(url, out_dir / f"{stem}_{len(images)}.png")
                images.append((label, str(path)))
            label = ""
    return "\n".join(texts), images


def request_images(messages: list[dict[str, Any]]) -> tuple[int, int]:
    """(images the request carries, image slots it dropped) for a chat request."""
    carried = dropped = 0
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for p in content:
            if p.get("type") == "image_url":
                carried += 1
            elif p.get("type") == "text" and p.get("text") in (
                "(image omitted from older turns)",
                "(an earlier image, no longer shown)",
            ):
                dropped += 1
    return carried, dropped


# --------------------------------------------------------------------------- environment
def _environment_class() -> type:
    """``LiveEnvironment`` is built on first use: importing Halo pulls in torch."""
    from abc_halo.environment import AbcCodeEnvironment  # noqa: PLC0415

    class LiveEnvironment(AbcCodeEnvironment):
        """``AbcCodeEnvironment`` that reports each turn to ``sink`` and traces the episode."""

        def __init__(
            self, *, sink: Sink, out_dir: Path, on_reset: Callable[[Any, Any], None], **kwargs: Any
        ) -> None:
            super().__init__(**kwargs)
            self.sink = sink
            self.out_dir = out_dir
            self.on_reset = on_reset
            self.controller_name = ""
            self.video_fps = 10.0
            self.live: dict[str, Any] = {}

        def _open_episode(self, ctx: dict[str, Any], executor: Any) -> Any:
            from abc_rl.trace import TraceRecorder  # noqa: PLC0415

            episode, obs, info = super()._open_episode(ctx, executor)
            env = episode.env
            # The video samples frames on every control step once this is on (read per step).
            if self.video_fps > 0:
                env.config = dataclasses.replace(
                    env.config, record_video=True, video_fps=self.video_fps
                )
            rec = TraceRecorder(self.out_dir / "trace", video_fps=env.config.video_fps)
            rec.start(obs=obs, info=info, policy_name=self.controller_name)
            self.live.update(episode=episode, obs=obs, info=info, recorder=rec, finished=False)
            step, end = env.step, env.end_episode

            def traced_step(code: str) -> Any:
                t0 = time.perf_counter()
                out = step(code)
                o, reward, terminated, truncated, step_info = out
                self.live["obs"] = o
                rec.record_step(
                    code=code,
                    obs=o,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info=step_info,
                    policy_output=self.live.get("policy_output") or {},
                    frames=env.pop_video_frames(),
                    wall_s=time.perf_counter() - t0,
                )
                if terminated or truncated:
                    self._finish_trace(step_info)
                return out

            def traced_end() -> Any:
                out = end()
                self._finish_trace(out)
                return out

            env.step, env.end_episode = traced_step, traced_end
            self.on_reset(env, obs)
            return episode, obs, info

        def _finish_trace(self, info: dict[str, Any]) -> None:
            if self.live.get("finished"):
                return
            self.live["finished"] = True
            env, rec = self.live["episode"].env, self.live["recorder"]
            diag = info.get("diagnostics") or {}
            if diag:
                rec.doc["diagnostics"] = diag
            if info.get("final"):
                rec.doc["final"] = info["final"]
            rec.doc["terminal_reason"] = info.get("terminal_reason") or env.terminal_reason
            rec.finish(
                {"terminal_reason": rec.doc["terminal_reason"]}, frames=env.pop_video_frames()
            )

        async def _reset_single_async(self, prompt: Any, context: Any = None) -> Any:
            traj = await super()._reset_single_async(prompt, context)
            text, images = user_turn(traj.messages[-1].content, self.out_dir, "t00")
            self.sink(
                {
                    "kind": "reset",
                    "system": next((m.content for m in traj.messages if m.role == "system"), ""),
                    "text": text,
                    "images": images,
                    "abc": traj.info.get("abc"),
                    "isolation": (self.live.get("info") or {}).get("isolation"),
                }
            )
            return traj

        async def _step_single_async(
            self, trajectory: Any, action: str, context: Any = None
        ) -> Any:
            out = await super()._step_single_async(trajectory, action, context)
            last = trajectory.messages[-1]
            turn = sum(1 for m in trajectory.messages if m.role == "assistant")
            if last.role == "user":
                text, images = user_turn(last.content, self.out_dir, f"t{turn:02d}")
                self.sink(
                    {
                        "kind": "result",
                        "turn": turn,
                        "text": text,
                        "images": images,
                        "status": (out.info or {}).get("cell_status"),
                        "done": bool(out.done),
                    }
                )
            return out

    return LiveEnvironment


# --------------------------------------------------------------------------- controllers
@dataclass
class Controller:
    """Writes each reply. ``request`` gets the request messages as the model would receive them."""

    name: str

    def on_reset(self, env: Any, obs: Any) -> None:
        """Worker thread, right after the simulator reset."""

    async def request(
        self, messages: list[dict[str, Any]], rollout: Any, effort: Any, live: Any
    ) -> Any:
        raise NotImplementedError


@dataclass
class ModelController(Controller):
    """A served model behind an OpenAI-compatible endpoint, requested as Halo's eval requests it."""

    base_url: str = ""
    model: str = ""
    api_key: str = field(default="", repr=False)
    _client: Any = field(default=None, repr=False)

    def client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI  # noqa: PLC0415

            self._client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key or "EMPTY")
        return self._client

    async def request(self, messages, rollout, effort, live):  # noqa: ANN001, ANN201
        from halo.environments.rollouts.eval_runner import _request_turn  # noqa: PLC0415

        return await _request_turn(self.client(), live["env"], {}, messages, rollout, effort)


@dataclass
class TeacherController(Controller):
    """The privileged teacher of the teacher sets (true readings), writing each turn as text."""

    show_turn_budget: bool = True
    seed: int = 0
    _policy: Any = field(default=None, repr=False)

    def on_reset(self, env: Any, obs: Any) -> None:
        from abc_rl.teacher import NoiseConfig, TeacherConfig, TeacherPolicy  # noqa: PLC0415

        config = TeacherConfig(
            interface=DEPLOY_PROFILE,
            noise=NoiseConfig(scale=0.0, exact=True),
            offset_readings=False,
            explicit_check_readings=True,
            stop_on_last_turn=self.show_turn_budget,
        )
        self._policy = TeacherPolicy(env, seed=self.seed, config=config)
        self._policy.reset(obs)

    async def request(self, messages, rollout, effort, live):  # noqa: ANN001, ANN201
        from halo.environments.rollouts.episode_loop import TurnGeneration  # noqa: PLC0415

        episode = live["env"].live["episode"]
        obs = live["env"].live["obs"]
        cell = await episode.call(self._policy.act, obs)
        if cell is None:
            raise EpisodeStopped("the teacher stopped")
        meta = self._policy.last_metadata
        live["env"].live["policy_output"] = {"teacher": meta.get("teacher")}
        text = meta.get("raw_text") or f"```python\n{cell}\n```"
        return TurnGeneration(
            text=text, tool_calls=[], reasoning="", tokens=0, finish_reason="stop"
        )


@dataclass
class RecordedController(Controller):
    """Replays a recorded episode's replies; the simulator re-executes every cell."""

    replies: list[str] = field(default_factory=list)

    async def request(self, messages, rollout, effort, live):  # noqa: ANN001, ANN201
        from halo.environments.rollouts.episode_loop import TurnGeneration  # noqa: PLC0415

        turn = live["turns"]
        if turn >= len(self.replies):
            raise EpisodeStopped("the recording has no further turn")
        return TurnGeneration(
            text=self.replies[turn], tool_calls=[], reasoning="", tokens=0, finish_reason="stop"
        )


# --------------------------------------------------------------------------- episode
@dataclass
class EpisodeRequest:
    contract: str  # path to a training-contract YAML
    task: str
    seed: int
    perturbation: str = "mild"
    sdk_profile: str = DEPLOY_PROFILE
    max_wall_s: float = 600.0
    request_timeout_s: float | None = None
    #: Third-person video frame rate (0: no video). Each frame is a render, which costs most of
    #: an episode's time with a software renderer (OSMesa on a CPU Space).
    video_fps: float = 10.0
    #: Laid over the contract's environment kwargs (tests: ``{"backend": "fake"}``).
    env_overrides: dict[str, Any] = field(default_factory=dict)


def load_contract(path: str) -> tuple[Any, dict[str, Any]]:
    """The contract and its environment config, read as Halo's eval reads them."""
    import abc_halo.environment  # noqa: F401, PLC0415  registers abc_code
    from halo.entrypoints.eval_contract import TrainingContract  # noqa: PLC0415

    contract = TrainingContract.load(path)
    return contract, contract.env_config.to_env_config()


def run_episode(
    req: EpisodeRequest, controller: Controller, out_dir: Path, sink: Sink
) -> dict[str, Any]:
    """Run one episode to the end, reporting every event to ``sink``; returns the final event."""
    from abc_halo.runtime import select_gl_backend  # noqa: PLC0415

    select_gl_backend()
    from halo.environments.rollouts.episode_loop import play_episode  # noqa: PLC0415
    from halo.environments.rollouts.eval_runner import _bind_eval_effort  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    contract, env_config = load_contract(req.contract)
    env = _environment_class()(
        sink=sink,
        out_dir=out_dir,
        on_reset=controller.on_reset,
        **{**env_config, **req.env_overrides},
    )
    env.controller_name = controller.name
    env.video_fps = req.video_fps
    rollout = contract.rollout_config(env)
    # Token-id capture is a vLLM extension a generic endpoint may refuse; the eval needs no ids here.
    overrides: dict[str, Any] = {"model_name": getattr(controller, "model", None) or None}
    overrides["capture_token_ids"] = False
    if req.request_timeout_s:
        overrides["request_timeout"] = float(req.request_timeout_s)
    rollout = dataclasses.replace(rollout, **overrides)
    context = {
        "task": req.task,
        "seed": int(req.seed),
        "perturbation": req.perturbation,
        "sdk_profile": req.sdk_profile,
    }
    deadline = time.monotonic() + req.max_wall_s
    live: dict[str, Any] = {"env": env, "turns": 0}

    async def request_turn(messages: list[dict[str, Any]], turn_rollout: Any, effort: Any) -> Any:
        if time.monotonic() > deadline:
            raise EpisodeStopped(f"wall-clock cap of {req.max_wall_s:.0f} s reached")
        carried, dropped = request_images(messages)
        sink(
            {
                "kind": "request",
                "turn": live["turns"] + 1,
                "images_in_context": carried,
                "images_dropped": dropped,
            }
        )
        t0 = time.perf_counter()
        gen = await controller.request(messages, turn_rollout, effort, live)
        live["turns"] += 1
        sink(
            {
                "kind": "reply",
                "turn": live["turns"],
                "text": gen.text,
                "finish_reason": gen.finish_reason,
                "tokens": gen.tokens,
                "latency_s": round(time.perf_counter() - t0, 2),
            }
        )
        return gen

    async def play() -> Any:
        ctx, effort = _bind_eval_effort(env, "", context, rollout)
        return await play_episode(
            env,
            "",
            ctx,
            effort,
            request_turn,
            rollout,
            log_prefix="space episode",
            keep_lost=lambda e: True,
        )

    t0 = time.perf_counter()
    try:
        played = asyncio.run(asyncio.wait_for(play(), timeout=req.max_wall_s + 180))
    finally:
        env.close()
    traj = played.trajectory
    outcome = dict(traj.info.get("abc_outcome") or {})
    final = {
        "kind": "final",
        "outcome": outcome,
        "reward": traj.total_reward,
        "invalid": bool(traj.episode_invalid),
        "invalid_reason": outcome.get("invalid_reason"),
        "stopped": None if played.lost_turn is None else str(played.lost_turn),
        "turns": live["turns"],
        "wall_s": round(time.perf_counter() - t0, 1),
        "trace_dir": str(out_dir / "trace"),
    }
    final.update(_replay_files(out_dir / "trace"))
    sink(final)
    return final


def _replay_files(trace_dir: Path) -> dict[str, Any]:
    """The self-contained replay page and the video of a finished trace, where they exist."""
    out: dict[str, Any] = {"replay_html": None, "video": None}
    if not (trace_dir / "episode.json").is_file():
        return out
    try:
        from abc_rl.replay import write_replay  # noqa: PLC0415

        out["replay_html"] = str(write_replay(trace_dir, inline=True))
    except Exception:  # the replay is a convenience; the episode result stands without it
        logger.warning("replay page failed", exc_info=True)
    video = trace_dir / "video.mp4"
    out["video"] = str(video) if video.is_file() else None
    return out


def stream_episode(req: EpisodeRequest, controller: Controller, out_dir: Path) -> Iterator[Event]:
    """``run_episode`` on a worker thread, its events yielded as they happen; ends with ``final``
    or ``error``."""
    events: queue.Queue[Event | None] = queue.Queue()

    def work() -> None:
        try:
            run_episode(req, controller, out_dir, events.put)
        except BaseException as exc:  # reported to the viewer, never raised into the UI loop
            logger.warning("live episode failed", exc_info=True)
            events.put({"kind": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            events.put(None)

    threading.Thread(target=work, name="abc-live-episode", daemon=True).start()
    while (event := events.get()) is not None:
        yield event
