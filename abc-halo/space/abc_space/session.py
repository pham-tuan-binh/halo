"""Live sessions: one real harness episode per visitor, run cell by cell, with limits.

A ``Session`` is one ``AbcCodeEnvironment`` episode under the Space's contract (v3, silent 20-turn cap,
``minimal_v2_unaided``). Each reply (a visitor's cell, the teacher's turn or the model's) goes through the
environment's own ``step`` and its sandboxed interpreter; the session returns what the model would read next
and the state timeline the browser plays. ``SessionPool`` caps how many run at once and how much memory their
scenes may take, ends idle and over-long sessions, and limits how fast one session may run cells.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .episodes import DEPLOY_PROFILE
from .replay import build_environment, message_text, split_reply
from .scene import export_scene
from .timeline import TimelineRecorder

logger = logging.getLogger(__name__)


class SessionLimit(RuntimeError):
    """A request the Space's limits refuse (too many sessions, out of memory budget, too fast)."""


@dataclass(frozen=True)
class Limits:
    max_sessions: int = 2
    memory_budget_gb: float = 12.0
    idle_timeout_s: float = 300.0
    max_session_s: float = 1800.0
    cell_wall_s: float = 90.0  # a whole step: the harness's own per-cell compute limit is shorter
    min_cell_interval_s: float = 2.0


@dataclass
class StartSpec:
    task: str
    seed: int
    perturbation: str = "mild"
    sdk_profile: str = DEPLOY_PROFILE
    execution_offset_m: float = 0.0
    end_on_success: bool | None = False  # deployment mode: no success detector
    reset: dict[str, Any] | None = None
    #: replies replayed before the visitor takes over (taking the controls in a recording)
    prefix: list[str] = field(default_factory=list)


def teacher_config() -> Any:
    """The teacher's settings for the one-version data (true readings, verify stops, wrist moments)."""
    from abc_rl.teacher import NoiseConfig, TeacherConfig  # noqa: PLC0415

    wanted = {
        "interface": DEPLOY_PROFILE,
        "noise": NoiseConfig(scale=0.0, exact=True),
        "offset_readings": False,
        "explicit_check_readings": True,
        "keep_occluded_target": True,
        "target_mode": "reread",
        "stop_on_last_turn": False,
        "verify_stop": True,
        "verify_reread_target": True,
        "wrist_moments": True,
        "wrist_correction": "top",
        "goal_nominal_check": False,
    }
    known = {f.name for f in dataclasses.fields(TeacherConfig)}
    return TeacherConfig(**{k: v for k, v in wanted.items() if k in known})


class Session:
    """One live episode. Every call that touches the simulator runs on the episode's own thread."""

    def __init__(self, sid: str, spec: StartSpec, contract: Path, workdir: Path, assets: Path):
        self.id = sid
        self.spec = spec
        self.created = self.touched = time.monotonic()
        self.lock = threading.Lock()
        self.recorder = TimelineRecorder()
        self.env = build_environment(
            self.recorder,
            contract,
            execution_offset_m=spec.execution_offset_m,
            end_on_success=spec.end_on_success,
        )
        self.dir = workdir / sid
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sent_frames = 0
        self.sent_turns = 0
        self.done = False
        self.teacher: Any = None
        self.teacher_turns = 0
        context = {
            "task": spec.task,
            "seed": spec.seed,
            "perturbation": spec.perturbation,
            "sdk_profile": spec.sdk_profile,
            **({"reset": spec.reset} if spec.reset else {}),
        }
        (self.episode_id,), (step,) = self.env.reset([""], [context])
        self.trajectory = step.trajectory
        from abc_rl.backend.snapshot import scene_key  # noqa: PLC0415

        key = scene_key(self.env.backend).replace(":", "-")
        self.scene = f"scenes/{key}"
        export_scene(self.env.backend.sim.model, workdir.parent / "scenes" / key, assets)
        self.replies: list[str] = []
        self.observations: list[str] = []
        self.reset_images = self._save_images(self.env.reset_images, "t00")
        for reply in spec.prefix:
            self.step(reply)

    # ------------------------------------------------------------------ steps
    def step(self, reply: str) -> None:
        if self.done:
            raise SessionLimit("this episode has ended; start a new one")
        (step,) = self.env.step([self.episode_id], [reply])
        self.trajectory = step.trajectory
        self.replies.append(reply)
        last = step.trajectory.messages[-1]
        self.observations.append(message_text(last.content) if last.role == "user" else "")
        self.done = bool(step.done)

    def teacher_reply(self) -> str:
        """The privileged teacher's next turn (plan and cell), written from the current observation."""
        from abc_rl.teacher import TeacherPolicy  # noqa: PLC0415

        obs = self.env.last_obs
        if self.teacher is None:
            if self.replies:
                raise SessionLimit(
                    "the teacher plays an episode only from its start (it keeps every image it has seen): "
                    "start a fresh scene to let it play"
                )
            self.teacher = TeacherPolicy(
                self.env.abc_env, seed=self.spec.seed, config=teacher_config()
            )
            self.env.call_in_episode(self.teacher.reset, obs)
        elif self.teacher_turns != len(self.replies):
            raise SessionLimit(
                "the teacher cannot continue after someone else's cell: start a fresh scene"
            )
        cell = self.env.call_in_episode(self.teacher.act, obs)
        if cell is None:
            raise SessionLimit("the teacher has nothing more to do in this episode")
        self.teacher_turns += 1
        return self.teacher.last_metadata.get("raw_text") or f"```python\n{cell}\n```"

    def messages(self) -> list[dict[str, Any]]:
        """The chat the model would be sent now (system prompt, every turn, images inline)."""
        return [m.to_dict() for m in self.env.observation_view(self.trajectory.messages)]

    # ------------------------------------------------------------------ what the browser gets
    def _save_images(self, images: list[dict[str, Any]], stem: str) -> list[dict[str, Any]]:
        from PIL import Image  # noqa: PLC0415

        out = []
        for k, im in enumerate(images):
            name = f"{stem}_{k}_{im['camera']}.png"
            Image.fromarray(im["array"]).save(self.dir / name)
            out.append(
                {
                    "camera": im["camera"],
                    "label": im["label"],
                    "time_s": im["time_s"],
                    "path": name,
                    "source": "live",
                }
            )
        return out

    def delta(self) -> dict[str, Any]:
        """Everything new since the last delta: state frames, finished turns, series, outcome."""
        rec = self.recorder
        frames = slice(self.sent_frames, len(rec.times))
        qpos = (
            np.stack(rec.qpos[frames]).astype("<f4")
            if rec.qpos[frames]
            else np.zeros((0, 0), "<f4")
        )
        turns = []
        for i in range(self.sent_turns, len(self.env.results)):
            done = self.env.results[i]
            plan, cell = split_reply(self.replies[i])
            turns.append(
                {
                    "turn": i + 1,
                    "reply": self.replies[i],
                    "plan": plan,
                    "cell": cell,
                    "status": done["status"],
                    "recorded": self.observations[i],
                    "feedback": done["feedback"],
                    "compared_on": "live",
                    "comparison": {"verdict": "live"},
                    "frames": done["frames"],
                    "motion_lines": done["motion_lines"],
                    "images": self._save_images(done["images"], f"t{i + 1:02d}"),
                    "events": [
                        {"kind": e.kind, "start": e.start, "end": e.end, **e.detail}
                        for e in rec.events
                        if e.turn == i + 1
                    ],
                }
            )
        out = {
            "first_frame": self.sent_frames,
            "times": [float(t) for t in rec.times[frames]],
            "qpos": qpos.tobytes(),
            "turns": turns,
            "series": rec.series(),
            "done": self.done,
            "outcome": self._outcome() if self.done else None,
        }
        self.sent_frames = len(rec.times)
        self.sent_turns = len(self.env.results)
        return out

    def _outcome(self) -> dict[str, Any]:
        info = self.trajectory.info.get("abc_outcome") or {}
        return {
            "improvement": float(self.trajectory.total_reward),
            **{
                k: info.get(k)
                for k in ("success", "terminal_reason", "done_message", "invalid_reason")
            },
        }

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            logger.warning("session %s: close failed", self.id, exc_info=True)


class SessionPool:
    """The Space's live sessions and their limits."""

    def __init__(self, limits: Limits, contract: Path, workdir: Path):
        self.limits = limits
        self.contract = contract
        self.workdir = workdir / "sessions"
        self.assets = workdir / "assets"
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()
        self.pending_gb = 0.0  # scenes starting or still closing
        self.starting = 0
        self.executor = ThreadPoolExecutor(
            max_workers=max(2, limits.max_sessions + 1), thread_name_prefix="abc-session"
        )

    def _memory_gb(self, task: str) -> float:
        from abc_rl.tasks import get_task  # noqa: PLC0415

        return float(get_task(task).peak_memory_gb or 2.0)

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "sessions": len(self.sessions),
                "max_sessions": self.limits.max_sessions,
                "memory_in_use_gb": round(self._used_gb(), 1),
                "memory_budget_gb": self.limits.memory_budget_gb,
            }

    def _used_gb(self) -> float:
        return self.pending_gb + sum(self._memory_gb(s.spec.task) for s in self.sessions.values())

    def create(self, spec: StartSpec) -> Session:
        """Start a session, or raise ``SessionLimit`` when the Space is full."""
        need = self._memory_gb(spec.task)
        with self.lock:
            if len(self.sessions) + self.starting >= self.limits.max_sessions:
                raise SessionLimit(
                    f"all {self.limits.max_sessions} simulator slots are in use; try again in a few minutes"
                )
            if self._used_gb() + need > self.limits.memory_budget_gb:
                raise SessionLimit(
                    f"this scene needs about {need:.1f} GB and only "
                    f"{self.limits.memory_budget_gb - self._used_gb():.1f} GB of the Space's budget is free"
                )
            self.pending_gb += need
            self.starting += 1
        sid = uuid.uuid4().hex[:12]
        try:
            session = self._run(
                lambda: Session(sid, spec, self.contract, self.workdir, self.assets), None
            )
        finally:
            with self.lock:
                self.pending_gb -= need
                self.starting -= 1
        with self.lock:
            self.sessions[sid] = session
        return session

    def get(self, sid: str) -> Session:
        with self.lock:
            session = self.sessions.get(sid)
        if session is None:
            raise KeyError(sid)
        return session

    def run(self, sid: str, action: str, *args: Any) -> dict[str, Any]:
        """Run ``action`` (``cell``, ``teacher`` or ``reply``) on a session; returns its delta."""
        session = self.get(sid)
        with session.lock:
            now = time.monotonic()
            if now - session.touched < self.limits.min_cell_interval_s and session.replies:
                raise SessionLimit("one cell at a time, please: wait a moment between cells")
            session.touched = now

            def work() -> dict[str, Any]:
                if action == "cell":
                    reply = f"```python\n{args[0]}\n```"
                elif action == "teacher":
                    reply = session.teacher_reply()
                else:
                    reply = args[0]
                session.step(reply)
                return session.delta()

            try:
                out = self._run(work, session)
            finally:
                session.touched = time.monotonic()
            return out

    def _run(self, fn: Any, session: Session | None) -> Any:
        future = self.executor.submit(fn)
        try:
            return future.result(timeout=self.limits.cell_wall_s if session else 120.0)
        except FutureTimeout:
            if session is not None:
                # The harness ends the runaway cell at its own compute cap; close behind it, off this request.
                self._close_later(session.id)
            raise SessionLimit(
                f"the step took longer than {self.limits.cell_wall_s:.0f} s, so the session was ended"
            ) from None

    def close(self, sid: str) -> None:
        with self.lock:
            session = self.sessions.pop(sid, None)
        if session is not None:
            session.close()

    def _close_later(self, sid: str) -> None:
        """Free the slot now; keep the scene's memory counted until the session has really closed."""
        with self.lock:
            session = self.sessions.pop(sid, None)
            if session is None:
                return
            gb = self._memory_gb(session.spec.task)
            self.pending_gb += gb

        def close() -> None:
            try:
                session.close()
            finally:
                with self.lock:
                    self.pending_gb -= gb

        threading.Thread(target=close, name=f"abc-close-{sid}", daemon=True).start()

    def reap(self) -> list[str]:
        """End sessions idle past the timeout or older than the maximum; returns their ids."""
        now = time.monotonic()
        with self.lock:
            old = [
                s.id
                for s in self.sessions.values()
                if now - s.touched > self.limits.idle_timeout_s
                or now - s.created > self.limits.max_session_s
            ]
        for sid in old:
            self.close(sid)
        return old
