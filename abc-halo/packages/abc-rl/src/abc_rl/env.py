"""Code-as-policy episode environment over a RobotBackend and a HarnessSession.

``reset(task, seed, limits)`` builds a fresh backend and interpreter;
``step(code)`` runs one cell and returns ``(obs, reward, terminated, truncated,
info)``. ``obs`` never holds native evaluator output or diagnostics; ``reward``
is the native evaluator value after the cell; ``info`` is runner-side.

Success: the native evaluator runs after every control step (via the backend's
``on_control_step`` slot) and after every cell. ``ever_success`` latches on any
success, as upstream's metric does. The episode terminates with ``success`` only
when the evaluator reports success at a cell boundary, so an object thrown
through the goal region mid-cell does not end it. ``done()`` without success at
that boundary ends with ``agent_done``. Success is checked before budgets.

Final score: at episode end physics settles for ``EnvConfig.settle_s`` (0.5 s,
last targets held, not charged to the physics budget) and the evaluator runs
again. ``info["final"]`` holds ``success_at_end``/``reward_at_end`` (the
termination criterion), ``settled_success``/``settled_reward``,
``ever_success``, ``reset_reward`` (the native value right after reset) and
``improvement`` (``normalized_improvement`` of the settled reward over it).

Failures: cell status ``error``/``unreachable``/``timeout``/``rejected`` consumes
a turn and the episode continues. ``budget_exhausted`` or physics steps at the
limit truncate with ``physics_budget``; turns at the limit truncate with
``turn_budget``. A backend or session crash raises ``InfrastructureError`` and
ends the episode with ``infrastructure_failure``. ``step`` after the end raises
``EpisodeOverError``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np
from abc_harness.contract import (
    CellResult,
    EpisodeLimits,
    ImageRef,
    Observation,
    RobotBackend,
)
from abc_harness.errors import InfrastructureError as _HarnessInfrastructureError
from abc_harness.markers import FINGER_MARKER_RGBA
from abc_harness.profiles import get_profile

from .depth.estimator import DEFAULT_ESTIMATOR
from .diagnostics import ContactTimeline, EpisodeDiagnostics, MujocoContactProbe, StepSample
from .perturb import AppliedPerturbation, apply_perturbation, resolve_perturbation
from .tasks import TaskSpec, get_task, resolve_randomization

log = logging.getLogger(__name__)

#: Native evaluator metric names and diagnostics keys; never in an ``Observation``.
EVALUATOR_KEYS = (
    "ever_success",
    "goal_configured",
    "start_side",
    "object_y",
    "object_z",
    "crossed_to_other_side",
    "object_placed",
    "object_on_table",
    "num_bottles_in_bin",
    "max_bottles_in_bin_so_far",
    "bottles_in_bin",
    "bottle_in_bin_mask",
    "handover_verdict",
    "held_by",
    "native",
    "terminal_reason",
)


class InfrastructureError(_HarnessInfrastructureError):
    """Backend, sandbox or provider crash; never counted as a policy failure."""


class EpisodeOverError(RuntimeError):
    """``step`` called after the episode terminated or was truncated."""


class BackendFactory(Protocol):
    """Builds the backend for one episode; called once per ``reset``."""

    def __call__(
        self,
        *,
        task: TaskSpec,
        seed: int,
        config: EnvConfig,
        limits: EpisodeLimits,
        options: dict[str, Any] | None,
    ) -> RobotBackend: ...


SessionFactory = Callable[
    [RobotBackend, Any, str, str], Any
]  # (backend, SessionLimits, sandbox, sdk_profile) -> session


@dataclass
class EnvConfig:
    """Episode environment options; read at ``reset``, recorded in ``episode.json``."""

    image_size: tuple[int, int] = (480, 640)  # (h, w)
    enable_depth: bool = False
    auto_views: tuple[str, ...] = ("top",)  # captured at reset and after every cell
    sandbox: str = "subprocess"  # "subprocess" | "inprocess"
    sdk_profile: str = "full"  # abc_harness.profiles: "full" | "minimal" | "minimal_depth"
    #: depth of a profile whose depth comes from a provider: "sim" | "sim_noisy" | "estimated"
    depth_source: str = "estimated"
    depth_estimator: str = DEFAULT_ESTIMATOR  # abc_rl.depth.estimator.ESTIMATORS name
    record_video: bool = True
    video_fps: float = 10.0
    video_camera: str | None = None  # backend default third-person camera
    video_size: tuple[int, int] = (360, 480)
    settle_s: float = 0.5  # final settle, not charged to the policy
    diagnostics: bool = True
    eval_every_control_step: bool = True
    max_feedback_chars: int = 6000
    backend_factory: BackendFactory | None = None  # default: real AbcBackend
    session_factory: SessionFactory | None = None  # default: abc_harness HarnessSession
    backend: str = "abc"  # "abc" | "fake" (used when backend_factory is None)
    #: abc_rl.perturb preset name or {"preset": name, **overrides}; seeded by (task, seed, preset)
    perturbation: str | dict[str, Any] = "none"
    #: True: the episode ends the moment the task's success check passes (the eval default). False
    #: ("deployment mode", no success detector on a real robot): it ends only on done() or a budget;
    #: ``ever_success`` and the settled success still record what happened.
    end_on_success: bool = True
    #: Training-only aid: each arm move lands off its command by N(0, sigma) metres per horizontal
    #: axis (``AbcBackend.set_execution_offset``); 0 keeps moves exact (evaluation).
    execution_offset_m: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = {
            k: v for k, v in asdict(self).items() if k not in ("backend_factory", "session_factory")
        }
        d["backend_factory"] = _qualname(self.backend_factory)
        d["session_factory"] = _qualname(self.session_factory)
        return d


def _qualname(obj: Any) -> str | None:
    if obj is None:
        return None
    return f"{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', type(obj).__name__)}"


# --------------------------------------------------------------------------- #
# default factories
# --------------------------------------------------------------------------- #
def abc_backend_factory(
    *,
    task: TaskSpec,
    seed: int,
    config: EnvConfig,
    limits: EpisodeLimits,
    options: dict[str, Any] | None = None,
) -> RobotBackend:
    """Real ABC-Sim backend for ``task`` and ``seed``."""
    from abc_rl.backend import AbcBackend  # lazy: mujoco and abc_sim are heavy imports

    backend = AbcBackend(
        task=task.abc_task,
        seed=seed,
        image_size=tuple(config.image_size),
        enable_depth=config.enable_depth or needs_simulator_depth(config),
        physics_budget=limits.max_physics_steps,
        randomization=resolve_randomization(task, options) or None,
    )
    if get_profile(config.sdk_profile).finger_markers:
        backend.paint_fingers(FINGER_MARKER_RGBA)
    if getattr(task, "rung", None) is not None:
        from abc_rl.rung_scene import install_rung  # lazy: only rung tasks need it

        try:
            install_rung(backend, task, seed)
        except Exception:
            backend.close()
            raise
    return backend


def needs_simulator_depth(config: EnvConfig) -> bool:
    """Whether the profile's depth source reads the simulator's depth buffer."""
    return (
        get_profile(config.sdk_profile).depth == "provider" and config.depth_source != "estimated"
    )


def default_session_factory(
    backend: RobotBackend,
    limits: Any,
    sandbox: str,
    sdk_profile: str = "full",
    depth_provider: Any = None,
) -> Any:
    """One ``HarnessSession`` (one cell interpreter) per episode."""
    from abc_harness.session import HarnessSession

    return HarnessSession(
        backend, limits, sandbox=sandbox, sdk_profile=sdk_profile, depth_provider=depth_provider
    )


# --------------------------------------------------------------------------- #
# privileged hooks adapter (duck-typed over AbcBackend / KinematicFakeBackend)
# --------------------------------------------------------------------------- #
class _Hooks:
    def __init__(self, backend: Any, task: TaskSpec) -> None:
        self.b = backend
        self.task = task
        self.probe: MujocoContactProbe | None = None
        self.sim = getattr(backend, "sim", None)
        if not hasattr(backend, "contact_sample") and self.sim is not None:
            try:
                model = getattr(self.sim, "model", None)
                data = getattr(self.sim, "data", None)
                if model is not None and data is not None:
                    self.probe = MujocoContactProbe(model, data, task.object_joint_pattern)
            except Exception as e:  # diagnostics must never break the episode
                log.warning("contact probe unavailable: %s", e)

    def instruction(self) -> str | None:
        v = getattr(self.b, "instruction", None)
        return v() if callable(v) else v

    def scene_config(self) -> dict[str, Any]:
        f = getattr(self.b, "scene_config", None)
        if f is None:
            return {}
        return _jsonable(f() if callable(f) else f)

    def evaluate(self) -> dict[str, Any]:
        f = getattr(self.b, "evaluate", None)
        if callable(f):
            res = f()
        elif self.sim is not None and hasattr(self.sim, "evaluate_task"):
            res = self.sim.evaluate_task()
        else:
            return {}
        if res is None:
            return {}
        if hasattr(res, "to_info"):
            res = res.to_info(squeeze=True)
        return _jsonable(dict(res))

    def physics_steps(self) -> int | None:
        v = getattr(self.b, "physics_steps", None)
        if callable(v):
            v = v()
        return None if v is None else int(v)

    def sim_time(self) -> float:
        """Simulated seconds since reset, the clock of ``RobotState.time_s`` and the trace."""
        v = getattr(self.b, "time_s", None)
        return float(v) if v is not None else float(self.b.get_state().time_s)

    def set_callback(self, fn: Callable[[Any], None] | None) -> bool:
        if hasattr(self.b, "on_control_step") or fn is None:
            try:
                self.b.on_control_step = fn
                return True
            except AttributeError:
                return False
        return False

    def contact_sample(self, turn: int) -> StepSample | None:
        if hasattr(self.b, "contact_sample"):
            return self.b.contact_sample(turn)
        if self.probe is not None:
            return self.probe.sample(self.sim_time(), self.physics_steps() or 0, turn)
        return None

    def render_external(self, camera: str | None, size: tuple[int, int]) -> np.ndarray | None:
        f = getattr(self.b, "render_external", None)
        if f is None:
            return None
        return np.asarray(f(camera=camera, size=tuple(size)))

    def settle(self, seconds: float) -> int:
        f = getattr(self.b, "settle", None)
        if f is None or seconds <= 0:
            return 0
        return int(f(seconds) or 0)

    def close(self) -> None:
        for name in ("finish", "close"):
            f = getattr(self.b, name, None)
            if callable(f):
                try:
                    f()
                except Exception as e:  # pragma: no cover
                    log.warning("backend %s() failed: %s", name, e)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if x is None or isinstance(x, (str, int, bool)):
        return x
    if hasattr(x, "to_dict"):
        return _jsonable(x.to_dict())
    return repr(x)


def _motion_warnings(message: str) -> list[str]:
    """The warning sentences of a successful motion's message (blocked arm, object in the
    fingers); the leading "Executed ..." sentence and planning notes are dropped."""
    keys = ("away from its commanded pose", "something is between the fingers")
    return ["WARNING: " + s.strip() for s in message.split(". ") if any(k in s for k in keys)]


def normalized_improvement(final_reward: float, reset_reward: float) -> float:
    """Share of the reward headroom left at reset that the episode gained:
    ``clip((final - reset) / (1 - reset), 0, 1)``; 0 when the reset state already scores 1.

    Several native evaluators pay for the reset scene (spell 0.57-0.6, put_relative up
    to 0.72), so the raw final reward overstates what a policy did.
    """
    headroom = 1.0 - float(reset_reward)
    if headroom <= 1e-9:
        return 0.0
    return float(min(1.0, max(0.0, (float(final_reward) - float(reset_reward)) / headroom)))


def dependency_versions() -> dict[str, Any]:
    """ABC revision and package versions for the trace; never raises."""
    out: dict[str, Any] = {}
    try:
        from abc_rl import upstream  # type: ignore[attr-defined]

        out.update(_jsonable(upstream.versions()))
    except Exception as e:
        out["upstream_error"] = repr(e)
    import importlib.metadata as md
    import platform

    for pkg in ("abc-harness", "abc-rl", "mujoco", "numpy", "gymnasium"):
        try:
            out.setdefault(pkg, md.version(pkg))
        except md.PackageNotFoundError:
            pass
    out.setdefault("python", platform.python_version())
    try:
        from abc_harness import contract

        out["contract_version"] = contract.CONTRACT_VERSION
    except Exception:
        pass
    return out


# --------------------------------------------------------------------------- #
@dataclass
class VideoFrame:
    """One third-person video frame and the sim time and turn it belongs to."""

    array: np.ndarray
    turn: int  # cell index during which the frame was captured (0 = reset, -1 = final settle)
    t: float  # simulated seconds since reset
    step: int  # physics steps since reset


class AbcCodeEnv:
    """Gymnasium-style code-as-policy episode: ``reset(task, seed, limits)``, ``step(code)``."""

    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.config = config or EnvConfig()
        self._backend: Any = None
        self._session: Any = None
        self._hooks: _Hooks | None = None
        self._ended = True
        self._terminal_reason: str | None = None
        self._lock = threading.Lock()
        self.task: TaskSpec | None = None
        self.seed: int | None = None
        self.limits = EpisodeLimits()
        self.video_frames: list[VideoFrame] = []
        self._perturbation: AppliedPerturbation | None = None
        self.reset_state: Any = None

    # ------------------------------------------------------------------ utils
    @property
    def backend(self) -> Any:
        """Privileged backend handle (runner-side only)."""
        return self._backend

    @property
    def episode_over(self) -> bool:
        return self._ended

    def _backend_factory(self) -> BackendFactory:
        if self.config.backend_factory is not None:
            return self.config.backend_factory
        if self.config.backend == "fake":
            from .env_fake import fake_backend_factory

            return fake_backend_factory
        return abc_backend_factory

    def _perturb(self, spec: TaskSpec) -> AppliedPerturbation | None:
        """Apply ``config.perturbation`` to the fresh backend; ``None`` for the identity preset."""
        config = resolve_perturbation(self.config.perturbation)
        if config.is_identity:
            return None
        if getattr(self._backend, "sim", None) is None:
            raise ValueError(
                f"Expected an ABC-Sim backend for perturbation {config.name!r}, "
                f"got {type(self._backend).__name__}"
            )
        return apply_perturbation(
            self._backend,
            config,
            task=spec.name,
            seed=self.seed,
            avoid_task_hues=spec.colour_directive,
        )

    def _teardown(self) -> None:
        if self._perturbation is not None:
            self._perturbation.restore()
            self._perturbation = None
        if self._hooks is not None:
            try:
                self._hooks.set_callback(None)
            except Exception:
                pass
        if self._session is not None:
            try:
                self._session.close()
            except Exception as e:
                log.warning("session close failed: %s", e)
        if self._hooks is not None:
            self._hooks.close()
        self._session = self._backend = self._hooks = None

    def close(self) -> None:
        self._teardown()
        self._ended = True

    def __enter__(self) -> AbcCodeEnv:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------ callbacks
    def _on_control_step(self, _backend: Any = None) -> None:
        try:
            hooks = self._hooks
            if hooks is None:
                return
            turn = self._cur_turn
            if self.config.diagnostics and self._diag is not None:
                s = hooks.contact_sample(turn)
                if s is not None:
                    self._diag.add(s)
            if self.config.eval_every_control_step:
                ev = hooks.evaluate()
                if ev:
                    self._cell_max_reward = max(
                        self._cell_max_reward, float(ev.get("reward") or 0.0)
                    )
                    if ev.get("success") or ev.get("ever_success"):
                        if not self._ever_success:
                            self._ever_success_t = hooks.sim_time()
                        self._cell_any_success = self._cell_any_success or bool(ev.get("success"))
                        self._ever_success = True
            if self.config.record_video:
                t = hooks.sim_time()
                if t - self._last_frame_t >= 1.0 / self.config.video_fps - 1e-9:
                    img = hooks.render_external(self.config.video_camera, self.config.video_size)
                    if img is not None:
                        self.video_frames.append(
                            VideoFrame(img, turn, t, hooks.physics_steps() or 0)
                        )
                        self._last_frame_t = t
        except Exception as e:  # never let diagnostics break physics; record it
            self._callback_errors.append(repr(e))
            if len(self._callback_errors) == 1:
                log.exception("control-step callback failed")

    def pop_video_frames(self) -> list[VideoFrame]:
        out, self.video_frames = self.video_frames, []
        return out

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        task: str = "handover",
        seed: int = 0,
        limits: EpisodeLimits | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Observation, dict[str, Any]]:
        self._teardown()
        spec = get_task(task)
        self.task, self.seed = spec, int(seed)
        self.limits = limits or spec.default_limits
        self.options = dict(options or {})
        self._turn = 0
        self._cur_turn = 0
        self._physics_used = 0
        self._ever_success = False
        self._ever_success_t: float | None = None
        self._cell_max_reward = 0.0
        self._cell_any_success = False
        self._callback_errors: list[str] = []
        self._last_frame_t = -1e9
        self._terminal_reason: str | None = None
        self._diag = EpisodeDiagnostics(spec.diagnostics) if self.config.diagnostics else None
        self.video_frames = []
        self._t_start = time.perf_counter()
        self._ended = False
        try:
            self._backend = self._backend_factory()(
                task=spec,
                seed=self.seed,
                config=self.config,
                limits=self.limits,
                options=self.options,
            )
            self._perturbation = self._perturb(spec)
            self.reset_state = self._restore_reset(spec)
            if self.config.execution_offset_m > 0:
                self._backend.set_execution_offset(self.config.execution_offset_m, self.seed)
            self._hooks = _Hooks(self._backend, spec)
            self._has_callback = self._hooks.set_callback(self._on_control_step)
            sf = self.config.session_factory or default_session_factory
            provider = self._depth_provider(spec)
            extra = {} if provider is None else {"depth_provider": provider}
            self._session = sf(
                self._backend,
                self.limits.session,
                self.config.sandbox,
                self.config.sdk_profile,
                **extra,
            )
            sdk = getattr(self._session, "sdk_description", "") or ""
            native = self._hooks.evaluate()
            self._on_control_step()  # initial diagnostics sample + first video frame
            images = self._auto_views("reset")
            state = self._backend.get_state()
            binfo = self._backend.info()
        except Exception as e:
            self._ended = True
            self._terminal_reason = "infrastructure_failure"
            self._teardown()
            raise InfrastructureError(f"Reset failed: {type(e).__name__}: {e}") from e
        if self._diag is not None:
            self._diag.start_side = native.get("start_side") or self._hooks.scene_config().get(
                "side"
            )
        self.scene_config = {
            **self._hooks.scene_config(),
            "perturbation": None if self._perturbation is None else self._perturbation.record,
            "depth_source": self._depth_record(),
            "reset": None if self.reset_state is None else self.reset_state.record(),
        }
        self.versions = dependency_versions()
        self.instruction = spec.render_instruction(self._hooks.instruction())
        if self.reset_state is not None:
            from .resets.episode import situated_instruction  # lazy: imports mujoco

            self.instruction = situated_instruction(self.instruction, self.reset_state)
        self._reset_reward = float(native.get("reward") or 0.0)
        obs = Observation(
            instruction=self.instruction,
            turn=0,
            feedback="",
            images=images,
            robot_state=state,
            turns_remaining=self.limits.max_turns,
            physics_steps_remaining=self.limits.max_physics_steps,
            sdk_description=sdk,
            cell_status=None,
        )
        info = {
            "task": spec.to_dict(),
            "seed": self.seed,
            "limits": self.limits.to_dict(),
            "options": _jsonable(self.options),
            "scene_config": self.scene_config,
            "abc_instruction": self._hooks.instruction(),
            "versions": self.versions,
            "backend_info": binfo.to_dict(),
            "env_config": self.config.to_dict(),
            "isolation": _jsonable(getattr(self._session, "isolation", None)),
            "native": native,
            "reset_reward": self._reset_reward,
            "has_control_callback": self._has_callback,
            "diagnostics": self._diag.summarize(native) if self._diag else {},
            "budgets": self.budgets(),
        }
        self._last_native = native
        return obs, info

    def _restore_reset(self, spec: TaskSpec) -> Any:
        """Restore ``options["reset"]`` (an ``abc_rl.resets`` state) as the episode start."""
        value = self.options.get("reset")
        if not value:
            return None
        from .resets.episode import apply_reset  # lazy: imports mujoco

        return apply_reset(self._backend, value, task=spec.name, seed=self.seed)

    def _depth_provider(self, spec: TaskSpec) -> Any:
        """The episode's depth provider when the profile's depth comes from one, else None."""
        if get_profile(self.config.sdk_profile).depth != "provider":
            return None
        from .depth.sources import build_depth_provider  # lazy: scipy, and torch if estimated

        return build_depth_provider(
            self.config.depth_source,
            task=spec.name,
            seed=self.seed,
            estimator=self.config.depth_estimator,
        )

    def _depth_record(self) -> dict[str, Any]:
        """Where ``look(..., depth=True)`` depth came from in this episode, for the trace."""
        depth = get_profile(self.config.sdk_profile).depth
        provider = getattr(self._session, "depth_provider", None)
        if depth == "provider" and provider is not None:
            return provider.record()
        if depth == "backend" and self.config.enable_depth:
            return {"source": "sim", "calibrated": True}
        return {"source": "none"}

    def _auto_views(self, label: str) -> list[ImageRef]:
        out = []
        for cam in self.config.auto_views:
            f = self._backend.render(cam, depth=False)
            meta = f.meta()
            if self.config.sdk_profile != "full":
                # Calibration stays runner-side when the SDK profile withholds it.
                meta = {k: meta[k] for k in ("camera", "time_s", "height", "width") if k in meta}
            out.append(
                ImageRef(
                    camera=cam,
                    label=f"auto:{label}",
                    time_s=float(f.time_s),
                    array=f.rgb,
                    meta=meta,
                )
            )
        return out

    def budgets(self) -> dict[str, Any]:
        lim = self.limits
        return {
            "turns_used": self._turn,
            "max_turns": lim.max_turns,
            "turns_remaining": max(0, lim.max_turns - self._turn),
            "physics_steps_used": self._physics_used,
            "max_physics_steps": lim.max_physics_steps,
            "physics_steps_remaining": max(0, lim.max_physics_steps - self._physics_used),
        }

    # ------------------------------------------------------------------- step
    def step(self, code: str) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if self._backend is None and self._terminal_reason is None:
            raise EpisodeOverError("No episode in progress; call reset() before step()")
        if self._ended:
            raise EpisodeOverError(
                f"Episode is over (terminal_reason={self._terminal_reason!r}); call reset()"
            )
        with self._lock:
            return self._step(code)

    def _step(self, code: str) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        assert self._hooks is not None and self.task is not None
        hooks = self._hooks
        self._cur_turn = self._turn + 1
        self._cell_max_reward = 0.0
        self._cell_any_success = False
        steps_before = hooks.physics_steps()
        t0 = time.perf_counter()
        try:
            cell: CellResult = self._session.run_cell(code)
        except Exception as e:
            self._turn += 1
            partial = getattr(e, "partial_result", None)
            steps_now = hooks.physics_steps()
            if steps_now is not None:
                self._physics_used = steps_now
            elif partial is not None:
                self._physics_used += int(partial.physics_steps)
            self._fail_infra(e)
            raise InfrastructureError(
                f"Cell execution failed: {type(e).__name__}: {e}", partial_result=partial
            ) from e
        wall = time.perf_counter() - t0
        self._turn += 1
        steps_after = hooks.physics_steps()
        if steps_after is not None:
            self._physics_used = steps_after
            cell_steps = steps_after - (steps_before or 0)
        else:
            cell_steps = int(cell.physics_steps)
            self._physics_used += cell_steps
        try:
            native = hooks.evaluate()
            if not self._has_callback:
                self._on_control_step()
            else:
                # Sample the post-cell state once if the cell moved nothing; ``steps_after``
                # can be 0 (no motion yet), so compare with None explicitly.
                tl = self._diag.timeline if self._diag is not None else None
                if tl is not None and (
                    not len(tl) or steps_after is None or tl.step[-1] != steps_after
                ):
                    s = hooks.contact_sample(self._cur_turn)
                    if s is not None:
                        self._diag.add(s)
            images = list(cell.images) + self._auto_views(f"after cell {self._turn}")
            state = self._backend.get_state()
        except Exception as e:
            self._fail_infra(e)
            raise InfrastructureError(
                f"Post-cell observation failed: {type(e).__name__}: {e}"
            ) from e
        self._last_native = native
        success_now = bool(native.get("success", False))
        if success_now:
            self._ever_success = True
        reward = float(native.get("reward") or 0.0)

        lim = self.limits
        terminated = truncated = False
        reason: str | None = None
        if success_now and self.config.end_on_success:
            terminated, reason = True, "success"
        elif cell.done_requested:
            terminated, reason = True, "agent_done"
        elif cell.status == "budget_exhausted" or self._physics_used >= lim.max_physics_steps:
            truncated, reason = True, "physics_budget"
        elif self._turn >= lim.max_turns:
            truncated, reason = True, "turn_budget"

        info: dict[str, Any] = {
            "terminal_reason": reason,
            "task_reward": reward,
            "task_success": success_now,
            "native": native,
            "native_during_cell": {
                "max_reward": max(self._cell_max_reward, reward),
                "any_success": self._cell_any_success or success_now,
            },
            "ever_success": self._ever_success,
            "cell": cell.to_dict(),
            "cell_physics_steps": cell_steps,
            "cell_wall_s": wall,
            "budgets": self.budgets(),
        }
        if self._callback_errors:
            info["callback_errors"] = list(self._callback_errors[:5])
        if reason is not None:
            self._ended = True
            self._terminal_reason = reason
            info["final"] = self._finalize(native)
        if self._diag is not None:
            info["diagnostics"] = self._diag.summarize(
                info.get("final", {}).get("settled_native") or native, series=reason is not None
            )
        obs = Observation(
            instruction=self.instruction,
            turn=self._turn,
            feedback=self._feedback(cell, cell_steps, reason),
            images=images,
            robot_state=state,
            turns_remaining=max(0, lim.max_turns - self._turn),
            physics_steps_remaining=max(0, lim.max_physics_steps - self._physics_used),
            sdk_description="",
            cell_status=cell.status,
        )
        return obs, reward, terminated, truncated, info

    def _fail_infra(self, e: BaseException) -> None:
        self._ended = True
        self._terminal_reason = "infrastructure_failure"
        log.error("infrastructure failure: %r", e)

    def _finalize(self, native_end: dict[str, Any]) -> dict[str, Any]:
        assert self._hooks is not None
        out: dict[str, Any] = {
            "terminal_reason": self._terminal_reason,
            "success_at_end": bool(native_end.get("success", False)),
            "reward_at_end": float(native_end.get("reward") or 0.0),
            "ever_success_before_settle": self._ever_success,
            "settle_s": self.config.settle_s,
            "wall_time_s": time.perf_counter() - self._t_start,
        }
        try:
            self._cur_turn = -1
            steps = self._hooks.settle(self.config.settle_s)
            settled = self._hooks.evaluate() if steps else native_end
            if steps and not self._has_callback:
                self._on_control_step()
            out["settle_physics_steps"] = steps
            out["settled_success"] = bool(settled.get("success", False))
            out["settled_reward"] = float(settled.get("reward") or 0.0)
            out["settled_native"] = settled
            if settled.get("success"):
                self._ever_success = True
        except Exception as e:
            out["settle_error"] = repr(e)
            out["settled_success"] = out["success_at_end"]
            out["settled_reward"] = out["reward_at_end"]
        out["reset_reward"] = self._reset_reward
        out["improvement"] = normalized_improvement(out["settled_reward"], self._reset_reward)
        out["ever_success"] = self._ever_success
        out["ever_success_t"] = self._ever_success_t
        out["physics_steps"] = self._physics_used
        out["turns"] = self._turn
        return out

    def end_episode(self) -> dict[str, Any]:
        """Policy stopped (``act`` returned None): end like ``done()``.  Returns
        ``{"terminal_reason", "final", "diagnostics"}`` (runner-side)."""
        if self._ended or self._hooks is None:
            return {}
        native = self._hooks.evaluate()
        self._terminal_reason = "success" if native.get("success") else "agent_done"
        self._ended = True
        final = self._finalize(native)
        return {
            "terminal_reason": self._terminal_reason,
            "final": final,
            "diagnostics": self.diagnostics_snapshot(final.get("settled_native") or native),
        }

    def diagnostics_snapshot(
        self, native: dict[str, Any] | None = None, series: bool = True
    ) -> dict[str, Any]:
        if self._diag is None:
            return {}
        return self._diag.summarize(
            native if native is not None else getattr(self, "_last_native", {}), series=series
        )

    def contact_timeline(self) -> ContactTimeline | None:
        """Every contact sample of the episode so far (runner side), or None without diagnostics."""
        return None if self._diag is None else self._diag.timeline

    def mark_infrastructure_failure(self, reason: str = "") -> None:
        """End the episode as infrastructure_failure after a policy or provider crash."""
        self._fail_infra(RuntimeError(reason))

    @property
    def terminal_reason(self) -> str | None:
        return self._terminal_reason

    # --------------------------------------------------------------- feedback
    def _feedback(self, cell: CellResult, cell_steps: int, reason: str | None) -> str:
        """Model-visible feedback, built only from the CellResult and budgets."""
        lim = self.limits
        warnings_shown = get_profile(self.config.sdk_profile).motion_warnings
        lines = [f"Cell {self._turn} status: {cell.status}"]
        if cell.done_requested:
            lines.append(f"done() called{': ' + cell.done_message if cell.done_message else ''}")
        if cell.stdout:
            lines.append("stdout:\n" + cell.stdout.rstrip())
        if cell.error:
            lines.append("error:\n" + cell.error.rstrip())
        if cell.motions:
            lines.append(f"motions ({len(cell.motions)}):")
            for i, m in enumerate(cell.motions, 1):
                parts = [
                    f"  {i}. {m.status}",
                    f"{m.duration_s:.2f}s",
                    f"{m.physics_steps} steps",
                    f"waypoints {m.waypoints_completed}",
                ]
                if m.tracking_error:
                    te = ", ".join(
                        f"{a} {v.get('pos_m', 0.0) * 1000:.1f}mm/{np.degrees(v.get('rot_rad', 0.0)):.1f}deg"
                        for a, v in m.tracking_error.items()
                    )
                    parts.append(f"tracking err {te}")
                parts.append(f"grippers L {m.state.left.gripper:.2f} R {m.state.right.gripper:.2f}")
                if m.status != "ok" and m.message and m.message not in (cell.error or ""):
                    parts.append(m.message)
                elif m.status == "ok" and warnings_shown:
                    parts.extend(_motion_warnings(m.message))
                lines.append(" | ".join(parts))
        lines.append(f"physics steps this cell: {cell_steps}")
        lines.append(
            f"budget: turns {self._turn}/{lim.max_turns} used ({max(0, lim.max_turns - self._turn)} left); "
            f"physics steps {self._physics_used}/{lim.max_physics_steps} used "
            f"({max(0, lim.max_physics_steps - self._physics_used)} left)"
        )
        cams = [im.camera + (f" ({im.label})" if im.label else "") for im in cell.images]
        if cams:
            lines.append("shown images: " + ", ".join(cams))
        if self.config.auto_views:
            lines.append("fresh views after the cell: " + ", ".join(self.config.auto_views))
        if reason is not None:
            lines.append(
                {
                    "agent_done": "Episode ended: done() was called.",
                    "turn_budget": "Episode ended: turn budget exhausted.",
                    "physics_budget": "Episode ended: physics budget exhausted.",
                    "success": "Episode ended.",
                }.get(reason, "Episode ended.")
            )
        text = "\n".join(lines)
        if len(text) > self.config.max_feedback_chars:
            text = text[: self.config.max_feedback_chars - 20] + "\n...[truncated]"
        return text
