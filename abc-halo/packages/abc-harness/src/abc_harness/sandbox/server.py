"""Parent-side RPC handler, the only code that calls the backend."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .. import contract as C
from ..errors import BackendError
from ..profiles import SdkProfile, get_profile

_MAX_WAYPOINTS = 1000


class Refusal(Exception):
    """A robot call refused for a reason the cell can handle; `kind` picks the SDK exception."""

    def __init__(self, kind: str, message: str):
        self.kind = kind
        self.message = message
        super().__init__(message)


def _finite(seq: Any, n: int, what: str) -> tuple:
    if not isinstance(seq, (list, tuple)) or len(seq) != n:
        raise Refusal("value_error", f"Expected {what} as {n} numbers, got {seq!r:.200}")
    try:
        vals = tuple(float(v) for v in seq)
    except (TypeError, ValueError):
        raise Refusal("value_error", f"Expected {what} as numbers, got {seq!r:.200}") from None
    if not all(math.isfinite(v) for v in vals):
        raise Refusal("value_error", f"Expected {what} as finite numbers, got {vals!r}")
    return vals


def _parse_waypoints(raw: Any) -> list[C.Waypoint]:
    if not isinstance(raw, list) or not raw:
        raise Refusal("value_error", "Expected waypoints as a non-empty list")
    if len(raw) > _MAX_WAYPOINTS:
        raise Refusal(
            "value_error", f"Expected at most {_MAX_WAYPOINTS} waypoints per motion, got {len(raw)}"
        )
    out = []
    for i, w in enumerate(raw):
        if not isinstance(w, dict):
            raise Refusal("value_error", f"Expected waypoint {i} as a dict, got {type(w).__name__}")
        arms = {}
        for arm in C.ARMS:
            t = w.get(arm)
            if t is None:
                arms[arm] = None
                continue
            if not isinstance(t, dict):
                raise Refusal("value_error", f"Expected waypoint {i} {arm} as a dict")
            pose = None
            if t.get("pose") is not None:
                p = t["pose"]
                if not isinstance(p, dict):
                    raise Refusal("value_error", f"Expected waypoint {i} {arm} pose as a dict")
                pos = _finite(p.get("position"), 3, f"waypoint {i} {arm} position")
                q = np.asarray(_finite(p.get("quat"), 4, f"waypoint {i} {arm} quat"))
                nq = float(np.linalg.norm(q))
                if nq < 1e-9:
                    raise Refusal(
                        "value_error", f"Expected waypoint {i} {arm} quat with non-zero norm"
                    )
                pose = C.Pose(pos, tuple(float(v) for v in q / nq))  # type: ignore[arg-type]
            g = t.get("gripper")
            if g is not None:
                (g,) = _finite([g], 1, f"waypoint {i} {arm} gripper")
                if not 0.0 <= g <= 1.0:
                    raise Refusal(
                        "value_error", f"Expected waypoint {i} {arm} gripper in [0, 1], got {g!r}"
                    )
            arms[arm] = C.ArmTarget(pose, g)
        d = w.get("duration_s")
        if d is not None:
            (d,) = _finite([d], 1, f"waypoint {i} duration")
            if d <= 0:
                raise Refusal("value_error", f"Expected waypoint {i} duration > 0 s, got {d!r}")
        out.append(C.Waypoint(arms["left"], arms["right"], d))
    return out


class BackendServer:
    """Serves one session's robot calls and holds its episode-level latches.

    `done`, `ended` and their messages survive interpreter restarts; `motions`,
    `backend_time` (seconds inside backend calls) and the failure latches reset
    at each cell.
    """

    def __init__(
        self,
        backend: C.RobotBackend,
        max_calls_per_cell: int = 10_000,
        profile: str = "full",
        depth_provider: C.DepthProvider | None = None,
    ):
        self.backend = backend
        self.profile: SdkProfile = get_profile(profile)
        if (self.profile.depth == "provider") != (depth_provider is not None):
            raise ValueError(
                f"Expected a depth provider exactly when the profile's depth is 'provider'; "
                f"profile {self.profile.name!r} has depth={self.profile.depth!r}, "
                f"provider {type(depth_provider).__name__}"
            )
        self.depth_provider = depth_provider
        self.max_calls_per_cell = int(max_calls_per_cell)
        self._info: C.BackendInfo | None = None
        self.done = False
        self.done_message = ""
        self.ended: str | None = None  # "budget_exhausted" | "episode_over"
        self.ended_message = ""
        self.motions: list[C.MotionResult] = []
        self.backend_time = 0.0
        self.calls = 0
        self.done_in_cell = False
        self.infra_error: BaseException | None = None
        self.interrupted: BaseException | None = None
        self.in_call = False

    def info(self) -> C.BackendInfo:
        if self._info is None:
            self._info = self.backend.info()
        return self._info

    def begin_cell(self) -> None:
        self.motions = []
        self.backend_time = 0.0
        self.calls = 0
        self.done_in_cell = False
        self.infra_error = None
        self.interrupted = None

    def handle(self, op: str, args: Any) -> Any:
        for latched in (self.infra_error, self.interrupted):
            if latched is not None:
                raise latched  # the backend already failed or was interrupted in this cell
        if not isinstance(args, dict):
            raise Refusal(
                "value_error", f"Expected call arguments as a dict, got {type(args).__name__}"
            )
        self.calls += 1
        if self.calls > self.max_calls_per_cell:
            raise Refusal(
                "limit",
                f"too many robot calls in one cell (limit {self.max_calls_per_cell}); "
                "end the cell and continue in the next",
            )
        t0 = time.monotonic()
        self.in_call = True
        try:
            return self._dispatch(op, args)
        except (KeyboardInterrupt, SystemExit) as e:
            # Latched so that an in-process cell's bare `except:` cannot swallow a Ctrl-C.
            self.interrupted = e
            raise
        finally:
            self.in_call = False
            self.backend_time += time.monotonic() - t0

    def _backend(self, fn: Any, *a: Any) -> Any:
        try:
            return fn(*a)
        except Exception as e:
            err = BackendError(f"backend raised {type(e).__name__}: {e}")
            self.infra_error = err
            raise err from e

    def _dispatch(self, op: str, args: dict) -> Any:
        if op not in self.profile.ops:
            raise Refusal(
                "value_error", f"operation {op!r} is not available in the {self.profile.name!r} SDK"
            )
        if op == "info":
            return self.info().to_dict()
        if op == "state":
            return self._backend(self.backend.get_state).to_dict()
        if op == "look":
            camera = args.get("camera")
            if not isinstance(camera, str):
                raise Refusal(
                    "value_error", f"Expected camera as a str, got {type(camera).__name__}"
                )
            info = self.info()
            if camera not in info.cameras:
                raise Refusal(
                    "value_error", f"Expected camera in {list(info.cameras)}, got {camera!r}"
                )
            depth = bool(args.get("depth", False))
            if depth and self.profile.depth == "none":
                raise Refusal(
                    "value_error",
                    f"depth images are not available in the {self.profile.name!r} SDK",
                )
            provider = self.depth_provider if depth else None
            # A provider that works from RGB alone never causes a simulator depth render.
            render_depth = depth if provider is None else provider.needs_simulator_depth
            try:
                f = self.backend.render(camera, render_depth)
            except ValueError as e:
                raise Refusal("value_error", str(e)) from None
            except Exception as e:
                err = BackendError(f"backend.render raised {type(e).__name__}: {e}")
                self.infra_error = err
                raise err from e
            if not self.profile.calibrated_cameras:
                # Calibration never crosses into the cell process for an uncalibrated profile.
                out = {
                    "camera": f.camera,
                    "rgb": np.asarray(f.rgb, dtype=np.uint8),
                    "time_s": float(f.time_s),
                }
                if provider is not None:
                    rgb = out["rgb"].copy()
                    sim_depth = f.depth if provider.needs_simulator_depth else None
                    d = self._backend(provider.depth, camera, rgb, sim_depth)
                    out["depth"] = np.asarray(d, dtype=np.float32)
                return out
            return {
                "camera": f.camera,
                "rgb": np.asarray(f.rgb, dtype=np.uint8),
                "depth": None if f.depth is None else np.asarray(f.depth, dtype=np.float32),
                "time_s": float(f.time_s),
                "intrinsics": [float(v) for v in f.intrinsics],
                "cam_to_workspace": np.asarray(f.cam_to_workspace, dtype=float),
            }
        if op == "execute":
            wps = _parse_waypoints(args.get("waypoints"))
            return self._execute(wps)
        if op == "home":
            self._check_can_move()
            return self._execute([self._backend(self.backend.home_waypoint)])
        if op == "done":
            msg = args.get("message", "")
            self.done = True
            self.done_in_cell = True
            self.done_message = str(msg)[:2000]
            return None
        raise Refusal("value_error", f"unknown operation {op!r}")

    def _check_can_move(self) -> None:
        if self.done:
            raise Refusal(
                "episode_over",
                "done() was already called; the episode is over and the robot cannot move",
            )
        if self.ended == "budget_exhausted":
            raise Refusal(
                "budget_exhausted",
                self.ended_message or "the physics budget is exhausted; the robot cannot move",
            )
        if self.ended == "episode_over":
            raise Refusal(
                "episode_over", self.ended_message or "the episode is over; the robot cannot move"
            )

    def _execute(self, waypoints: list) -> dict:
        self._check_can_move()
        r = self._backend(self.backend.execute, waypoints)
        self.motions.append(r)
        if r.status in ("budget_exhausted", "episode_over"):
            self.ended = r.status
            self.ended_message = r.message
        return r.to_dict()
