"""Parent-side RPC handler, the only code that calls the backend."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .. import contract as C
from ..errors import BackendError
from ..orientation import AUTO_ORIENTATIONS, auto_orientation_order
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


def _parse_waypoints(
    raw: Any, *, auto_orientation: bool = False
) -> tuple[list[C.Waypoint], list[tuple[int, str]]]:
    """Waypoints and the ``(index, arm)`` targets given without an orientation.

    A target without ``quat`` is refused unless ``auto_orientation``; it then carries a
    placeholder orientation until ``BackendServer`` picks one.
    """
    if not isinstance(raw, list) or not raw:
        raise Refusal("value_error", "Expected waypoints as a non-empty list")
    if len(raw) > _MAX_WAYPOINTS:
        raise Refusal(
            "value_error", f"Expected at most {_MAX_WAYPOINTS} waypoints per motion, got {len(raw)}"
        )
    out = []
    auto: list[tuple[int, str]] = []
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
                if p.get("quat") is None and auto_orientation:
                    auto.append((i, arm))
                    p = {**p, "quat": AUTO_ORIENTATIONS[0][1]}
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
    return out, auto


def _fmt_xyz(p: Any) -> str:
    return "(" + ", ".join(f"{float(v):+.3f}" for v in p) + ")"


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
        if self.profile.auto_orientation and not callable(getattr(backend, "check", None)):
            raise ValueError(
                f"Expected a backend with check(waypoints) for profile {self.profile.name!r}, "
                f"got {type(backend).__name__}"
            )
        if self.profile.kinematics and not isinstance(backend, C.KinematicsBackend):
            raise ValueError(
                f"Expected a backend with solve_ik / forward_kinematics / joint_limits / "
                f"kinematic_quality / execute_joints for profile {self.profile.name!r}, "
                f"got {type(backend).__name__}"
            )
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
        #: the cell line that issued each motion (viewer metadata, parallel to ``motions``)
        self.motion_lines: list[int | None] = []
        self._line: int | None = None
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
        self.motion_lines = []
        self.backend_time = 0.0
        self.calls = 0
        self.done_in_cell = False
        self.infra_error = None
        self.interrupted = None

    def handle(self, op: str, args: Any, line: Any = None) -> Any:
        """``line`` is the cell line making the call, kept beside the motion it starts (never shown)."""
        self._line = line if isinstance(line, int) and not isinstance(line, bool) else None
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
            wps, auto = _parse_waypoints(
                args.get("waypoints"), auto_orientation=self.profile.auto_orientation
            )
            self._check_can_move()
            resolved = self._resolve_orientations(wps, auto)
            if isinstance(resolved, C.MotionResult):
                self._add_motion(resolved)
                return resolved.to_dict()
            return self._execute(resolved)
        if op == "check":
            return self._reachable(args)
        if op == "ik":
            return self._ik(args)
        if op == "fk":
            pose = self._backend(self.backend.forward_kinematics, self._arm(args), self._q(args))
            return {
                "position": [float(v) for v in pose.position],
                "quat": [float(v) for v in pose.quat],
            }
        if op == "limits":
            lo, hi = self._backend(self.backend.joint_limits, self._arm(args))
            return {"lower": lo, "upper": hi}
        if op == "quality":
            return self._backend(self.backend.kinematic_quality, self._arm(args), self._q(args))
        if op == "move_joints":
            self._check_can_move()
            arm, q = self._arm(args), self._q(args)
            grip, dur = args.get("gripper"), args.get("duration")
            r = self._backend(self.backend.execute_joints, arm, q, grip, dur)
            self._add_motion(r)
            if r.status in ("budget_exhausted", "episode_over"):
                self.ended = r.status
                self.ended_message = r.message
            return r.to_dict()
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

    @staticmethod
    def _arm(args: dict) -> str:
        arm = args.get("arm")
        if arm not in C.ARMS:
            raise Refusal("value_error", f"Expected arm in {list(C.ARMS)}, got {arm!r}")
        return arm

    @staticmethod
    def _q(args: dict) -> list[float]:
        q = args.get("joints")
        try:
            q = [float(v) for v in q]
        except (TypeError, ValueError):
            raise Refusal("value_error", f"Expected joints as 6 numbers (rad), got {q!r}") from None
        if len(q) != 6 or not all(math.isfinite(v) for v in q):
            raise Refusal("value_error", f"Expected joints as 6 finite numbers (rad), got {q!r}")
        return q

    def _ik(self, args: dict) -> dict:
        """``robot.ik``: a joint solution for a grasp-point position (and orientation); with only
        a position, the first orientation the robot would choose itself (as ``move`` does)."""
        arm = self._arm(args)
        pose = {"position": args.get("position"), "quat": args.get("quat")}
        wps, auto = _parse_waypoints(
            [{arm: {"pose": pose}}], auto_orientation=self.profile.auto_orientation
        )
        resolved = self._resolve_orientations(wps, auto)
        if isinstance(resolved, C.MotionResult):
            f = resolved.failure or {}
            details = {k: v for k, v in f.items() if k not in ("waypoint", "arm", "reason")}
            if f.get("reason") == "out_of_reach":
                # The closest point the grasp point reaches in that direction (pointing down).
                free = self._backend(
                    self.backend.solve_ik,
                    arm,
                    C.Pose(tuple(pose["position"]), AUTO_ORIENTATIONS[0][1]),
                )
                details["nearest_reachable_position"] = free.get("nearest_reachable_position")
            return {
                **details,
                "ok": False,
                "joints": None,
                "quat": None,
                "reason": f.get("reason"),
                "message": resolved.message.split(": ", 1)[-1],
            }
        target = getattr(resolved[0], arm).pose
        out = dict(self._backend(self.backend.solve_ik, arm, target))
        out["quat"] = [float(v) for v in target.quat] if out.get("ok") else None
        return out

    def _reachable(self, args: dict) -> dict:
        """``robot.reachable``: whether one arm can be planned to a position (and orientation)."""
        arm = args.get("arm")
        if arm not in C.ARMS:
            raise Refusal("value_error", f"Expected arm in {list(C.ARMS)}, got {arm!r}")
        pose = {"position": args.get("position"), "quat": args.get("quat")}
        wps, auto = _parse_waypoints(
            [{arm: {"pose": pose}}], auto_orientation=self.profile.auto_orientation
        )
        resolved = self._resolve_orientations(wps, auto)
        if isinstance(resolved, C.MotionResult):
            return {"reachable": False, "message": resolved.message}
        r = self._backend(self.backend.check, resolved)
        return {"reachable": r.status == "ok", "message": r.message}

    def _resolve_orientations(
        self, wps: list[C.Waypoint], auto: list[tuple[int, str]]
    ) -> list[C.Waypoint] | C.MotionResult:
        """Give each position-only target the first orientation the backend can plan.

        Each candidate is checked as a single target from the current commanded pose, so
        the check is IK feasibility, not the whole plan. With none feasible, nothing moves
        and the result says whether the position or only the orientation is out of reach.
        """
        if not auto:
            return wps
        wps = list(wps)
        for i, arm in auto:
            target: C.ArmTarget = getattr(wps[i], arm)
            position = target.pose.position
            current = self._previous_quat(wps, i, arm)
            last: C.MotionResult | None = None
            chosen = None
            for _, quat in auto_orientation_order(current):
                probe = C.Waypoint(**{arm: C.ArmTarget(C.Pose(position, quat), None)})
                last = self._backend(self.backend.check, [probe])
                if last.status == "ok":
                    chosen = quat
                    break
            if chosen is None:
                return self._unreachable_everywhere(i, arm, position, last)
            new = C.ArmTarget(C.Pose(position, chosen), target.gripper)
            wps[i] = C.Waypoint(
                **{**{a: getattr(wps[i], a) for a in C.ARMS}, arm: new},
                duration_s=wps[i].duration_s,
            )
        return wps

    def _previous_quat(self, wps: list[C.Waypoint], i: int, arm: str) -> tuple | None:
        for w in reversed(wps[:i]):
            t = getattr(w, arm)
            if t is not None and t.pose is not None:
                return t.pose.quat
        return self._backend(self.backend.get_state).arm(arm).pose.quat

    def _unreachable_everywhere(
        self, i: int, arm: str, position: tuple, last: C.MotionResult | None
    ) -> C.MotionResult:
        failure = dict((last.failure if last is not None else None) or {})
        near = failure.get("nearest_reachable_position")
        if failure.get("reason") == "out_of_reach" and near is not None:
            gap_cm = float(np.linalg.norm(np.subtract(near, position))) * 100
            why = (
                f"position {_fmt_xyz(position)} is out of reach; the closest reachable point "
                f"in that direction is {_fmt_xyz(near)}, {gap_cm:.1f} cm away."
            )
            reason = "out_of_reach"
        elif failure.get("reason") == "below_table":
            why = f"position {_fmt_xyz(position)} is below the table surface (z must be >= 0)."
            reason = "below_table"
        else:
            why = (
                f"no gripper orientation reaches position {_fmt_xyz(position)} (tried pointing "
                "straight down and tilted forward up to horizontal). Try a lower or closer "
                "position, or the other arm."
            )
            reason = "no_orientation"
        return C.MotionResult(
            status="unreachable",
            message=f"Nothing was executed. Waypoint {i}, {arm} arm: {why}",
            physics_steps=0,
            duration_s=0.0,
            waypoints_completed=0,
            state=self._backend(self.backend.get_state),
            failure={
                "waypoint": i,
                "arm": arm,
                "reason": reason,
                "target_position": list(position),
            },
        )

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

    def _add_motion(self, r: C.MotionResult) -> None:
        self.motions.append(r)
        self.motion_lines.append(self._line)

    def _execute(self, waypoints: list) -> dict:
        self._check_can_move()
        r = self._backend(self.backend.execute, waypoints)
        self._add_motion(r)
        if r.status in ("budget_exhausted", "episode_over"):
            self.ended = r.status
            self.ended_message = r.message
        return r.to_dict()
