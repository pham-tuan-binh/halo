"""Simulator-free episode backend for env/trace/replay tests and demos.

``KinematicFakeBackend`` implements ``abc_harness.contract.RobotBackend`` plus the
privileged hooks ``AbcCodeEnv`` uses (``evaluate``, ``scene_config``,
``on_control_step``, ``contact_sample``, ``render_external``, ``settle``,
``physics_steps``).  Physics is a cartoon: tool positions interpolate linearly,
one object (or N "bottles") sticks to a gripper that closes within 4 cm of it,
falls under gravity when nothing holds it.  Enough to exercise handover
diagnostics (grasp, both-hold, release, drop, place) without MuJoCo.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from abc_harness.contract import (
    ArmState,
    ArmTarget,
    BackendInfo,
    CameraFrame,
    MotionResult,
    Pose,
    RobotState,
    Waypoint,
)

from .diagnostics import ObjectSample, StepSample

PHYSICS_DT = 0.002
DECIMATION = 17
CONTROL_DT = PHYSICS_DT * DECIMATION
HOME = {"left": (0.25, 0.25, 0.25), "right": (0.25, -0.25, 0.25)}
BOUNDS = {"x": (0.05, 0.75), "y": (-0.6, 0.6), "z": (0.0, 0.6)}
GRASP_RADIUS = 0.04
TABLE_X = (0.0, 0.6)
TABLE_Y = (-0.65, 0.65)
BIN_XY = (0.45, 0.0)


class KinematicFakeBackend:
    def __init__(
        self,
        task: str = "handover",
        seed: int = 0,
        image_size: tuple[int, int] = (120, 160),
        physics_budget: int = 60_000,
        randomization: dict[str, Any] | None = None,
        **_: Any,
    ) -> None:
        self.task = task
        self.seed = int(seed)
        self.image_size = tuple(image_size)
        self.physics_budget = int(physics_budget)
        rng = np.random.default_rng(seed)
        self.tcp = {a: np.array(HOME[a], dtype=float) for a in ("left", "right")}
        self.grip = {"left": 1.0, "right": 1.0}
        self.time_s = 0.0
        self.physics_steps = 0
        self.on_control_step: Callable[[Any], None] | None = None
        self.closed = False
        n = 1
        if task == "bottle_placement":
            n = int((randomization or {}).get("bottle_count", 2))
        self.objects: dict[str, dict[str, Any]] = {}
        self.side = "left" if rng.random() < 0.5 else "right"
        for i in range(n):
            if task == "handover":
                sign = 1.0 if self.side == "left" else -1.0
                pos = np.array([rng.uniform(0.25, 0.45), sign * rng.uniform(0.15, 0.35), 0.0])
                name = "task_object_joint"
            else:
                pos = np.array([rng.uniform(0.2, 0.4), rng.uniform(-0.35, 0.35), 0.0])
                name = f"bottle_{i}_joint"
            self.objects[name] = {"pos": pos, "vz": 0.0, "held": set()}
        self.instruction = {"handover": "inhand transfer the item to other side"}.get(
            task, "put the plastic bottles in the bin"
        )
        self._ever = False

    # ---- RobotBackend ------------------------------------------------------
    def info(self) -> BackendInfo:
        return BackendInfo(
            name="fake/kinematic",
            cameras=("top", "left_wrist", "right_wrist"),
            image_size=self.image_size,  # type: ignore[arg-type]
            has_depth=False,
            physics_dt_s=PHYSICS_DT,
            control_dt_s=CONTROL_DT,
            workspace_bounds=BOUNDS,
            max_tool_speed_m_s=0.5,
            gripper_max_width_m=0.09,
            notes="kinematic fake backend",
        )

    def _arm_state(self, a: str) -> ArmState:
        return ArmState(
            Pose(tuple(float(v) for v in self.tcp[a]), (0.0, 1.0, 0.0, 0.0)),
            float(self.grip[a]),  # type: ignore[arg-type]
            (0.0,) * 6,
            0.09 * float(self.grip[a]),
        )

    def get_state(self) -> RobotState:
        return RobotState(
            self._arm_state("left"), self._arm_state("right"), self.time_s, self.physics_steps
        )

    def _image(self, camera: str, size: tuple[int, int] | None = None) -> np.ndarray:
        h, w = size or self.image_size
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (70, 90, 110) if camera == "top" else (40, 40, 40)

        def px(p: np.ndarray) -> tuple[int, int]:
            # top view: x forward -> up in image, y left -> left in image
            u = int((0.7 - (p[1] + 0.7) / 1.4 * 1.0) * w + 0.15 * w)
            v = int((1.0 - (p[0] + 0.05) / 0.8) * h)
            return max(0, min(w - 1, u)), max(0, min(h - 1, v))

        def dot(p: np.ndarray, r: int, col: tuple[int, int, int]) -> None:
            u, v = px(p)
            r = max(1, int(r + 6 * float(p[2])))
            img[max(0, v - r) : v + r, max(0, u - r) : u + r] = col

        img[:, w // 2 - 1 : w // 2 + 1] = (200, 200, 200)
        if self.task == "bottle_placement":
            dot(np.array([BIN_XY[0], BIN_XY[1], 0.0]), 8, (30, 30, 30))
        for o in self.objects.values():
            dot(o["pos"], 4, (230, 120, 30))
        dot(self.tcp["left"], 3, (60, 200, 90))
        dot(self.tcp["right"], 3, (80, 120, 240))
        return img

    def render(self, camera: str, depth: bool = False) -> CameraFrame:
        if camera not in self.info().cameras:
            raise ValueError(f"Expected camera in {list(self.info().cameras)}, got {camera!r}")
        return CameraFrame(
            camera,
            self._image(camera),
            self.time_s,
            (100.0, 100.0, self.image_size[1] / 2, self.image_size[0] / 2),
            np.eye(4),
        )

    def home_waypoint(self) -> Waypoint:
        return Waypoint(
            ArmTarget(Pose(HOME["left"]), 1.0), ArmTarget(Pose(HOME["right"]), 1.0), None
        )

    def _unreachable(self, waypoints: Sequence[Waypoint]) -> MotionResult | None:
        """The ``unreachable`` result for the first target outside ``BOUNDS``, else None."""
        for wi, wp in enumerate(waypoints):
            for a in ("left", "right"):
                tgt = getattr(wp, a)
                if tgt is not None and tgt.pose is not None:
                    p = tgt.pose.position
                    for k, ax in enumerate("xyz"):
                        lo, hi = BOUNDS[ax]
                        if not (lo <= p[k] <= hi):
                            return MotionResult(
                                "unreachable",
                                f"waypoint {wi}: {a} target {ax}={p[k]:.3f} outside reachable range [{lo}, {hi}]",
                                0,
                                0.0,
                                0,
                                self.get_state(),
                                failure={"waypoint": wi, "arm": a},
                            )
        return None

    def check(self, waypoints: Sequence[Waypoint]) -> MotionResult:
        """Validate ``waypoints`` as ``execute`` would, without moving."""
        if self.closed:
            raise RuntimeError("Backend is closed")
        return self._unreachable(waypoints) or MotionResult(
            "ok", "Reachable.", 0, 0.0, 0, self.get_state()
        )

    def execute(self, waypoints: Sequence[Waypoint]) -> MotionResult:
        if self.closed:
            raise RuntimeError("Backend is closed")
        # validate all first: nothing executes on unreachable
        unreachable = self._unreachable(waypoints)
        if unreachable is not None:
            return unreachable
        steps0, t0, done = self.physics_steps, self.time_s, 0
        for wp in waypoints:
            start = {a: self.tcp[a].copy() for a in ("left", "right")}
            gstart = dict(self.grip)
            goal, ggoal = dict(start), dict(gstart)
            for a in ("left", "right"):
                tgt = getattr(wp, a)
                if tgt is not None:
                    if tgt.pose is not None:
                        goal[a] = np.array(tgt.pose.position, dtype=float)
                    if tgt.gripper is not None:
                        ggoal[a] = float(np.clip(tgt.gripper, 0.0, 1.0))
            dist = max(float(np.linalg.norm(goal[a] - start[a])) for a in ("left", "right"))
            dur = max(wp.duration_s or 0.0, dist / 0.5, 0.2)
            n = max(1, int(round(dur / CONTROL_DT)))
            for k in range(1, n + 1):
                if self.physics_steps + DECIMATION > self.physics_budget:
                    return MotionResult(
                        "budget_exhausted",
                        "physics budget exhausted",
                        self.physics_steps - steps0,
                        self.time_s - t0,
                        done,
                        self.get_state(),
                    )
                f = k / n
                for a in ("left", "right"):
                    self.tcp[a] = start[a] + f * (goal[a] - start[a])
                    self.grip[a] = gstart[a] + f * (ggoal[a] - gstart[a])
                self._control_step()
            done += 1
        return MotionResult(
            "ok",
            "ok",
            self.physics_steps - steps0,
            self.time_s - t0,
            done,
            self.get_state(),
            tracking_error={a: {"pos_m": 0.0, "rot_rad": 0.0} for a in ("left", "right")},
        )

    # ---- fake physics ------------------------------------------------------
    def _control_step(self, callback: bool = True) -> None:
        for o in self.objects.values():
            o["held"] = {
                a
                for a in ("left", "right")
                if self.grip[a] < 0.5
                and float(np.linalg.norm(self.tcp[a] - o["pos"])) < GRASP_RADIUS + 0.02
                and (a in o["held"] or float(np.linalg.norm(self.tcp[a] - o["pos"])) < GRASP_RADIUS)
            }
            if o["held"]:
                o["pos"] = np.mean([self.tcp[a] for a in o["held"]], axis=0)
                o["vz"] = 0.0
            elif o["pos"][2] > 0.0:
                o["vz"] -= 9.81 * CONTROL_DT
                o["pos"][2] = max(0.0, o["pos"][2] + o["vz"] * CONTROL_DT)
                if (
                    self.task == "bottle_placement"
                    and o["pos"][2] == 0.0
                    and math.dist(o["pos"][:2], BIN_XY) < 0.08
                ):
                    o["pos"][2] = 0.0
        self.physics_steps += DECIMATION
        self.time_s += CONTROL_DT
        ev = self.evaluate()
        self._ever = self._ever or bool(ev["success"])
        if callback and self.on_control_step is not None:
            self.on_control_step(self)

    def settle(self, seconds: float) -> int:
        n = int(round(seconds / CONTROL_DT))
        cb = self.on_control_step
        for _ in range(n):
            self.physics_steps += 0  # not charged; time still advances
            self.time_s += CONTROL_DT
            for o in self.objects.values():
                if not o["held"] and o["pos"][2] > 0:
                    o["vz"] -= 9.81 * CONTROL_DT
                    o["pos"][2] = max(0.0, o["pos"][2] + o["vz"] * CONTROL_DT)
            if cb is not None:
                cb(self)
        return n * DECIMATION

    # ---- privileged hooks -------------------------------------------------
    def scene_config(self) -> dict[str, Any]:
        return {
            "backend": "fake",
            "task": self.task,
            "seed": self.seed,
            "side": self.side,
            "objects": {k: [round(float(v), 4) for v in o["pos"]] for k, o in self.objects.items()},
        }

    def evaluate(self) -> dict[str, Any]:
        if self.task == "handover":
            o = self.objects["task_object_joint"]
            sign = 1.0 if self.side == "left" else -1.0
            p = o["pos"]
            crossed = bool(p[1] * sign <= -0.10)
            placed = bool(p[2] <= 0.10)
            on_table = bool(TABLE_X[0] <= p[0] <= TABLE_X[1] and TABLE_Y[0] <= p[1] <= TABLE_Y[1])
            success = crossed and placed and on_table and not o["held"]
            self._ever = self._ever or success
            reward = (
                1.0 if (success or self._ever) else min(0.99, max(0.0, (0.25 - p[1] * sign) / 0.35))
            )
            return {
                "reward": float(reward),
                "success": success,
                "goal_configured": True,
                "start_side": self.side,
                "object_y": float(p[1]),
                "object_z": float(p[2]),
                "crossed_to_other_side": crossed,
                "object_placed": placed,
                "object_on_table": on_table,
                "ever_success": self._ever,
            }
        names = sorted(self.objects)
        in_bin = [
            n.replace("_joint", "")
            for n in names
            if math.dist(self.objects[n]["pos"][:2], BIN_XY) < 0.08
            and self.objects[n]["pos"][2] < 0.1
            and not self.objects[n]["held"]
        ]
        success = len(in_bin) == len(names)
        self._ever = self._ever or success
        return {
            "reward": len(in_bin) / len(names),
            "success": success,
            "num_bottles_in_bin": len(in_bin),
            "num_active_bottles": len(names),
            "bottles_in_bin": in_bin,
            "ever_success": self._ever,
        }

    def contact_sample(self, turn: int = 0) -> StepSample:
        objs = {}
        for name, o in self.objects.items():
            touch: dict[str, frozenset[str]] = {}
            for a in ("left", "right"):
                d = float(np.linalg.norm(self.tcp[a] - o["pos"]))
                if a in o["held"]:
                    touch[a] = frozenset({"lf", "rf"})
                elif d < GRASP_RADIUS:
                    touch[a] = frozenset({"palm"})
                else:
                    touch[a] = frozenset()
            objs[name] = ObjectSample(
                tuple(float(v) for v in o["pos"]),
                float(o["pos"][2]),
                touch,
                bool(o["pos"][2] <= 1e-6),
            )  # type: ignore[arg-type]
        return StepSample(self.time_s, self.physics_steps, objs, turn)

    def render_external(
        self, camera: str | None = None, size: tuple[int, int] | None = None
    ) -> np.ndarray:
        return self._image("top", size)

    def close(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------- #
def fake_backend_factory(
    *, task: Any, seed: int, config: Any, limits: Any, options: dict | None = None
) -> KinematicFakeBackend:
    from .tasks import resolve_randomization

    return KinematicFakeBackend(
        task=task.name,
        seed=seed,
        image_size=tuple(config.image_size),
        physics_budget=limits.max_physics_steps,
        randomization=resolve_randomization(task, options),
    )


def fake_handover_cells(scene_config: dict[str, Any], *, drop: bool = False) -> list[str]:
    """Cells that hand the fake object over (or drop it mid-transfer) using scene knowledge."""
    p = scene_config["objects"]["task_object_joint"]
    giver = scene_config["side"]
    receiver = "right" if giver == "left" else "left"
    far_y_m = -0.25 if giver == "left" else 0.25
    mid = (0.35, 0.0, 0.2)

    def mv(arm: str, pos: tuple[float, ...], grip: float | None = None, dur_s: float = 1.0) -> str:
        return f"robot.move({arm}={tuple(round(v, 4) for v in pos)}, {arm}_gripper={grip}, duration={dur_s})"

    grasp = [
        mv(giver, (p[0], p[1], 0.05)),
        mv(giver, (p[0], p[1], 0.0)),
        mv(giver, (p[0], p[1], 0.0), 0.0, 0.4),
        mv(giver, mid),
    ]
    if drop:
        transfer = [mv(receiver, (0.35, 0.0, 0.3)), mv(giver, mid, 1.0, 0.4), "robot.wait(1.0)"]
        return ["\n".join(grasp), "\n".join(transfer), "done('dropped')"]
    transfer = [
        mv(receiver, mid),
        mv(receiver, mid, 0.0, 0.4),
        mv(giver, mid, 1.0, 0.4),
        mv(giver, (0.25, p[1], 0.25)),
        "robot.wait(0.5)",
    ]
    place = [
        mv(receiver, (0.35, far_y_m, 0.05)),
        mv(receiver, (0.35, far_y_m, 0.0)),
        mv(receiver, (0.35, far_y_m, 0.0), 1.0, 0.4),
        mv(receiver, (0.35, far_y_m, 0.2)),
    ]
    return ["\n".join(grasp), "\n".join(transfer), "\n".join(place)]
