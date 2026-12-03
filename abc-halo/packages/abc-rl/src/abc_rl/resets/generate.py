"""Build validated reset states of one (task, seed) scene, deterministically per index.

``ResetGenerator(task, seed, perturbation)`` builds the scene exactly as an episode
does (backend, then perturbation), snapshots it, and ``generate(type, index)``
draws one start state of that type from ``SeedSequence((seed, crc32(task),
crc32(type), index))``. Each attempt starts from the scene's snapshot; a state is
kept only when nothing touches what it should not, everything stays put through a
settle, the task is not already successful, and doing nothing does not complete
it. The kept state records the native score, what a no-op and an immediate
gripper release would score, and the encoded snapshot.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from abc_harness.contract import EpisodeLimits
from abc_harness.geometry import top_down

from ..backend.snapshot import SimSnapshot, capture_state, restore_state
from ..env import EnvConfig, abc_backend_factory
from ..perturb import apply_perturbation, resolve_perturbation
from ..rungs import ARMS
from ..tasks import get_task
from . import goals
from .episode import ResetState
from .scene import Scene, orientations, side_arm, tilted

#: Seeds reset states may be built from: the dataset's train split. Eval (10,000-19,999)
#: and held-out (20,000-29,999) scenes and the ``heldout`` perturbation band never are.
TRAIN_SEEDS = (0, 10_000)
RESET_TYPES = ("reaching", "near_object", "stable_grasp", "near_goal")
#: Difficulty bins, (low, high) metres: tool offset from the grasp point (near_object),
#: object offset outward from 2 cm inside the edge of its release area (near_goal). ``index % len(bins)`` picks the bin.
DIFFICULTY_BINS: dict[str, tuple[tuple[float, float], ...]] = {
    "near_object": ((0.01, 0.05), (0.05, 0.10), (0.10, 0.25)),
    "near_goal": ((0.0, 0.02), (0.02, 0.08), (0.08, 0.15)),
}
MAX_ATTEMPTS = 12
#: The near_goal offset is measured outward from this far inside the release area's edge.
_INSIDE_M = 0.02
#: Seconds of settle before scoring, as ``EnvConfig.settle_s`` at episode end.
_SCORE_SETTLE_S = 0.5


@dataclass
class Rejection:
    """No valid state within ``MAX_ATTEMPTS``; ``reasons`` counts why attempts failed."""

    task: str
    seed: int
    type: str
    index: int
    reasons: dict[str, int]


class _Reject(Exception):
    pass


def reset_rng(task: str, seed: int, reset_type: str, index: int) -> np.random.Generator:
    key = (int(seed), zlib.crc32(task.encode()), zlib.crc32(reset_type.encode()), int(index))
    return np.random.default_rng(np.random.SeedSequence(key))


def difficulty_bin(reset_type: str, index: int) -> tuple[str, tuple[float, float] | None]:
    bins = DIFFICULTY_BINS.get(reset_type)
    if bins is None:
        return {"stable_grasp": "carry", "reaching": "reach"}[reset_type], None
    lo, hi = bins[index % len(bins)]
    return f"{lo * 100:g}-{hi * 100:g}cm", (lo, hi)


class ResetGenerator:
    """Reset states of one scene; build once, call ``generate`` per (type, index)."""

    def __init__(self, task: str, seed: int, perturbation: str = "none") -> None:
        self.spec = get_task(task)
        if self.spec.rung is not None or task not in goals.FAMILY_OF_TASK:
            raise ValueError(
                f"Expected a catalogue task in {sorted(goals.FAMILY_OF_TASK)}, got {task!r}"
            )
        if not TRAIN_SEEDS[0] <= int(seed) < TRAIN_SEEDS[1]:
            raise ValueError(
                f"Expected a train seed in [{TRAIN_SEEDS[0]}, {TRAIN_SEEDS[1]}), got {seed}"
            )
        if resolve_perturbation(perturbation).name == "heldout":
            raise ValueError("Expected a training perturbation preset, got the heldout band")
        self.family = goals.FAMILY_OF_TASK[task]
        self.seed = int(seed)
        config = EnvConfig(perturbation=perturbation, record_video=False)
        self.perturbation = resolve_perturbation(perturbation).name
        self.backend = abc_backend_factory(
            task=self.spec,
            seed=self.seed,
            config=config,
            limits=EpisodeLimits(max_physics_steps=10**9),
            options=None,
        )
        try:
            preset = resolve_perturbation(perturbation)
            self._applied = None
            if not preset.is_identity:
                self._applied = apply_perturbation(
                    self.backend,
                    preset,
                    task=self.spec.name,
                    seed=self.seed,
                    avoid_task_hues=self.spec.colour_directive,
                )
            self.scene = Scene(self.backend, self.spec.object_joint_pattern)
            self.base = capture_state(self.backend)
            self.unusable = self._scene_problem()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._applied is not None:
            self._applied.restore()
            self._applied = None
        self.backend.close()

    def __enter__(self) -> ResetGenerator:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _scene_problem(self) -> str | None:
        sc = self.backend.scene_config()
        if self.spec.screen_lost_objects and sc.get("object_lost_at_reset"):
            return "object_lost_at_reset"
        if sc.get("objects_moving_at_reset"):
            return "objects_moving_at_reset"
        if self.backend.evaluate().get("success"):
            return "success_at_reset"
        if not goals.targets(self.family, self.scene, self.backend):
            return "no_reachable_target"
        return None

    # ------------------------------------------------------------------ public
    def generate(self, reset_type: str, index: int) -> ResetState | Rejection:
        if reset_type not in RESET_TYPES:
            raise ValueError(f"Expected a reset type in {RESET_TYPES}, got {reset_type!r}")
        reasons: dict[str, int] = {}
        if self.unusable:
            return Rejection(self.spec.name, self.seed, reset_type, index, {self.unusable: 1})
        rng = reset_rng(self.spec.name, self.seed, reset_type, index)
        label, offsets = difficulty_bin(reset_type, index)
        build = getattr(self, f"_build_{reset_type}")
        for attempt in range(1, MAX_ATTEMPTS + 1):
            restore_state(self.backend, self.base)
            try:
                params, situation, holder = build(rng, offsets)
                kept = self._validate(params, holder, release_ok=reset_type == "near_goal")
            except _Reject as why:
                reasons[str(why)] = reasons.get(str(why), 0) + 1
                continue
            snap, reward, noop, release = kept
            return ResetState(
                task=self.spec.name,
                seed=self.seed,
                perturbation=self.perturbation,
                type=reset_type,
                index=int(index),
                difficulty=label,
                situation=situation,
                params=params,
                native_reward=reward,
                noop_success=noop,
                release_success=release,
                attempts=attempt,
                state=snap.to_b64(),
            )
        return Rejection(self.spec.name, self.seed, reset_type, index, reasons)

    # -------------------------------------------------------------- validation
    def _validate(
        self, params: dict[str, Any], holder: tuple[str, str] | None, *, release_ok: bool
    ) -> tuple[SimSnapshot, float, bool, bool]:
        sc, b = self.scene, self.backend
        held = holder[1] if holder else None
        for arm in ARMS:
            allow = (held,) if holder and holder[0] == arm else ()
            if sc.arm_contacts(arm, allow):
                raise _Reject("arm_contact")
        if not sc.still(sc.names):
            raise _Reject("moved_in_settle")
        if holder and holder[0] not in sc.held_by(holder[1]):
            raise _Reject("dropped_in_settle")
        if b._objects_off_table() and self.spec.screen_lost_objects:
            raise _Reject("object_lost")
        if b._objects_moving():
            raise _Reject("object_moving")
        snap = capture_state(b)
        restore_state(b, snap, episode_start=True)
        native = b.evaluate()
        if native.get("success"):
            raise _Reject("already_successful")
        reward = float(native.get("reward") or 0.0)
        b.settle(_SCORE_SETTLE_S)
        noop = bool(b.evaluate().get("success"))
        if noop:
            raise _Reject("noop_succeeds")
        release = False
        if holder:
            restore_state(b, snap, episode_start=True)
            sc.grip(holder[0], 1.0)
            b.settle(_SCORE_SETTLE_S)
            release = bool(b.evaluate().get("success"))
            if release and not release_ok:
                raise _Reject("release_succeeds")
        restore_state(b, snap, episode_start=True)
        params["tools"] = {a: [round(float(v), 4) for v in sc.tool(a)] for a in ARMS}
        return snap, reward, noop, release

    # --------------------------------------------------------------- builders
    def _random_pose(self, rng: np.random.Generator, arm: str):
        sign = 1.0 if arm == "left" else -1.0
        pos = (rng.uniform(0.12, 0.50), sign * rng.uniform(-0.10, 0.45), rng.uniform(0.05, 0.35))
        yaw = rng.uniform(-math.pi, math.pi)
        quats = [top_down(yaw), tilted(30, yaw), tilted(45, yaw), tilted(60, yaw)]
        start = int(rng.integers(len(quats)))
        return pos, quats[start:] + quats[:start]

    def _build_reaching(self, rng, _offsets):
        moved = {}
        for arm in ARMS:
            pos, quats = self._random_pose(rng, arm)
            grip = float(rng.choice([0.0, 1.0]))
            if not any(self.scene.place_arm(arm, pos, q, grip) for q in quats):
                raise _Reject("ik")
            moved[arm] = {"tool": [round(v, 4) for v in pos], "gripper": grip}
        params = {"arms": moved}
        return params, "Both arms start away from their home pose.", None

    def _target(self, rng) -> str:
        names = goals.targets(self.family, self.scene, self.backend)
        if not names:
            raise _Reject("no_target")
        return names[int(rng.integers(len(names)))]

    def _build_near_object(self, rng, offsets):
        sc = self.scene
        name = self._target(rng)
        box = sc.box(name)
        c, top, bottom = box.center, box.hi[2], box.lo[2]
        z = max(bottom + 0.5 * (top - bottom), top - 0.03, 0.012)
        arm = side_arm(c[1])
        yaw = sc.grasp_yaw(name)
        yaw = 0.0 if yaw is None else yaw
        r = rng.uniform(*offsets)
        u = rng.normal(size=3)
        u[2] = abs(u[2])
        u /= np.linalg.norm(u)
        pos = np.array([c[0], c[1], z]) + r * u
        pos[2] = max(pos[2], 0.01)
        grip = float(rng.choice([1.0, 0.0], p=[0.7, 0.3]))
        if not any(sc.place_arm(arm, pos, q, grip) for q in orientations(yaw)):
            raise _Reject("ik")
        params = {
            "object": name,
            "arm": arm,
            "offset_m": round(float(np.linalg.norm(pos - [c[0], c[1], z])), 4),
            "gripper": grip,
        }
        state = "open" if grip > 0.5 else "closed"
        noun = goals.noun(self.family, self.backend)
        return params, f"The {arm} gripper starts {state}, close to {noun}.", None

    def _hold(self, rng, name: str, arm: str, pos) -> None:
        yaw = rng.uniform(-math.pi, math.pi)
        if not self.scene.grasp_in_air(arm, name, pos, orientations(yaw)):
            raise _Reject("grasp")

    def _build_stable_grasp(self, rng, _offsets):
        name = self._target(rng)
        if self.family == "handover":
            arm = goals.start_arm(self.backend)
            sign = 1.0 if arm == "left" else -1.0
            y = sign * rng.uniform(0.02, 0.35)
        else:
            y = rng.uniform(-0.40, 0.40)
            arm = side_arm(y)
        pos = (rng.uniform(0.18, 0.45), y, rng.uniform(0.10, 0.28))
        self._hold(rng, name, arm, pos)
        params = {"object": name, "arm": arm, "hold": [round(v, 4) for v in pos]}
        noun = goals.noun(self.family, self.backend)
        return (
            params,
            f"The {arm} gripper is already holding {noun}, lifted off the table.",
            (
                arm,
                name,
            ),
        )

    def _fill_bin(self, keep: str) -> None:
        """Bottles: every bottle but ``keep`` dropped into the bin and settled there."""
        sc, b = self.scene, self.backend
        g = goals.goal("bottles", sc, b, keep)
        others = [n for n in sc.names if n != keep]
        for i, n in enumerate(others):
            ring = 0.03 * np.array([math.cos(2.1 * i), math.sin(2.1 * i)])
            sc.move_object(n, (g.xy[0] + ring[0], g.xy[1] + ring[1], g.surface_z + 0.05 + 0.06 * i))
            sc.settle(0.4)
        sc.settle(0.6)
        inside = goals.bin_inside(sc, b)
        if len(inside) < len(others):
            raise _Reject("bin_fill")

    def _build_near_goal(self, rng, offsets):
        sc, b = self.scene, self.backend
        name = self._target(rng)
        if self.family == "bottles":
            self._fill_bin(name)
        g = goals.goal(self.family, sc, b, name)
        r = rng.uniform(*offsets)
        if g.outward is not None:
            direction = np.array(g.outward)
            along = rng.uniform(-0.05, 0.05)  # along the edge
            xy = np.array(g.xy) + np.array([-direction[1], direction[0]]) * along
            xy += direction * (r - _INSIDE_M)
        else:
            a = rng.uniform(-math.pi, math.pi)
            xy = np.array(g.xy) + max(g.radius - _INSIDE_M + r, 0.0) * np.array(
                [math.cos(a), math.sin(a)]
            )
        box = sc.box(name)
        half_h = (box.hi[2] - box.lo[2]) / 2.0
        clearance = rng.uniform(0.03, 0.08)
        if self.family == "handover":
            # The evaluator counts an object below 10 cm as set down, held or not.
            clearance = max(clearance, 0.11 - half_h)
        pos = (float(xy[0]), float(xy[1]), g.surface_z + clearance + half_h)
        arm = g.arm or side_arm(pos[1])
        self._hold(rng, name, arm, pos)
        params = {
            "object": name,
            "arm": arm,
            "offset_m": round(float(r), 4),
            "clearance_m": round(float(clearance), 4),
            "goal_xy": [round(v, 4) for v in g.xy],
        }
        noun = goals.noun(self.family, b)
        where = goals.goal_text(self.family, b)
        text = f"The {arm} gripper is already holding {noun} in the air, {where}."
        if self.family == "bottles" and len(sc.names) > 1:
            text += " The other bottles are already in the bin."
        return params, text, (arm, name)
