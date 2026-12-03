"""Rung objectives: short, verifiable sub-skills scored on the scenes of the catalogue tasks.

A rung is a prerequisite of the full task on the same scene, so a policy that
cannot yet do the full task still gets a gradient. The chain per family is

    reach_above -> reach -> touch -> grasp_lift -> carry_to -> full task

with ``reach_both`` (two arms, two targets) beside ``reach`` on multi-object
scenes. Every objective here is a pure function of a ``RungState`` snapshot
(tool points, object boxes, contacts, a goal region) and the reset snapshot, so
the scoring is tested on synthetic states; ``rung_scene`` reads the simulator
into those snapshots. Scores are runner-side only.

Scoring is measured on the settled final state (the env evaluates after its
0.5 s settle). Every threshold is in ``RungThresholds``:

reach_above  min over arms of the distance from the tool point to the vertical
             segment 5-10 cm above the target's top, at its centre. Success:
             within ``reach_tol_m``. Objective: 1 inside the tolerance, then the
             square of a linear ramp that reaches 0 at ``min(reach_falloff_m,
             reset distance)``, times the displacement factor. The square keeps
             fixed blind poses near typical spawn spots under 0.15 mean.
reach        as reach_above, segment from the target's mid height to 2 cm above
             its top (a pre-grasp pose).
reach_both   left tool to the left-half target, right tool to the right-half
             target, each at the reach_above segment; mean of the two terms,
             success when both are within tolerance.
touch        a finger (either pad subtree) of either arm touches the target.
             Objective: 1 when touching, else half the reach term; times the
             displacement factor. Success: touching and no object displaced.
grasp_lift   the target is held (both fingers of one arm, or an arm touching it
             while nothing else supports it) and its lowest point is
             ``lift_m`` above where it lay at reset, with no other support.
             Objective: 0 unless held; 0.5 + 0.5 * lift fraction when held.
carry_to     grasp_lift plus the target centre inside the goal region (bin or
             box footprint, the middle band, a spot beside a reference object).
             Objective: 0 unless held; 0.25 + 0.25 * lift fraction + 0.5 *
             region proximity (1 inside, 0 at ``region_falloff_m``).

Displacement factor: 1 while every task object stays within
``displace_tol_m`` (horizontal) of its reset position, falling linearly to 0
at ``displace_zero_m``. It applies to the reach and touch rungs, where moving
objects is never part of the skill.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

ARMS = ("left", "right")
RUNGS = ("reach_above", "reach", "reach_both", "touch", "grasp_lift", "carry_to")
_FINGER_PARTS = frozenset({"lf", "rf"})


@dataclass(frozen=True)
class RungThresholds:
    """Every rung threshold, metres; the README "Rungs" table mirrors these values."""

    reach_tol_m: float = 0.03
    reach_falloff_m: float = 0.10
    above_min_m: float = 0.05
    above_max_m: float = 0.10
    reach_over_top_m: float = 0.02
    displace_tol_m: float = 0.03
    displace_zero_m: float = 0.08
    lift_m: float = 0.05
    region_falloff_m: float = 0.25
    region_margin_m: float = 0.01
    # Target selection: top-down reach ends near W x = 0.45 (docs/abc_task_survey.md
    # section 6); targets under a home tool point would reward lowering the arm blind.
    target_x_range_m: tuple[float, float] = (0.10, 0.45)
    target_max_abs_y_m: float = 0.50
    home_clearance_m: float = 0.08
    designator_margin_m: float = 0.04
    half_margin_m: float = 0.03
    # The middle band of the handover family's carry_to: where the giver brings the object.
    middle_band_x_m: tuple[float, float] = (0.12, 0.45)
    middle_band_half_width_m: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


THRESHOLDS = RungThresholds()


@dataclass(frozen=True)
class ObjectBox:
    """Axis-aligned box of one object's geoms in the workspace frame W."""

    lo: tuple[float, float, float]
    hi: tuple[float, float, float]

    @property
    def center(self) -> np.ndarray:
        return (np.asarray(self.lo) + np.asarray(self.hi)) / 2.0


@dataclass(frozen=True)
class Region:
    """Oriented rectangle on the table (W xy): centre, yaw and half extents."""

    center_xy: tuple[float, float]
    yaw_rad: float
    half_xy: tuple[float, float]

    def _local(self, xy: Sequence[float]) -> np.ndarray:
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        d = np.asarray(xy[:2], dtype=float) - np.asarray(self.center_xy)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])

    def distance(self, xy: Sequence[float]) -> float:
        """Horizontal distance from ``xy`` to the rectangle; 0 inside."""
        excess = np.maximum(np.abs(self._local(xy)) - np.asarray(self.half_xy), 0.0)
        return float(np.linalg.norm(excess))

    def contains(self, xy: Sequence[float]) -> bool:
        return self.distance(xy) == 0.0


@dataclass(frozen=True)
class RungState:
    """What a rung objective reads: one snapshot of the scene, W frame."""

    tools: Mapping[str, tuple[float, float, float]]
    objects: Mapping[str, ObjectBox]
    #: object -> arm -> touching parts ("lf", "rf", "palm", "link"), as in diagnostics
    touch: Mapping[str, Mapping[str, frozenset[str]]] = field(default_factory=dict)
    #: object -> touches something that is not an arm (table, bin, other objects)
    support: Mapping[str, bool] = field(default_factory=dict)
    region: Region | None = None


@dataclass(frozen=True)
class RungPlan:
    """Targets of one episode: ``targets["any"]`` or ``targets["left"/"right"]``."""

    rung: str
    targets: Mapping[str, str]
    designators: Mapping[str, str]
    region_text: str = ""

    def __post_init__(self) -> None:
        if self.rung not in RUNGS:
            raise ValueError(f"Expected rung in {list(RUNGS)}, got {self.rung!r}")
        want = {"left", "right"} if self.rung == "reach_both" else {"any"}
        if set(self.targets) != want:
            raise ValueError(f"Rung {self.rung!r} needs targets {sorted(want)}, got {self.targets}")


@dataclass(frozen=True)
class RungScore:
    objective: float
    success: bool
    metrics: dict[str, Any]


def segment_distance(
    p: Sequence[float], center_xy: Sequence[float], z_lo: float, z_hi: float
) -> float:
    """Distance from ``p`` to the vertical segment at ``center_xy`` between heights z_lo..z_hi."""
    z = min(max(float(p[2]), z_lo), z_hi)
    return float(np.linalg.norm(np.asarray(p, dtype=float) - [center_xy[0], center_xy[1], z]))


def falloff(distance_m: float, tol_m: float, zero_m: float) -> float:
    """1 within ``tol_m``, linear to 0 at ``zero_m``."""
    if distance_m <= tol_m:
        return 1.0
    return float(np.clip(1.0 - (distance_m - tol_m) / max(zero_m - tol_m, 1e-9), 0.0, 1.0))


def displacement_m(state: RungState, reset: RungState) -> dict[str, float]:
    """Horizontal displacement of every object since reset."""
    out = {}
    for name, box in reset.objects.items():
        now = state.objects.get(name)
        if now is not None:
            out[name] = float(np.linalg.norm(now.center[:2] - box.center[:2]))
    return out


def reach_segment(
    rung: str, box: ObjectBox, th: RungThresholds = THRESHOLDS
) -> tuple[float, float]:
    """Heights (z_lo, z_hi) of the target segment of a reach rung."""
    top = box.hi[2]
    if rung in ("reach_above", "reach_both"):
        return top + th.above_min_m, top + th.above_max_m
    return (box.lo[2] + top) / 2.0, top + th.reach_over_top_m


def _tool_distance(state: RungState, rung: str, target: str, arms: Sequence[str], th) -> float:
    box = state.objects[target]
    z_lo, z_hi = reach_segment(rung, box, th)
    return min(segment_distance(state.tools[a], box.center[:2], z_lo, z_hi) for a in arms)


def holding_arms(state: RungState, target: str) -> tuple[str, ...]:
    """Arms holding ``target``: a pinch, or any contact while nothing else supports it."""
    touch = state.touch.get(target, {})
    airborne = not state.support.get(target, True)
    return tuple(
        a for a in ARMS if _FINGER_PARTS <= touch.get(a, frozenset()) or (airborne and touch.get(a))
    )


class RungScorer:
    """Score one rung for one episode against the reset snapshot.

    The reach falloff radius is the tool distance at the first scored state (the
    env scores the reset state first, after any home-pose perturbation), capped at
    ``reach_falloff_m``, so every reach term is 0 at reset.
    """

    def __init__(self, plan: RungPlan, reset: RungState, th: RungThresholds = THRESHOLDS) -> None:
        self.plan, self.reset, self.th = plan, reset, th
        for target in plan.targets.values():
            if target not in reset.objects:
                raise ValueError(f"Target {target!r} not among objects {sorted(reset.objects)}")
        self._radius_m: dict[str, float] = {}
        self._reset_distance_m: dict[str, float] = {}

    @property
    def _segment_rung(self) -> str:
        return "reach" if self.plan.rung in ("touch", "reach") else self.plan.rung

    def _reach_terms(self, state: RungState) -> tuple[dict[str, float], dict[str, float]]:
        dist, terms = {}, {}
        for key, target in self.plan.targets.items():
            arms = ARMS if key == "any" else (key,)
            d = _tool_distance(state, self._segment_rung, target, arms, self.th)
            if key not in self._radius_m:
                self._radius_m[key] = float(
                    np.clip(d, 2 * self.th.reach_tol_m, self.th.reach_falloff_m)
                )
                self._reset_distance_m[key] = d
            dist[key] = d
            terms[key] = falloff(d, self.th.reach_tol_m, self._radius_m[key]) ** 2
        return dist, terms

    def score(self, state: RungState) -> RungScore:
        th, rung = self.th, self.plan.rung
        disp = displacement_m(state, self.reset)
        max_disp = max(disp.values(), default=0.0)
        g = falloff(max_disp, th.displace_tol_m, th.displace_zero_m)
        metrics: dict[str, Any] = {"rung": rung, "max_displacement_m": round(max_disp, 4)}
        if rung in ("reach_above", "reach", "reach_both", "touch"):
            dist, terms = self._reach_terms(state)
            metrics["tool_distance_m"] = {k: round(v, 4) for k, v in dist.items()}
            metrics["reset_tool_distance_m"] = {
                k: round(v, 4) for k, v in self._reset_distance_m.items()
            }
            metrics["target_box_m"] = {
                k: [
                    [round(v, 4) for v in state.objects[n].lo],
                    [round(v, 4) for v in state.objects[n].hi],
                ]
                for k, n in self.plan.targets.items()
            }
            metrics["tools_m"] = {a: [round(float(v), 4) for v in state.tools[a]] for a in ARMS}
            within = all(d <= th.reach_tol_m for d in dist.values())
            reach = float(np.mean(list(terms.values())))
            if rung == "touch":
                target = self.plan.targets["any"]
                parts = state.touch.get(target, {})
                touching = any(_FINGER_PARTS & parts.get(a, frozenset()) for a in ARMS)
                metrics["finger_contact"] = touching
                objective = g * (1.0 if touching else 0.5 * reach)
                return RungScore(objective, touching and max_disp <= th.displace_tol_m, metrics)
            objective = g * reach
            return RungScore(objective, within and max_disp <= th.displace_tol_m, metrics)
        target = self.plan.targets["any"]
        held = holding_arms(state, target)
        airborne = not state.support.get(target, True)
        lift = float(state.objects[target].lo[2] - self.reset.objects[target].lo[2])
        lift_frac = float(np.clip(lift / th.lift_m, 0.0, 1.0))
        lifted = bool(held) and airborne and lift >= th.lift_m
        metrics.update({"held_by": list(held), "airborne": airborne, "lift_m": round(lift, 4)})
        if rung == "grasp_lift":
            objective = 0.5 + 0.5 * lift_frac if held else 0.0
            return RungScore(objective, lifted, metrics)
        if state.region is None:
            raise ValueError("carry_to needs a goal region in the state")
        region_d = state.region.distance(state.objects[target].center[:2])
        metrics["region_distance_m"] = round(region_d, 4)
        prox = falloff(region_d, 0.0, th.region_falloff_m)
        objective = 0.25 + 0.25 * lift_frac + 0.5 * prox if held else 0.0
        return RungScore(objective, lifted and region_d == 0.0, metrics)


# --------------------------------------------------------------------------- #
# target designators
# --------------------------------------------------------------------------- #
_SPATIAL = (
    ("farthest to the left", lambda c: c[1]),
    ("farthest to the right", lambda c: -c[1]),
    ("closest to the robot", lambda c: -c[0]),
    ("farthest from the robot", lambda c: c[0]),
)
_HALF_SPATIAL = (
    ("closest to the robot", lambda c: -c[0]),
    ("farthest from the robot", lambda c: c[0]),
    ("closest to the middle of the table", lambda c: -abs(c[1])),
    ("closest to the table's side edge", lambda c: abs(c[1])),
)


def is_reachable_target(
    center: Sequence[float], homes: Sequence[Sequence[float]], th=THRESHOLDS
) -> bool:
    """Inside top-down reach and clear of the home tool points (horizontal)."""
    x, y = float(center[0]), float(center[1])
    if not th.target_x_range_m[0] <= x <= th.target_x_range_m[1]:
        return False
    if abs(y) > th.target_max_abs_y_m:
        return False
    return all(math.hypot(x - h[0], y - h[1]) >= th.home_clearance_m for h in homes)


def _unique_best(scores: Mapping[str, float], margin: float) -> str | None:
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if len(ranked) == 1 or ranked[0][1] - ranked[1][1] >= margin:
        return ranked[0][0]
    return None


def designators(
    centers: Mapping[str, Sequence[float]],
    noun: str,
    *,
    labels: Mapping[str, str] | None = None,
    receptacle: tuple[str, Sequence[float]] | None = None,
    th: RungThresholds = THRESHOLDS,
) -> dict[str, list[tuple[str, str]]]:
    """Unambiguous names for objects, by kind: ``{"spatial"|"label": [(object, phrase)]}``.

    A spatial phrase names the extreme object along one direction and holds only
    when it leads the runner-up by ``designator_margin_m``. A label names an object
    whose label is unique in the scene.
    """
    out: dict[str, list[tuple[str, str]]] = {"spatial": [], "label": []}
    if not centers:
        return out
    rules = list(_SPATIAL) if len(centers) > 1 else []  # a lone object is named by its label
    if receptacle is not None and rules:
        rname, rxy = receptacle
        rules.append(
            (f"closest to the {rname}", lambda c: -math.hypot(c[0] - rxy[0], c[1] - rxy[1]))
        )
    for phrase, key in rules:
        best = _unique_best({n: key(c) for n, c in centers.items()}, th.designator_margin_m)
        if best is not None:
            out["spatial"].append((best, f"the {noun} {phrase}"))
    if labels:
        counts: dict[str, int] = {}
        for n in centers:
            counts[labels[n]] = counts.get(labels[n], 0) + 1
        out["label"] = [(n, f"the {labels[n]}") for n in centers if counts[labels[n]] == 1]
    return out


def half_designators(
    centers: Mapping[str, Sequence[float]],
    noun: str,
    side: str,
    *,
    labels: Mapping[str, str] | None = None,
    th: RungThresholds = THRESHOLDS,
) -> list[tuple[str, str]]:
    """Names for objects on one half of the table (``side`` = left: W y > 0)."""
    sign = 1.0 if side == "left" else -1.0
    half = {n: c for n, c in centers.items() if sign * c[1] >= th.half_margin_m}
    out = []
    for phrase, key in _HALF_SPATIAL:
        best = (
            _unique_best({n: key(c) for n, c in half.items()}, th.designator_margin_m)
            if half
            else None
        )
        if best is not None:
            out.append((best, f"the {noun} on the {side} half of the table {phrase}"))
    if labels:
        all_counts: dict[str, int] = {}
        for n in centers:
            all_counts[labels[n]] = all_counts.get(labels[n], 0) + 1
        out += [(n, f"the {labels[n]}") for n in half if all_counts[labels[n]] == 1]
    return out


def choose(options: Sequence[tuple[str, str]], rng: np.random.Generator) -> tuple[str, str] | None:
    """One (object, phrase) uniformly, or None."""
    if not options:
        return None
    return options[int(rng.integers(len(options)))]
