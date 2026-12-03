"""Bind rung scorers to ABC-Sim scenes: snapshots, seeded targets, instructions.

``install_rung(backend, spec, seed)`` reads the reset scene, picks the target(s)
from ``SeedSequence((seed, crc32(task)))``, writes the operator instruction and
replaces the backend's ``evaluate`` and ``instruction`` with the rung's, so
``AbcCodeEnv`` scores, terminates and logs the rung through its usual paths.
``rung_backend_factory`` is ``abc_backend_factory`` plus that install; pass it
as ``EnvConfig.backend_factory`` for rung tasks.

Targets are named by what the top view shows: an extreme position ("the bottle
farthest to the left"), an object's label where the scene names its objects
(clutter, relative, letter blocks, the handover object), a colour (lego). A
target must lie within top-down reach and clear of both home tool points;
a scene without such a target raises ``RungUnavailable`` (dataset screening
drops the seed). Everything here is runner side: object poses, contacts and
the scorer output never reach the model, only the instruction text.
"""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from .diagnostics import MujocoContactProbe
from .rungs import (
    ARMS,
    THRESHOLDS,
    ObjectBox,
    Region,
    RungPlan,
    RungScorer,
    RungState,
    choose,
    designators,
    half_designators,
    is_reachable_target,
)
from .tasks import TaskSpec

_DONE = "Call done() when you are finished."
_GRASP_POINT = "grasp point (the tool position, centred between the finger pads)"
_NO_MOVE = (
    "Do not push, knock or move any object; no object may end more than 3 cm from where it was."
)
_DIRECTION_PHRASE = {
    "behind": "behind",
    "front": "in front of",
    "left": "to the left of",
    "right": "to the right of",
}
#: put_relative's acceptance region (``abc_sim/task_eval/put_relative.py``): 0.06-0.30 m
#: along the direction from the reference, at most 0.08 m sideways.
_RELATIVE_ALONG_M = (0.06, 0.30)
_RELATIVE_LATERAL_M = 0.08


class RungUnavailable(ValueError):
    """The scene has no valid target for this rung (out of reach, ambiguous, or none)."""


class RungInstruction(str):
    """The rung's instruction; ``TaskSpec.render_instruction`` checks its ``rung``."""

    rung: str

    def __new__(cls, text: str, rung: str) -> RungInstruction:
        obj = super().__new__(cls, text)
        obj.rung = rung
        return obj

    def __getnewargs__(self) -> tuple[str, str]:
        # Pickle (a screening worker's result, a Ray payload) rebuilds through __new__, which needs the rung.
        return str(self), self.rung


@dataclass(frozen=True)
class _SceneKind:
    noun: str
    receptacle: str | None = None  # body name of the carry_to goal, if a receptacle
    receptacle_noun: str = ""


_SCENES: dict[str, _SceneKind] = {
    "handover": _SceneKind("object"),
    "bottle_placement": _SceneKind("bottle", "bin_container", "bin"),
    "bottle_throw": _SceneKind("bottle", "bin_container", "bin"),
    "grab_from_clutter": _SceneKind("object", "grab_clutter_target_box", "box"),
    "put_relative": _SceneKind("object"),
    "spell_cat": _SceneKind("letter block"),
    "sort_lego": _SceneKind("lego block"),
}
_LEGO_COLOURS = ("red", "yellow", "blue")


# --------------------------------------------------------------------------- #
# simulator snapshot
# --------------------------------------------------------------------------- #
def _subtree_geoms(m: Any, root: int) -> np.ndarray:
    bodies = {root}
    for b in range(root + 1, m.nbody):
        if int(m.body_parentid[b]) in bodies:
            bodies.add(b)
    return np.array([g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies], dtype=int)


_SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


def _corners_world(m: Any, d: Any, geoms: np.ndarray) -> np.ndarray:
    """Corners of every geom's local bounding box, world frame, shape (8 * n, 3)."""
    aabb = m.geom_aabb[geoms]  # (n, 6): centre and half sizes in the geom frame
    local = aabb[:, None, :3] + aabb[:, None, 3:] * _SIGNS[None]
    rot = d.geom_xmat[geoms].reshape(-1, 3, 3)
    world = np.einsum("nij,nkj->nki", rot, local) + d.geom_xpos[geoms][:, None, :]
    return world.reshape(-1, 3)


class SceneReader:
    """Reads ``RungState`` snapshots of one backend's scene (task objects matching a pattern)."""

    def __init__(self, backend: Any, object_joint_pattern: str) -> None:
        self.backend = backend
        m, d = backend.sim.model, backend.sim.data
        self.model, self.data = m, d
        self.probe = MujocoContactProbe(m, d, object_joint_pattern)
        self.geoms = {name: _subtree_geoms(m, body) for name, body in self.probe.objects.items()}
        self.origin = np.asarray(backend.world_to_W(np.zeros(3)), dtype=float)  # -W origin
        self.region_fn: Any = None

    def box(self, name: str) -> ObjectBox:
        c = _corners_world(self.model, self.data, self.geoms[name]) + self.origin
        return ObjectBox(tuple(map(float, c.min(axis=0))), tuple(map(float, c.max(axis=0))))

    def body_region(self, body: str, margin_m: float) -> Region:
        """Footprint of a body's subtree in its own frame, as an oriented W rectangle."""
        m, d = self.model, self.data
        bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body))
        if bid < 0:
            raise ValueError(f"Body {body!r} not found in model")
        corners = _corners_world(m, d, _subtree_geoms(m, bid))
        rot = d.xmat[bid].reshape(3, 3)
        local = (corners - d.xpos[bid]) @ rot
        lo, hi = local.min(axis=0), local.max(axis=0)
        mid_world = d.xpos[bid] + rot @ ((lo + hi) / 2.0) + self.origin
        half = np.maximum((hi - lo)[:2] / 2.0 - margin_m, 0.0)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        return Region((float(mid_world[0]), float(mid_world[1])), yaw, tuple(map(float, half)))

    def read(self) -> RungState:
        st = self.backend.get_state()
        tools = {a: tuple(map(float, getattr(st, a).pose.position)) for a in ARMS}
        sample = self.probe.sample(0.0, 0)
        return RungState(
            tools=tools,
            objects={n: self.box(n) for n in self.probe.names},
            touch={n: dict(s.touch) for n, s in sample.objects.items()},
            support={n: bool(s.support) for n, s in sample.objects.items()},
            region=None if self.region_fn is None else self.region_fn(self),
        )


def _on_table(box: ObjectBox) -> bool:
    c = box.center
    return -0.02 <= c[2] <= 0.30 and 0.0 <= c[0] <= 0.65 and abs(c[1]) <= 0.65


# --------------------------------------------------------------------------- #
# labels and regions per scene
# --------------------------------------------------------------------------- #
def _metadata(backend: Any) -> dict[str, Any]:
    rnd = backend.scene_config().get("randomization") or {}
    return rnd.get("metadata") or {}


def _labels(base: str, backend: Any, names: list[str]) -> dict[str, str] | None:
    if base == "handover":
        category = str(backend.scene_config().get("inhand_category", "object"))
        return {n: category.replace("_", " ") for n in names}
    if base in ("grab_from_clutter", "put_relative"):
        by_joint = {o["joint"]: str(o["label"]) for o in _metadata(backend).get("objects", [])}
        return {n: by_joint[n] for n in names} if all(n in by_joint for n in names) else None
    if base == "spell_cat":
        return {
            n: f"block with the letter {re.fullmatch(r'block_([A-Z])_jnt', n)[1]}" for n in names
        }
    return None


def _lego_colour(name: str) -> str:
    return name.split("_", 1)[0]


def _middle_band(_: SceneReader) -> Region:
    x0, x1 = THRESHOLDS.middle_band_x_m
    return Region(
        ((x0 + x1) / 2.0, 0.0), 0.0, ((x1 - x0) / 2.0, THRESHOLDS.middle_band_half_width_m)
    )


def _relative_region(ref: str, direction_xy: np.ndarray):
    d = direction_xy / np.linalg.norm(direction_xy)
    along = (_RELATIVE_ALONG_M[0] + _RELATIVE_ALONG_M[1]) / 2.0
    half = ((_RELATIVE_ALONG_M[1] - _RELATIVE_ALONG_M[0]) / 2.0, _RELATIVE_LATERAL_M)

    def region(reader: SceneReader) -> Region:
        c = reader.box(ref).center[:2] + along * d
        return Region((float(c[0]), float(c[1])), math.atan2(d[1], d[0]), half)

    return region


# --------------------------------------------------------------------------- #
# plan and instruction
# --------------------------------------------------------------------------- #
def _rng(spec: TaskSpec, seed: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence((int(seed), zlib.crc32(spec.name.encode())))
    )


def _pick_single(base, kind, reset, homes, labels, reader, rng) -> tuple[str, str]:
    centers = {n: b.center for n, b in reset.objects.items()}
    if base == "sort_lego":
        options = []
        for colour in _LEGO_COLOURS:
            group = {n: c for n, c in centers.items() if _lego_colour(n) == colour}
            options += designators(group, f"{colour} lego block")["spatial"]
        by_kind = {"spatial": options}
    else:
        receptacle = None
        if kind.receptacle:
            receptacle = (kind.receptacle_noun, reader.body_region(kind.receptacle, 0.0).center_xy)
        by_kind = designators(centers, kind.noun, labels=labels, receptacle=receptacle)
    valid = {
        k: [(n, p) for n, p in v if is_reachable_target(centers[n], homes)]
        for k, v in by_kind.items()
    }
    kinds = [k for k, v in valid.items() if v]
    if not kinds:
        raise RungUnavailable(f"No reachable, unambiguous target among {len(centers)} objects")
    picked = choose(valid[kinds[int(rng.integers(len(kinds)))]], rng)
    assert picked is not None
    return picked


def _pick_halves(kind, reset, homes, labels, rng) -> dict[str, tuple[str, str]]:
    centers = {n: b.center for n, b in reset.objects.items()}
    out = {}
    for side in ARMS:
        options = [
            (n, p)
            for n, p in half_designators(centers, kind.noun, side, labels=labels)
            if is_reachable_target(centers[n], homes)
        ]
        picked = choose(options, rng)
        if picked is None:
            raise RungUnavailable(f"No reachable, unambiguous target on the {side} half")
        out[side] = picked
    return out


def _instruction(rung: str, phrases: dict[str, str], region_text: str) -> str:
    t = phrases.get("any", "")
    if rung == "reach_above":
        body = (
            f"Move one gripper so that its {_GRASP_POINT} hovers 5 to 10 cm directly above "
            f"{t}, and leave it there. {_NO_MOVE} Success: at the end a grasp point is within "
            "3 cm of that hover spot."
        )
    elif rung == "reach":
        body = (
            f"Bring one gripper to {t}, open, as if about to grasp it: its {_GRASP_POINT} "
            "centred over the object, between half the object's height and 2 cm above its top. "
            f"{_NO_MOVE} Success: at the end a grasp point is within 3 cm of that spot."
        )
    elif rung == "reach_both":
        body = (
            f"Use both arms. Make the left gripper's {_GRASP_POINT} hover 5 to 10 cm directly "
            f"above {phrases['left']}, and the right gripper's grasp point hover 5 to 10 cm "
            f"directly above {phrases['right']}. {_NO_MOVE} Success: at the end each grasp point "
            "is within 3 cm of its hover spot."
        )
    elif rung == "touch":
        body = (
            f"Touch {t} with a finger of either gripper and leave the finger touching it. "
            f"{_NO_MOVE} Success: at the end a finger touches that object and nothing has moved."
        )
    elif rung == "grasp_lift":
        body = (
            f"Pick up {t} with one gripper and hold it in the air, at least 5 cm higher than "
            "where it lay. Do not put it down. Success: at the end that object is held by a "
            "gripper and lifted at least 5 cm, touching nothing else."
        )
    else:
        body = (
            f"Pick up {t} with one gripper and hold it in the air {region_text}. Do not let go "
            "of it. Success: at the end that object is held by a gripper, at least 5 cm higher "
            f"than where it lay, touching nothing else, with its centre {region_text}."
        )
    return f"{body} {_DONE}"


def plan_rung(spec: TaskSpec, backend: Any, seed: int) -> tuple[RungPlan, SceneReader, RungState]:
    """Targets, region and the reset snapshot for ``spec`` on a freshly reset backend."""
    if spec.rung is None or spec.base_task not in _SCENES:
        raise ValueError(f"Expected a rung task on one of {sorted(_SCENES)}, got {spec.name!r}")
    base, kind, rung = spec.base_task, _SCENES[spec.base_task], spec.rung
    moving = backend.scene_config().get("objects_moving_at_reset") or {}
    if moving:
        # Rungs charge for displaced objects, so the scene must be at rest when the
        # episode starts; otherwise objects rolling on their own cost the policy.
        raise RungUnavailable(f"Objects still moving after the reset settle: {moving}")
    reader = SceneReader(backend, spec.object_joint_pattern)
    full = reader.read()
    on_table = [n for n, b in full.objects.items() if _on_table(b)]
    if not on_table:
        raise RungUnavailable("No task object on the table")
    reset = RungState(
        tools=full.tools,
        objects={n: full.objects[n] for n in on_table},
        touch=full.touch,
        support=full.support,
    )
    homes = [full.tools[a][:2] for a in ARMS]
    labels = _labels(base, backend, on_table)
    rng = _rng(spec, seed)
    region_text = ""
    if rung == "reach_both":
        picked = _pick_halves(kind, reset, homes, labels, rng)
        plan = RungPlan(rung, {a: picked[a][0] for a in ARMS}, {a: picked[a][1] for a in ARMS})
        return plan, reader, reset
    if rung == "carry_to" and base == "put_relative":
        meta = _metadata(backend)
        target = f"{meta['mover_object']}_joint"
        ref = f"{meta['reference_object']}_joint"
        if target not in reset.objects or ref not in reset.objects:
            raise RungUnavailable("put_relative mover or reference is off the table")
        if not is_reachable_target(reset.objects[target].center, homes):
            raise RungUnavailable("put_relative mover is out of reach")
        picked = (target, f"the {meta['mover_label']}")
        region_text = f"{_DIRECTION_PHRASE[meta['direction']]} the {meta['reference_label']}"
        reader.region_fn = _relative_region(ref, np.asarray(meta["direction_offset_xy"], float))
        region_text += " (about one object width away from it, not off to the side)"
    else:
        picked = _pick_single(base, kind, reset, homes, labels, reader, rng)
    if rung == "carry_to" and base != "put_relative":
        if base == "handover":
            reader.region_fn = _middle_band
            region_text = (
                "over the middle of the table, between the two arms (within 5 cm of the "
                "line midway between the arm bases)"
            )
        else:
            body, noun = kind.receptacle, kind.receptacle_noun
            if base == "sort_lego":
                colour = _lego_colour(picked[0])
                body, noun = f"{colour}_lego_sorting_bin", f"{colour} bin"
            margin = THRESHOLDS.region_margin_m
            reader.region_fn = lambda r, body=body: r.body_region(body, margin)
            region_text = f"over the opening of the {noun}"
    plan = RungPlan(rung, {"any": picked[0]}, {"any": picked[1]}, region_text)
    reset = RungState(
        tools=reset.tools,
        objects=reset.objects,
        touch=reset.touch,
        support=reset.support,
        region=None if reader.region_fn is None else reader.region_fn(reader),
    )
    return plan, reader, reset


class InstalledRung:
    """A rung scorer bound to a backend; ``evaluate()`` has the native evaluator's shape."""

    def __init__(self, spec: TaskSpec, backend: Any, seed: int) -> None:
        self.spec = spec
        self.plan, self.reader, self.reset_state = plan_rung(spec, backend, seed)
        self.scorer = RungScorer(self.plan, self.reset_state)
        self.instruction = RungInstruction(
            _instruction(self.plan.rung, dict(self.plan.designators), self.plan.region_text),
            self.plan.rung,
        )
        self.native_instruction = str(backend.instruction)

    def evaluate(self) -> dict[str, Any]:
        """``reward`` = rung objective, ``success``, and the rung metrics (runner side)."""
        score = self.scorer.score(self.reader.read())
        return {
            "reward": float(score.objective),
            "success": bool(score.success),
            "rung": self.plan.rung,
            "family": self.spec.family,
            "rung_targets": dict(self.plan.targets),
            "rung_metrics": score.metrics,
        }

    def record(self) -> dict[str, Any]:
        """JSON record of the plan for traces and dataset rows."""
        return {
            "rung": self.plan.rung,
            "targets": dict(self.plan.targets),
            "designators": dict(self.plan.designators),
            "region_text": self.plan.region_text,
            "native_instruction": self.native_instruction,
            "thresholds": THRESHOLDS.to_dict(),
        }


def install_rung(backend: Any, spec: TaskSpec, seed: int) -> InstalledRung:
    """Replace ``backend.evaluate`` and ``backend.instruction`` with the rung's (instance attributes)."""
    installed = InstalledRung(spec, backend, seed)
    backend.evaluate = installed.evaluate
    backend.instruction = installed.instruction
    backend.rung = installed
    return installed


def rung_backend_factory(*, task: TaskSpec, seed: int, config: Any, limits: Any, options=None):
    """``abc_backend_factory`` plus ``install_rung`` for rung tasks; other tasks unchanged."""
    from .env import abc_backend_factory  # env imports tasks; keep this module importable alone

    backend = abc_backend_factory(
        task=task, seed=seed, config=config, limits=limits, options=options
    )
    if task.rung is not None:
        try:
            install_rung(backend, task, seed)
        except Exception:
            backend.close()
            raise
    return backend
