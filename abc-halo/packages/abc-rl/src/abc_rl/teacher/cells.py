"""Cell text the teacher writes, in several styles a student could plausibly write.

A ``Style`` fixes, per episode, the names, whether motion goes through helper
functions, how the image map is fitted (differences to the last sighting, or one
affine least-squares fit over every sighting), whether the map is refitted as
sightings accumulate, and how a move names its arm. Readings enter a cell only
through ``Readings.slot``: the cell text holds a placeholder that is filled with
the reading's literal at the end, and its character span is recorded so the
causal check can swap it for another plausible reading.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .interface import Interface

_NAME_SETS: dict[str, tuple[str, ...]] = {
    "log": ("log", "seen_at", "track", "sightings", "poses"),
    "pix": ("pix", "px_of", "readings", "img_pts", "uv"),
    "target": ("target_px", "object_px", "obj_px", "tgt_uv", "target_uv"),
    "height": ("obj_h", "top_z", "height_est", "h_obj", "obj_top"),
    "jac": ("J", "jac", "M", "A_img"),
    "where": ("where", "tool", "pos_now", "here"),
    "go": ("go", "move_to", "goto", "step_to"),
    "snap": ("snap", "look_and_log", "sight", "record_view"),
    "under": ("xy_under", "to_table", "locate", "image_to_xy"),
    "hover": ("hover", "hover_z", "z_hover", "above"),
}
#: What a check cell prints on each branch; the teacher reads it back from the feedback.
CLOSE_MARK = "close enough"
CORRECT_MARK = "correcting"
UNSEEN_MARK = "gripper marker not seen; up 3 cm and look again"
#: What a kinematics cell's ``go`` prints when it moved to the nearest reachable point instead.
NEAREST_MARK = "going to the nearest reachable point"
#: Farthest a ``go`` target may be from the planner's nearest reachable point and still be
#: replaced by it: half the 3 cm success radius, so the substitution alone never fails a rung.
NEAREST_MAX_M = 0.015
#: Show the acting arm's wrist camera (before the automatic top view).
WRIST_SHOW = "show(robot.look(ARM + '_wrist'), 'wrist')"
_PLACEHOLDER = re.compile(r"⟦(\d+)⟧")


@dataclass(frozen=True)
class Style:
    """Per-episode code style; ``to_dict`` goes into the episode's teacher record."""

    names: dict[str, str]
    helpers: bool
    estimator: str  # "diff" | "affine"
    refit: bool
    dyn_kwargs: bool
    comments: bool

    @staticmethod
    def sample(rng: np.random.Generator) -> Style:
        names = {k: str(rng.choice(v)) for k, v in _NAME_SETS.items()}
        return Style(
            names=names,
            helpers=bool(rng.random() < 0.6),
            estimator=str(rng.choice(["diff", "affine"], p=[0.6, 0.4])),
            refit=bool(rng.random() < 0.4),
            dyn_kwargs=bool(rng.random() < 0.5),
            comments=bool(rng.random() < 0.6),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Reading:
    """One number a student reads off an image, and what was really there."""

    name: str
    kind: str  # "object" | "gripper" | "height"
    value: tuple[float, ...]
    truth: tuple[float, ...]
    literal: str = ""
    span: tuple[int, int] = (0, 0)


@dataclass
class Readings:
    """Readings placed into one cell; ``fill`` resolves placeholders and records spans."""

    items: list[Reading] = field(default_factory=list)

    def slot(self, reading: Reading) -> str:
        if isinstance(reading.value, tuple) and len(reading.value) == 2:
            reading.literal = f"({int(reading.value[0])}, {int(reading.value[1])})"
        elif reading.kind == "angle":
            reading.literal = f"{int(round(reading.value[0]))}"
        else:
            reading.literal = f"{float(reading.value[0]):.3f}"
        self.items.append(reading)
        return f"⟦{len(self.items) - 1}⟧"

    def fill(self, text: str) -> str:
        out, pos = [], 0
        for m in _PLACEHOLDER.finditer(text):
            out.append(text[pos : m.start()])
            item = self.items[int(m.group(1))]
            start = sum(len(s) for s in out)
            out.append(item.literal)
            item.span = (start, start + len(item.literal))
            pos = m.end()
        out.append(text[pos:])
        return "".join(out)


def fmt(v: float) -> str:
    """A constant the teacher chose, on a 5 mm grid, as a student would type it."""
    return f"{round(float(v) * 200) / 200:.3f}".rstrip("0").rstrip(".") or "0"


def _yaw(v: float) -> str:
    if abs(v - math.pi / 2) < 1e-9:
        return "math.pi / 2"
    return fmt(v)


def _plus(base: str, v: float) -> str:
    if abs(v) < 1e-9:
        return base
    return f"{base} + {fmt(v)}" if v > 0 else f"{base} - {fmt(-v)}"


def _offset(var: str, step: tuple[float, float, float]) -> str:
    return "(" + ", ".join(_plus(f"{var}[{i}]", v) for i, v in enumerate(step)) + ")"


class CellWriter:
    """Renders phase cells in one ``Style`` for one ``Interface``."""

    def __init__(self, style: Style, interface: Interface, arm: str) -> None:
        self.s = style
        self.i = interface
        self.arm = arm
        self.n = style.names

    # ------------------------------------------------------------------ pieces
    def move(self, p: str, *, grip: str | None = None) -> str:
        """One motion of the episode's arm to position expression ``p`` (through ``go``)."""
        extra = f", grip={grip}" if grip is not None else ""
        return f"{self.n['go']}({p}{extra})"

    def _where(self) -> str:
        return (
            f"{self.n['where']}()"
            if self.s.helpers
            else "tuple(float(v) for v in getattr(robot.state(), ARM).pose.position)"
        )

    def _log_view(self, label: str | None) -> list[str]:
        """Log the tool pose of an image: one shown now (``label``) or the automatic view after
        the cell. With markers the cell also measures the gripper in that image."""
        n, log = self.n, self.n["log"]
        if self.s.helpers:
            if self.i.gripper_by == "marker" or label is not None:
                return [f"{n['snap']}({label!r})" if label is not None else f"{n['snap']}()"]
            return [f"{log}.append({self._where()})"]
        if self.i.gripper_by != "marker":
            if label is None:
                return [f"{log}.append({self._where()})"]
            return [f"{log}.append({self._where()})", f"show(robot.look('top'), {label!r})"]
        lines = [
            "img = robot.look('top')",
            f"{log}.append({self._where()})",
            "m = marker_position(img, ARM)",
            "if m is not None:",
            f"    {n['pix']}[len({log}) - 1] = m",
        ]
        if label is not None:
            lines.append(f"show(img, {label!r})")
        return lines

    def _print_log(self) -> str:
        log = self.n["log"]
        return f"print('{log}:', [tuple(round(v, 4) for v in p) for p in {log}])"

    def _helpers(self, yaw: float) -> list[str]:
        n = self.n
        lines = [
            f"ARM = {self.arm!r}",
            f"YAW = {'None' if self.i.position_only_moves and yaw == 0 else _yaw(yaw)}",
            f"{n['log']} = []",
            f"{n['pix']} = {{}}",
        ]
        lines += self._go_def()
        if self.s.helpers:
            lines += [
                f"def {n['where']}():",
                "    return tuple(float(v) for v in getattr(robot.state(), ARM).pose.position)",
            ]
            if self.i.gripper_by == "marker":
                lines += [
                    f"def {n['snap']}(label=None):",
                    "    img = robot.look('top')",
                    f"    {n['log']}.append({n['where']}())",
                    "    m = marker_position(img, ARM)  # painted fingertips, 0-1000 image coordinates",
                    "    if m is not None:",
                    f"        {n['pix']}[len({n['log']}) - 1] = m",
                    "    if label is not None:",
                    "        show(img, label)",
                ]
            else:
                lines += [
                    f"def {n['snap']}(label):",
                    f"    {n['log']}.append({n['where']}())",
                    "    show(robot.look('top'), label)",
                ]
        return lines

    def _go_def(self) -> list[str]:
        """``go(p, grip=None)``: the first orientation that reaches ``p`` (straight down, the
        same turned half a turn, then tilted toward +x as the SDK's unreachable message advises)."""
        go = self.n["go"]
        # Atomic calls only: a one-arm move, and the gripper as its own one-arm call.
        grip = [
            "    if grip is not None:",
            "        robot.gripper(**{ARM: grip})",
        ]
        if self.i.kinematics:
            return [
                f"def {go}(p, grip=None):",
                *grip,
                "    p = tuple(float(v) for v in p)",
                "    if YAW is not None and robot.ik(ARM, p, top_down(YAW)):  # plans only",
                "        return robot.move(**{ARM: Pose(p, top_down(YAW))})",
                "    sol = robot.ik(ARM, p)  # plans only: nothing moves",
                "    near = sol.nearest_reachable_position",
                f"    if not sol and near is not None and math.dist(near, p) <= {NEAREST_MAX_M}:",
                "        # the boundary point itself may not plan: back off toward the gripper",
                "        here = getattr(robot.state(), ARM).pose.position",
                "        back = np.subtract(here, near) / max(math.dist(here, near), 1e-6)",
                "        for k in (0.0, 0.005, 0.01):",
                "            q = tuple(float(v) for v in np.add(near, k * back))",
                "            if robot.ik(ARM, q):",
                "                print(f'{tuple(round(v, 3) for v in p)} is out of reach ({sol.reason}); "
                f"{NEAREST_MARK} '",
                "                      f'{tuple(round(v, 3) for v in q)}, {math.dist(q, p) * 100:.1f} cm away')",
                "                p = q",
                "                break",
                "    return robot.move(**{ARM: p})",
            ]
        if self.i.position_only_moves:
            return [
                f"def {go}(p, grip=None):",
                *grip,
                "    if YAW is not None:  # a chosen finger direction, if the arm can hold it there",
                "        try:",
                "            return robot.move(**{ARM: Pose(tuple(p), top_down(YAW))})",
                "        except UnreachableError:",
                "            pass",
                "    return robot.move(**{ARM: tuple(p)})",
            ]
        orients = [
            "def orients():",
            "    return [top_down(YAW), top_down(YAW + math.pi),",
            "            quat_from_axes(approach=(0.5, 0, -0.87), closing=(0, 1, 0)),",
            "            quat_from_axes(approach=(0.71, 0, -0.71), closing=(0, 1, 0))]",
        ]
        if self.s.dyn_kwargs:
            body = [
                f"def {go}(p, grip=None):",
                *grip,
                "    last = None",
                "    for q in orients():",
                "        try:",
                "            return robot.move(**{ARM: Pose(tuple(p), q)})",
                "        except UnreachableError as e:",
                "            last = e",
                "    raise last",
            ]
        else:
            body = [
                f"def {go}(p, grip=None):",
                *grip,
                "    qs = orients()",
                "    for i, q in enumerate(qs):",
                "        try:",
                "            return robot.move(**{ARM: Pose(tuple(p), q)})",
                "        except UnreachableError:",
                "            if i == len(qs) - 1:",
                "                raise",
            ]
        return orients + body

    def _fit_lines(self, upto: str) -> list[str]:
        n = self.n
        lines = [
            f"X = np.array([{n['log']}[i] for i in sorted({n['pix']}) if i < {upto}], dtype=float)",
            f"U = np.array([{n['pix']}[i] for i in sorted({n['pix']}) if i < {upto}], dtype=float)",
        ]
        if self.s.estimator == "diff":
            lines.append(
                f"{n['jac']} = np.linalg.lstsq(X[:-1] - X[-1], U[:-1] - U[-1], rcond=None)[0].T"
            )
        else:
            lines.append(
                f"{n['jac']} = np.linalg.lstsq(np.c_[X, np.ones(len(X))], U, rcond=None)[0].T[:, :3]"
            )
        return lines

    def _under_def(self) -> list[str]:
        n = self.n
        return [
            f"def {n['under']}(px, z, ref_p, ref_px):",
            f"    d = np.asarray(px, float) - np.asarray(ref_px, float) - {n['jac']}[:, 2] * (z - ref_p[2])",
            f"    return np.asarray(ref_p[:2], float) + np.linalg.solve({n['jac']}[:, :2], d)",
        ]

    # ------------------------------------------------------------------ phases
    def probe_first(
        self,
        r: Readings,
        target: Reading,
        to_h: tuple[float, float, float],
        step: tuple[float, float, float],
        yaw: float,
    ) -> str:
        """Lower the gripper to working height (sighting 0, shown), then one probe step (sighting 1)."""
        n = self.n
        lines = []
        if self.s.comments:
            lines.append("# Measure how the image moves when the gripper moves by known steps.")
        lines += self._helpers(yaw)
        lines.append(f"{n['target']} = {r.slot(target)}")
        lines.append(f"s = {self._where()}")
        dx, dy, z = to_h
        lines.append(self.move(f"({_plus('s[0]', dx)}, {_plus('s[1]', dy)}, {fmt(z)})", grip="1.0"))
        lines += self._log_view("A")
        lines.append(f"p = {n['log']}[-1]")
        lines.append(self.move(_offset("p", step)))
        lines += self._log_view(None)
        lines.append(self._print_log())
        return r.fill("\n".join(lines)) + "\n"

    def probe_fast(
        self,
        r: Readings,
        target: Reading,
        home: Reading | None,
        to_h: tuple[float, float, float],
        steps: list[tuple[float, float, float]],
    ) -> str:
        """One probe cell: the home pose (seen in the first image) is sighting 0; lower to
        working height (image A, 1), step (image B, 2), step again (automatic view, 3)."""
        n = self.n
        lines = []
        if self.s.comments:
            lines.append(
                "# Probe: log the pose of every image, then fit the map from them next turn."
            )
        lines += self._helpers(0.0)
        lines.append(f"{n['target']} = {r.slot(target)}")
        lines += self._log_view(None)
        if home is not None:
            lines.append(
                f"{n['pix']}[0] = {r.slot(home)}  # gripper in the first image, at its start pose"
            )
        lines.append(f"s = {n['log']}[0]")
        dx, dy, z = to_h
        lines.append(self.move(f"({_plus('s[0]', dx)}, {_plus('s[1]', dy)}, {fmt(z)})", grip="1.0"))
        lines += self._log_view("A")
        lines.append(f"p = {n['log']}[-1]")
        lines.append(self.move(_offset("p", steps[0])))
        lines += self._log_view("B")
        lines.append(f"p = {n['log']}[-1]")
        lines.append(self.move(_offset("p", steps[1])))
        lines += self._log_view(None)
        lines.append(self._print_log())
        return r.fill("\n".join(lines)) + "\n"

    def probe_second(
        self,
        r: Readings,
        g0: Reading,
        g1: Reading,
        step_a: tuple[float, float, float],
        step_b: tuple[float, float, float],
    ) -> str:
        """State sightings 0 and 1, then two more probe steps (sightings 2 shown, 3 auto)."""
        n = self.n
        lines = []
        if self.s.comments:
            lines.append("# Readings of the gripper in image A and in the latest top view.")
        lines += [f"{n['pix']}[0] = {r.slot(g0)}", f"{n['pix']}[1] = {r.slot(g1)}"]
        lines.append(f"p = {n['log']}[-1]")
        lines.append(self.move(_offset("p", step_a)))
        lines += self._log_view("B")
        lines.append(f"p = {n['log']}[-1]")
        lines.append(self.move(_offset("p", step_b)))
        lines += self._log_view(None)
        lines.append(self._print_log())
        return r.fill("\n".join(lines)) + "\n"

    def go_hover(
        self,
        r: Readings,
        grips: dict[int, Reading],
        height: Reading,
        target: Reading | None,
        above_m: float,
        yaw: float | None,
        angle: Reading | None = None,
        first_gain: float = 1.0,
    ) -> str:
        """Fit the map from sightings 0-3, go above the target at ``height + above_m``.

        ``angle``: the target's long axis read in the image; the cell turns it into a
        workspace direction with the map and closes the fingers across it.
        ``first_gain`` < 1: go only part of the way first, then look.
        """
        n = self.n
        lines = []
        if self.s.comments:
            lines.append("# Fit the image map from the four sightings, then go above the target.")
        lines += [f"{n['pix']}[{i}] = {r.slot(g)}" for i, g in sorted(grips.items())]
        if target is not None:
            lines.append(
                f"{n['target']} = tuple((np.asarray({n['target']}, float) + {r.slot(target)}) / 2)"
                "  # mean of two looks"
            )
        lines.append(f"{n['height']} = {r.slot(height)}")
        lines += self._fit_lines(upto="4")
        lines += self._under_def()
        lines.append(f"print('map (image units per m):', np.round({n['jac']}, 1).tolist())")
        lines.append(
            f"gx, gy = {n['under']}({n['target']}, {n['height']}, {n['log']}[3], {n['pix']}[3])"
        )
        lines.append(f"{n['hover']} = {n['height']} + {fmt(above_m)}")
        lines.append(
            f"print('goal above the target:', round(gx, 3), round(gy, 3), round({n['hover']}, 3))"
        )
        if first_gain < 1.0:
            p = f"{n['log']}[3]"
            lines.append(
                f"gx, gy = {p}[0] + {fmt(first_gain)} * (gx - {p}[0]), {p}[1] + {fmt(first_gain)} * (gy - {p}[1])"
                "  # most of the way first, then look"
            )
        if angle is not None:
            lines += [
                f"axis_deg = {r.slot(angle)}  # long axis in the image, degrees from horizontal, counter-clockwise",
                "a = math.radians(axis_deg)",
                "im = robot.look('top')  # its size turns a pixel direction into 0-1000 units",
                f"d = np.linalg.solve({n['jac']}[:, :2], [math.cos(a) * 1000 / im.width, -math.sin(a) * 1000 / im.height])",
                "YAW = (math.atan2(d[1], d[0]) + math.pi / 2) % math.pi - math.pi / 2  # fingers close across the long axis",
            ]
        elif yaw is not None:
            lines.append(f"YAW = {_yaw(yaw)}")
        lines += self._guarded(self.move(f"(gx, gy, {n['hover']})"))
        lines += self._log_view(None)
        lines.append(self._print_log())
        return r.fill("\n".join(lines)) + "\n"

    def _guarded(self, motion: str) -> list[str]:
        return [
            "try:",
            f"    {motion}",
            "except UnreachableError as e:",
            "    print('cannot reach:', e)",
        ]

    def check(
        self,
        r: Readings,
        idx: int,
        g: Reading | None,
        target: Reading | None,
        tol_m: float,
        on_close: str,
        z_expr: str,
        gain: float,
        refit: bool,
        rel: Reading | None = None,
        average_target: bool = False,
        absolute: tuple[Reading, Reading | None] | None = None,
        view: str = "top",
        target_var: str | None = None,
        height_var: str | None = None,
        kept: str = "hidden",
        clear_z: str | None = None,
    ) -> str:
        """State the latest sighting (absolute, or the target's offset from the gripper),
        compute the remaining error, then correct or finish."""
        n = self.n
        lines = []
        if self.s.comments:
            lines.append("# Where is the target relative to the gripper in the latest view?")
        body = []
        if absolute is not None:
            # Both positions read from this image; the offset is their difference, computed,
            # and the map is refitted from every (pose, reading) pair logged so far.
            g_abs, t_abs = absolute
            tv, hv = target_var or n["target"], height_var or n["height"]
            body.append(f"{n['pix']}[{idx}] = {r.slot(g_abs)}  # gripper in this view")
            if t_abs is None and kept == "carried":
                body.append(f"# {tv} is carried from the earlier clear view: it has not moved")
            elif t_abs is None:
                body.append(f"# {tv} is kept from the earlier view: the gripper now hides it")
            else:
                body.append(f"{tv} = {r.slot(t_abs)}  # target in this view")
            body += self._fit_lines(upto=f"{idx + 1}")
            body.append(f"rel = np.subtract({tv}, {n['pix']}[{idx}])  # offset by subtraction")
            body.append("print('offset (target - gripper):', rel.tolist())")
            body.append(f"d = rel - {n['jac']}[:, 2] * ({hv} - {n['log']}[{idx}][2])")
            body.append(f"err = np.linalg.solve({n['jac']}[:, :2], d)")
        elif rel is not None:
            body.append(f"rel = {r.slot(rel)}  # target minus gripper tip, latest view")
            body.append(
                f"d = np.asarray(rel, float) - {n['jac']}[:, 2] * ({n['height']} - {n['log']}[{idx}][2])"
            )
            body.append(f"err = np.linalg.solve({n['jac']}[:, :2], d)")
        else:
            if g is not None:
                body.append(f"{n['pix']}[{idx}] = {r.slot(g)}")
            if target is not None and average_target:
                body.append(
                    f"{n['target']} = tuple((np.asarray({n['target']}, float) + {r.slot(target)}) / 2)"
                )
            elif target is not None:
                body.append(f"{n['target']} = {r.slot(target)}")
            if refit:
                body += self._fit_lines(upto=f"{idx + 1}")
            body.append(
                f"gx, gy = {n['under']}({n['target']}, {n['height']}, {n['log']}[{idx}], {n['pix']}[{idx}])"
            )
            body.append(f"err = np.array([gx, gy]) - np.asarray({n['log']}[{idx}][:2])")
        body.append("print(f'error {np.hypot(*err) * 100:.1f} cm', np.round(err, 3).tolist())")
        body.append(f"if np.hypot(*err) < {fmt(tol_m)}:")
        body.append(f"    print({CLOSE_MARK!r})")
        body += ["    " + s for s in on_close.splitlines()]
        body.append("else:")
        body.append(f"    print({CORRECT_MARK!r})")
        p = f"{n['log']}[{idx}]"
        goal_xy = f"{p}[0] + {fmt(gain)} * err[0], {p}[1] + {fmt(gain)} * err[1]"
        if clear_z is not None:
            # At the object's height a sideways step would push it: up, over, back down.
            for target in (f"({p}[0], {p}[1], {clear_z})", f"({goal_xy}, {clear_z})"):
                body += ["    " + s for s in self._guarded(self.move(target))]
        step = self.move(f"({goal_xy}, {z_expr})")
        body += ["    " + s for s in self._guarded(step)]
        body += ["    " + s for s in self._log_view(None)]
        body += ["    " + s for s in self.extra_view(view)]
        if self.i.gripper_by == "marker" and rel is None and g is None:
            lines.append(f"if {idx} not in {n['pix']}:")
            lines.append(f"    print({UNSEEN_MARK!r})")
            up = self.move(f"({p}[0], {p}[1], {p}[2] + 0.03)")
            lines += ["    " + s for s in self._guarded(up)]
            lines += ["    " + s for s in self._log_view(None)]
            lines.append("else:")
            lines += ["    " + s for s in body]
        else:
            lines += body
        lines.append(self._print_log())
        return r.fill("\n".join(lines)) + "\n"

    def extra_view(self, view: str) -> list[str]:
        """A second image for the next check (shown before the automatic top view)."""
        if view == "top":
            return []
        if view == "wrist":
            return [WRIST_SHOW]
        if view == "crop":
            t = self.n["target"]
            return [
                "img = robot.look('top').rgb",
                f"cx, cy = int({t}[0] * img.shape[1] / 1000), int({t}[1] * img.shape[0] / 1000)",
                "show(img[max(0, cy - 60):cy + 60, max(0, cx - 80):cx + 80], 'crop around the target')",
            ]
        raise ValueError(f"Expected check view in ['top', 'wrist', 'crop'], got {view!r}")

    def descend_block(self, z_expr: str, *, then_close: bool, lift_m: float | None = None) -> str:
        """Body for ``on_close`` (``err`` is in scope): go to ``z_expr`` at the corrected xy (and
        close, and lift by ``lift_m``)."""
        n = self.n
        # Within tolerance is not zero: take the remaining small error out on the way down.
        lines = [f"p = {n['log']}[-1]"]
        lines += self._guarded(self.move(f"(p[0] + err[0], p[1] + err[1], {z_expr})"))
        if then_close:
            lines.append("robot.gripper(**{ARM: 0.0})")
        if then_close and lift_m:
            lines += self._guarded(
                self.move(f"(p[0] + err[0], p[1] + err[1], {z_expr} + {fmt(lift_m)})")
            )
            lines.append(
                "print('finger gap after lifting (mm):', round(getattr(robot.state(), ARM).gripper_width_m * 1000, 1))"
            )
        lines += self._log_view(None)
        return "\n".join(lines)

    def close_here(self, lift_m: float | None) -> str:
        """The grasp lined up (wrist check): close where the gripper is, lift, and look again."""
        lines = []
        if self.s.comments:
            lines.append("# Lined up in the wrist view: close here.")
        lines.append("robot.gripper(**{ARM: 0.0})")
        if lift_m:
            lines.append(f"p = {self._where()}")
            lines += self._guarded(self.move(f"(p[0], p[1], p[2] + {fmt(lift_m)})"))
        lines.append(
            "print('finger gap (mm):', round(getattr(robot.state(), ARM).gripper_width_m * 1000, 1))"
        )
        lines.append(WRIST_SHOW)
        lines += self._log_view(None)
        lines.append(self._print_log())
        return "\n".join(lines) + "\n"

    def wrist_probe(self, step_m: float) -> str:
        """Two known lateral moves at this height, a wrist frame after each, for the wrist map.
        ``wpose`` keeps the tool position of each wrist frame (the one already shown first)."""
        lines = []
        if self.s.comments:
            lines.append("# Two known moves, a wrist frame after each: the wrist image map.")
        lines.append(f"wpose = [{self._where()}]  # where the last wrist frame was taken")
        for k, (dx, dy) in enumerate(((step_m, 0.0), (0.0, step_m)), start=1):
            lines.append("p = wpose[-1]")
            lines += self._guarded(self.move(f"(p[0] + {fmt(dx)}, p[1] + {fmt(dy)}, p[2])"))
            lines.append(f"show(robot.look(ARM + '_wrist'), 'wrist {k}')")
            lines.append(f"wpose.append({self._where()})")
        lines.append("print('wrist frame poses:', [tuple(round(v, 4) for v in q) for q in wpose])")
        lines += self._log_view(None)
        lines.append(self._print_log())
        return "\n".join(lines) + "\n"

    def wrist_shift(self, r: Readings, frames: list[Reading], mid: Reading, max_m: float) -> str:
        """Fit the wrist map from the probe and shift so the object sits between the fingers."""
        lines = []
        if self.s.comments:
            lines.append(
                "# The object in the three wrist frames, and the middle between the fingertips."
            )
        lines.append(
            "wpx = [" + ", ".join(r.slot(f) for f in frames) + "]  # object, wrist frames 0-2"
        )
        lines.append(f"mid = {r.slot(mid)}  # midway between the fingertips, last wrist frame")
        lines += [
            "D = np.array([np.subtract(wpose[1][:2], wpose[0][:2]), np.subtract(wpose[2][:2], wpose[1][:2])]).T",
            "U = np.array([np.subtract(wpx[1], wpx[0]), np.subtract(wpx[2], wpx[1])]).T",
            "Jw = U @ np.linalg.inv(D)  # wrist image units per metre of tool motion",
            "s = np.linalg.solve(Jw, np.subtract(mid, wpx[2]))",
            f"s = s * min(1.0, {fmt(max_m)} / max(np.hypot(*s), 1e-9))  # never more than {max_m * 100:.0f} cm",
            "print('wrist map:', np.round(Jw, 1).tolist(), 'shift (m):', np.round(s, 3).tolist())",
            f"p = {self._where()}",
        ]
        lines += self._guarded(self.move("(p[0] + s[0], p[1] + s[1], p[2])"))
        lines.append(WRIST_SHOW)
        lines += self._log_view(None)
        lines.append(self._print_log())
        return r.fill("\n".join(lines)) + "\n"

    def open_and_look(self) -> str:
        """An empty close: open where the gripper is and show a fresh wrist frame."""
        lines = ["robot.gripper(**{ARM: 1.0})", WRIST_SHOW]
        lines += self._log_view(None)
        lines.append(self._print_log())
        return "\n".join(lines) + "\n"

    def rise_and_look(self, z_expr: str) -> str:
        """Not lined up in the wrist view: back up to the check height for a top-view correction."""
        lines = [f"p = {self._where()}"]
        lines += self._guarded(self.move(f"(p[0], p[1], {z_expr})"))
        lines += self._log_view(None)
        lines.append(self._print_log())
        return "\n".join(lines) + "\n"

    def lower_and_look(self, z_expr: str) -> str:
        """Body for a full task's close branch (``err`` in scope): set the object down to just
        above its resting height and show the wrist view before releasing."""
        n = self.n
        lines = [f"p = {n['log']}[-1]"]
        lines += self._guarded(self.move(f"(p[0] + err[0], p[1] + err[1], {z_expr})"))
        lines.append(WRIST_SHOW)
        lines += self._log_view(None)
        return "\n".join(lines)

    def release_here(self, up_expr: str) -> str:
        """Release where the object is, rise, and show the wrist and top views."""
        lines = ["robot.gripper(**{ARM: 1.0})", f"p = {self._where()}"]
        lines += self._guarded(self.move(f"(p[0], p[1], {up_expr})"))
        lines.append(WRIST_SHOW)
        lines += self._log_view(None)
        lines.append(self._print_log())
        return "\n".join(lines) + "\n"

    def lift(self, dz_m: float, *, wrist: bool = False) -> str:
        lines = []
        if self.s.comments:
            lines.append("# Holding something: the fingers stopped apart. Lift it.")
        lines.append("w = getattr(robot.state(), ARM).gripper_width_m")
        lines.append("print('finger gap before lifting (mm):', round(w * 1000, 1))")
        lines.append(f"p = {self._where()}")
        lines += self._guarded(self.move(f"(p[0], p[1], p[2] + {fmt(dz_m)})"))
        lines.append(
            "print('finger gap after lifting (mm):', round(getattr(robot.state(), ARM).gripper_width_m * 1000, 1))"
        )
        if wrist:
            lines.append(WRIST_SHOW)
        lines += self._log_view(None)
        lines.append(self._print_log())
        return "\n".join(lines) + "\n"

    def regrasp(self, up_m: float) -> str:
        """Missed: open, rise, and log a fresh sighting for the next correction."""
        lines = []
        if self.s.comments:
            lines.append("# The fingers closed on nothing: open, go back up and look again.")
        lines.append("robot.gripper(**{ARM: 1.0})")
        lines.append(f"p = {self._where()}")
        lines += self._guarded(self.move(f"(p[0], p[1], {self.n['hover']})"))
        lines += self._log_view(None)
        lines.append(self._print_log())
        return "\n".join(lines) + "\n"

    def carry(
        self, r: Readings, idx: int, g: Reading, goal: Reading, goal_h: Reading, carry_z: float
    ) -> str:
        """Held and lifted: state the gripper and the goal in this view, refit, carry over the goal."""
        n = self.n
        lines = []
        if self.s.comments:
            lines.append(
                "# Carry: the goal read in this view, the map refitted from every logged pair."
            )
        lines += [
            f"{n['pix']}[{idx}] = {r.slot(g)}  # gripper in this view",
            f"goal_px = {r.slot(goal)}  # the goal's centre in this view",
            f"goal_h = {r.slot(goal_h)}  # height of the goal's surface",
        ]
        lines += self._fit_lines(upto=f"{idx + 1}")
        lines.append(
            f"cx, cy = {n['under']}(goal_px, goal_h, {n['log']}[{idx}], {n['pix']}[{idx}])"
        )
        lines.append("print('goal in the workspace:', round(cx, 3), round(cy, 3))")
        lines += self._guarded(self.move(f"(cx, cy, {fmt(carry_z)})"))
        lines += self._log_view(None)
        lines.append(
            "print('finger gap (mm):', round(getattr(robot.state(), ARM).gripper_width_m * 1000, 1))"
        )
        lines.append(self._print_log())
        return r.fill("\n".join(lines)) + "\n"

    def place_block(self, z_expr: str, up_expr: str, message: str | None) -> str:
        """Body for a full task's close branch (``err`` in scope): set down, release, rise, and
        done(message); ``message`` None (teacher-v6) leaves the verdict to the next image."""
        n = self.n
        lines = [f"p = {n['log']}[-1]"]
        lines += self._guarded(self.move(f"(p[0] + err[0], p[1] + err[1], {z_expr})"))
        lines.append("robot.gripper(**{ARM: 1.0})")
        lines += self._guarded(self.move(f"(p[0] + err[0], p[1] + err[1], {up_expr})"))
        lines += self._log_view(None)
        if message is not None:
            lines.append(f"done({message!r})")
        return "\n".join(lines)

    # ------------------------------------------------------------------ teacher-v6 stops
    def verify0(
        self,
        r: Readings,
        idx: int,
        g: Reading,
        target: Reading,
        height: Reading,
        tol_m: float,
        *,
        first: bool,
        success: str,
        scale: tuple[tuple[float, float], tuple[float, float]],
    ) -> str:
        """A start near the goal: read both positions here; at the object's top the image offset
        is horizontal error at the table scale. Within tolerance (and in the height band) done()
        stating the error; otherwise lift clear, move over, come back down and look again."""
        n = self.n
        lines = []
        if self.s.comments:
            lines.append("# Already there? Judge from this image before moving.")
        if first:
            lines += self._helpers(0.0)
            lines.append(
                f"S = np.array({[list(row) for row in scale]})  # image units per metre, table scale"
            )
        lines.append(f"{n['target']} = {r.slot(target)}  # target in this view")
        lines.append(f"{n['height']} = {r.slot(height)}  # height of its top")
        if first:
            lines.append(f"{n['log']}.append({self._where()})  # the pose of the first image")
        lines.append(f"{n['pix']}[{idx}] = {r.slot(g)}  # grasp point in this view")
        lines.append(f"p = {n['log']}[{idx}]")
        lines.append(f"err = np.linalg.solve(S, np.subtract({n['target']}, {n['pix']}[{idx}]))")
        lines.append(f"up = p[2] - {n['height']}")
        lines.append(
            "print(f'error {np.hypot(*err) * 100:.1f} cm, {up * 100:.1f} cm above the top', np.round(err, 3).tolist())"
        )
        lines.append(f"if np.hypot(*err) < {fmt(tol_m)} and -0.01 <= up <= 0.02:")
        lines.append(f"    print({CLOSE_MARK!r})")
        lines.append(f"    done(f{success!r})")
        lines.append("else:")
        lines.append(f"    print({CORRECT_MARK!r})")
        clear, low = f"{n['height']} + 0.04", f"{n['height']} + 0.01"
        for target_p in (
            f"(p[0], p[1], {clear})",
            f"(p[0] + err[0], p[1] + err[1], {clear})",
            f"(p[0] + err[0], p[1] + err[1], {low})",
        ):
            lines += ["    " + x for x in self._guarded(self.move(target_p))]
        lines += ["    " + x for x in self._log_view(None)]
        return r.fill("\n".join(lines)) + "\n"

    def gap_done(self, head: str, up_m: float) -> str:
        """touch / grasp_lift: the gap the fingers stopped at decides; a miss opens and rises."""
        lines = [
            "w = getattr(robot.state(), ARM).gripper_width_m",
            "print('finger gap (mm):', round(w * 1000, 1))",
            "if w > 0.005:",  # on the 5 mm grid every teacher constant uses
            f"    done(f'{head}: the fingers stopped {{w * 1000:.1f}} mm apart.')",
            "else:",
            "    robot.gripper(**{ARM: 1.0})",
            f"    p = {self._where()}",
        ]
        lines += ["    " + x for x in self._guarded(self.move(f"(p[0], p[1], p[2] + {fmt(up_m)})"))]
        lines += ["    " + x for x in self._log_view(None)]
        return "\n".join(lines) + "\n"

    def place_check(
        self,
        r: Readings,
        obj: Reading,
        goal: Reading | None,
        obj_h: Reading,
        tol_m: float,
        *,
        ok: str,
        bad: str,
    ) -> str:
        """Full task after the release: the object's top against the goal, through the map."""
        n = self.n
        lines = []
        if self.s.comments:
            lines.append("# Where does it rest? The object against the goal, in centimetres.")
        lines.append(f"obj_px = {r.slot(obj)}  # the object's top in this view")
        if goal is None:
            lines.append("# goal_px is carried from the earlier clear view: the goal does not move")
        else:
            lines.append(f"goal_px = {r.slot(goal)}  # the goal in this view")
        lines.append(f"obj_tall = {r.slot(obj_h)}  # its top above the surface it stands on")
        lines.append(
            f"err = np.linalg.solve({n['jac']}[:, :2], np.subtract(obj_px, goal_px) - {n['jac']}[:, 2] * obj_tall)"
        )
        lines.append(
            "print(f'object to goal: {np.hypot(*err) * 100:.1f} cm', np.round(err, 3).tolist())"
        )
        lines.append(f"if np.hypot(*err) < {fmt(tol_m)}:")
        lines.append(f"    done(f{ok!r})")
        lines.append("else:")
        lines.append(f"    done(f{bad!r})")
        return r.fill("\n".join(lines)) + "\n"

    def stop(self, message: str) -> str:
        return f"done({message!r})\n"
