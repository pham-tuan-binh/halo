"""Replay a recorded full-task episode with the success detector off, then stop from evidence.

traj-v2's episodes (``abc_rl.traj2code``) end when the success check fires, so none of them
calls done(). ``ReplayVerifyPolicy`` replays an episode's recorded cells in an ``AbcCodeEnv``
whose episode only ends on done() (``end_on_success=False``), then adds one turn that reads the
moved object(s) and the goal area in the last image (teacher-v3 convention: box-top centres on
the 0-1000 grid; the goal area as the image box of its table footprint) and calls done() from
that comparison, stating the readings: inside -> the success line, outside -> "Not completed".
The episode is kept downstream only when the claim and the settled state agree.

Goal areas: the bin (bottle tasks) or the box (grab_from_clutter) footprint at its rim; the
spot the full task's ``carry_to`` plan names (put_relative); the far half of the table, 10 cm
past the centre line, opposite the object's start (handover).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .cells import Reading, Readings
from .policy import compose_reply
from .truth import to_grid

#: Handover goal: past the centre line by 10 cm (the task's rule) up to this far, and this deep.
_FAR_Y_M = (0.10, 0.42)
_FAR_X_M = (0.12, 0.60)


class ReplayVerifyPolicy:
    """Recorded cells first, then one verify turn written from the final scene."""

    name = "replay-verify"

    def __init__(self, env: Any, episode: dict[str, Any]) -> None:
        self.env = env
        self.episode = episode
        self.cells = [t["input_cell"] for t in episode["turns"]]
        self.outputs = [dict(t.get("policy_output") or {}) for t in episode["turns"]]
        self.metadata = {"replayed": episode.get("run_id"), "source": "traj-v2"}
        self.last_metadata: dict[str, Any] = {}

    def reset(self, observation: Any) -> None:
        from ..rung_scene import _SCENES, InstalledRung, SceneReader  # noqa: PLC0415
        from ..tasks import get_task  # noqa: PLC0415

        self.k = 0
        self.released = False
        spec = self.env.task
        self.base = spec.name
        self.kind = _SCENES[self.base]
        self.reader = SceneReader(self.env.backend, spec.object_joint_pattern)
        self.start = {n: self.reader.box(n).center for n in self.reader.probe.names}
        self.region = None
        if self.base == "put_relative":
            inst = InstalledRung(
                get_task("put_relative.carry_to"), self.env.backend, int(self.env.seed)
            )
            self.region = inst.reader.region_fn(inst.reader)
            self.objects = [inst.plan.targets["any"]]
            self.noun = str(inst.plan.designators["any"])
        elif self.base == "grab_from_clutter":
            self.objects, self.noun = ["target_object_joint"], "the named object"
        elif self.base in ("bottle_placement", "bottle_throw"):
            self.objects, self.noun = sorted(self.reader.probe.names), "the bottles"
        elif self.base == "handover":
            self.objects, self.noun = sorted(self.reader.probe.names)[:1], "the object"
        else:
            raise ValueError(f"No goal area for task {self.base!r}")

    def act(self, observation: Any) -> str | None:
        if self.k < len(self.cells):
            cell, self.last_metadata = self.cells[self.k], self.outputs[self.k]
            self.k += 1
            return cell
        if self.k == len(self.cells) and not self.released and self._held():
            # The recording stopped when the success check fired, mid-placement: a real episode
            # releases first, then looks.
            self.released = True
            plan, cell = self._release()
            self.last_metadata = {
                "raw_text": compose_reply(plan, cell),
                "teacher": {
                    "phase": "release",
                    "readings": [],
                    "events": ["replayed", "release"],
                    "derived": [],
                    "reading_source": "true",
                },
            }
            return cell
        if self.k == len(self.cells):
            self.k += 1
            plan, cell, readings = self._verify()
            self.last_metadata = {
                "raw_text": compose_reply(plan, cell),
                "teacher": {
                    "phase": "verify_final",
                    "readings": [asdict(r) for r in readings.items],
                    "events": ["replayed", "verify_final"],
                    "derived": [],
                    "reading_source": "true",
                },
            }
            return cell
        return None

    # ------------------------------------------------------------------ release, then verify
    def _held(self) -> list[str]:
        """Arms holding one of the task objects now (runner side)."""
        from ..rungs import holding_arms  # noqa: PLC0415

        state = self.reader.read()
        return sorted({a for n in self.objects for a in holding_arms(state, n)})

    def _release(self) -> tuple[str, str]:
        arms = self._held()
        lines = ["# Still holding it: open over the spot, rise clear, look again."]
        for arm in arms:
            lines.append(f"robot.gripper({arm}=1.0)")
        for arm in arms:
            lines.append(f"p = getattr(robot.state(), {arm!r}).pose.position")
            lines.append(f"robot.move({arm}=(p[0], p[1], p[2] + 0.06))")
        who = " and ".join(f"the {a} gripper" for a in arms)
        plan = (
            f"{who[0].upper() + who[1:]} still holds {self.noun} over the goal. I open, rise 6 cm, "
            "and check where it rests in the next image before stopping."
        )
        return plan, "\n".join(lines) + "\n"

    # ------------------------------------------------------------------ the verify turn
    def _project(self, xyz: Any) -> tuple[int, int]:
        backend = self.env.backend
        cams = backend.cameras
        cams.sync(backend.sim.model, backend.sim.data)
        (fx, fy, cx, cy), cam_to_w = cams.calibration(backend.sim.data, "top")
        p = np.linalg.inv(cam_to_w) @ np.r_[np.asarray(xyz, float), 1.0]
        size = tuple(int(v) for v in self.env.config.image_size)
        return to_grid((fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy), size)

    def _area(self) -> tuple[list[tuple[float, float]], float, str]:
        """Goal footprint corners (W xy), the height they are seen at, and its name."""
        from ..rung_scene import _corners_world, _subtree_geoms  # noqa: PLC0415

        if self.kind.receptacle:
            import mujoco  # noqa: PLC0415

            r = self.reader.body_region(self.kind.receptacle, 0.01)
            m, d = self.reader.model, self.reader.data
            bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.kind.receptacle))
            top = float(
                (_corners_world(m, d, _subtree_geoms(m, bid)) + self.reader.origin)[:, 2].max()
            )
            name = f"the {self.kind.receptacle_noun}"
        elif self.region is not None:
            r, top, name = self.region, 0.0, "the spot"
        else:
            from ..rungs import Region  # noqa: PLC0415

            side = -1.0 if self.start[self.objects[0]][1] > 0 else 1.0
            ylo, yhi = sorted((side * _FAR_Y_M[0], side * _FAR_Y_M[1]))
            r = Region(
                ((_FAR_X_M[0] + _FAR_X_M[1]) / 2, (ylo + yhi) / 2),
                0.0,
                ((_FAR_X_M[1] - _FAR_X_M[0]) / 2, (yhi - ylo) / 2),
            )
            top, name = 0.0, "the far side of the table"
        c, s = math.cos(r.yaw_rad), math.sin(r.yaw_rad)
        corners = [
            (
                r.center_xy[0] + c * sx * r.half_xy[0] - s * sy * r.half_xy[1],
                r.center_xy[1] + s * sx * r.half_xy[0] + c * sy * r.half_xy[1],
            )
            for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1))
        ]
        return corners, top, name

    def _verify(self) -> tuple[str, str, Readings]:
        r = Readings()
        corners, top, area = self._area()
        uv = [self._project((x, y, top)) for x, y in corners]
        lo = (min(u for u, _ in uv), min(v for _, v in uv))
        hi = (max(u for u, _ in uv), max(v for _, v in uv))
        objs = []
        for name in self.objects:
            box = self.reader.box(name)
            c = box.center
            truth = self._project((c[0], c[1], box.hi[2]))
            objs.append(Reading(f"object_{name}", "object", truth, truth))
        lo_r = Reading("area_lo", "object", lo, lo)
        hi_r = Reading("area_hi", "object", hi, hi)
        many = len(objs) > 1
        lines = ["# Where did it end? Read it and the goal area in this view."]
        if many:
            lines.append(
                "objs_px = [" + ", ".join(r.slot(o) for o in objs) + "]  # each bottle's top"
            )
        else:
            lines.append(f"obj_px = {r.slot(objs[0])}  # {self.noun}, top centre, in this view")
        lines.append(f"area_lo = {r.slot(lo_r)}  # {area} in this view: left, top")
        lines.append(f"area_hi = {r.slot(hi_r)}  # right, bottom")
        test = "area_lo[0] <= p[0] <= area_hi[0] and area_lo[1] <= p[1] <= area_hi[1]"
        if many:
            lines.append(f"inside = [{test} for p in objs_px]")
            lines.append("print('inside:', inside)")
            lines.append("if all(inside):")
            ok = f"All {len(objs)} bottles read inside {area} in the last image: " + "{objs_px}."
            bad = (
                f"Not completed: {{inside.count(False)}} of {len(objs)} bottles read outside {area} in the last image: "
                + "{objs_px}."
            )
        else:
            lines.append(f"p = obj_px\ninside = {test}")
            lines.append("print('inside the goal area:', inside)")
            lines.append("if inside:")
            ok = (
                f"{self.noun[0].upper() + self.noun[1:]} reads "
                + "{obj_px}"
                + f", inside {area} "
                + "{area_lo}-{area_hi}"
                + " in the last image."
            )
            bad = (
                f"Not completed: {self.noun} reads "
                + "{obj_px}"
                + f", outside {area} "
                + "{area_lo}-{area_hi}"
                + " in the last image."
            )
        lines += [f"    done(f{ok!r})", "else:", f"    done(f{bad!r})"]
        cell = r.fill("\n".join(lines)) + "\n"
        where = ", ".join(f"({o.value[0]}, {o.value[1]})" for o in objs)
        plan = (
            f"Before stopping I check the result in this image. {self.noun[0].upper() + self.noun[1:]} "
            f"read{'' if many else 's'} at {where}; {area} spans ({lo[0]}, {lo[1]}) to ({hi[0]}, {hi[1]}). "
            "The cell compares them and calls done() with what it finds."
        )
        return plan, cell, r


def replay_verify(run_dir: str | Path, out_dir: str | Path, extra_turns: int = 2) -> dict[str, Any]:
    """Replay one recorded episode with the detector off, then verify; returns the run summary."""
    from abc_harness.contract import EpisodeLimits  # noqa: PLC0415

    from ..env import AbcCodeEnv, EnvConfig  # noqa: PLC0415
    from ..runner import run_episode  # noqa: PLC0415
    from ..tasks import get_task  # noqa: PLC0415

    episode = json.loads((Path(run_dir) / "episode.json").read_text())
    spec = get_task(episode["task"])
    pert = (episode.get("scene_config") or {}).get("perturbation")
    preset = pert.get("preset") if isinstance(pert, dict) else (pert or "none")
    cfg = episode.get("env_config") or {}
    env = AbcCodeEnv(
        EnvConfig(
            sdk_profile=cfg.get("sdk_profile", "minimal_v2"),
            image_size=tuple(cfg.get("image_size") or (480, 640)),
            auto_views=("top",),
            sandbox="subprocess",
            record_video=False,
            perturbation=preset,
            end_on_success=False,
        )
    )
    lim = episode.get("limits") or {}
    limits = EpisodeLimits(
        max_turns=len(episode["turns"]) + extra_turns,
        max_physics_steps=int(
            lim.get("max_physics_steps") or spec.default_limits.max_physics_steps
        ),
        session=spec.default_limits.session,
    )
    try:
        summary = run_episode(
            env,
            ReplayVerifyPolicy(env, episode),
            episode["task"],
            int(episode["seed"]),
            limits,
            Path(out_dir),
            options=episode.get("options") or None,
        )
    finally:
        env.close()
    return summary.to_dict()
