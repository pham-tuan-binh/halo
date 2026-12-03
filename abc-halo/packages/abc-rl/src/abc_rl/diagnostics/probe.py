"""Contact sampling from MuJoCo; the only part of the diagnostics that reads the simulator."""

from __future__ import annotations

import re
from typing import Any

from .timeline import ARMS, THRESHOLDS, ObjectSample, StepSample, Thresholds


class MujocoContactProbe:
    """Samples contacts between task objects and the grippers from MjModel/MjData.

    ``model``/``data`` must be re-bound after a model reload (call ``bind``);
    the env creates a fresh probe per episode so this rarely matters.
    """

    def __init__(
        self,
        model: Any,
        data: Any,
        object_joint_pattern: str,
        *,
        table_geom: str = "table_plane",
        thresholds: Thresholds = THRESHOLDS,
    ) -> None:
        self.th = thresholds
        self.pattern = re.compile(object_joint_pattern)
        self.table_geom = table_geom
        self.bind(model, data)

    def bind(self, model: Any, data: Any) -> None:
        import mujoco
        import numpy as np

        self.model, self.data = model, data
        nb = model.nbody

        def subtree(root: int) -> set[int]:
            ids = {root}
            for b in range(nb):
                p = b
                while p > 0:
                    if p == root:
                        ids.add(b)
                        break
                    p = int(model.body_parentid[p])
            return ids

        self.objects: dict[str, int] = {}  # name -> root body id
        geom_obj = np.full(model.ngeom, -1, dtype=np.int64)
        names: list[str] = []
        for j in range(model.njnt):
            jname = model.jnt(j).name
            if (
                jname
                and self.pattern.fullmatch(jname)
                and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            ):
                body = int(model.jnt_bodyid[j])
                idx = len(names)
                names.append(jname)
                self.objects[jname] = body
                sub = subtree(body)
                for g in range(model.ngeom):
                    if int(model.geom_bodyid[g]) in sub:
                        geom_obj[g] = idx
        self.names = names
        self.geom_obj = geom_obj
        # arm parts: code = arm_index * 4 + part_index; -1 = not part of an arm
        part_names = ("lf", "rf", "palm", "link")
        geom_grip = np.full(model.ngeom, -1, dtype=np.int64)
        for ai, arm in enumerate(ARMS):

            def bid(n: str) -> int:
                return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n))

            lf, rf, l6, base = (
                bid(f"{arm}_link_left_finger"),
                bid(f"{arm}_link_right_finger"),
                bid(f"{arm}_link_6"),
                bid(f"{arm}_arm"),
            )
            lfs = subtree(lf) if lf >= 0 else set()
            rfs = subtree(rf) if rf >= 0 else set()
            wrist = subtree(l6) if l6 >= 0 else set()
            palm = wrist - lfs - rfs
            links = (subtree(base) - wrist) if base >= 0 else set()
            for g in range(model.ngeom):
                b = int(model.geom_bodyid[g])
                for k, bodies in enumerate((lfs, rfs, palm, links)):
                    if b in bodies:
                        geom_grip[g] = ai * 4 + k
                        break
        self.geom_grip = geom_grip
        self._parts = [(ARMS[c // 4], part_names[c % 4]) for c in range(8)]
        tg = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, self.table_geom))
        if tg >= 0:
            self.table_z = (
                float(model.geom_pos[tg][2])
                if int(model.geom_bodyid[tg]) == 0
                else float(data.geom_xpos[tg][2])
            )
        else:
            self.table_z = 0.0

    def sample(self, t: float, step: int, turn: int = 0) -> StepSample:
        data = self.data
        nobj = len(self.names)
        touch: list[dict[str, set[str]]] = [{"left": set(), "right": set()} for _ in range(nobj)]
        support = [False] * nobj
        ncon = int(data.ncon)
        if ncon:
            c = data.contact
            g1 = c.geom1[:ncon]
            g2 = c.geom2[:ncon]
            dist = c.dist[:ncon]
            for k in range(ncon):
                if dist[k] > self.th.contact_dist_m:
                    continue
                a, b = int(g1[k]), int(g2[k])
                for x, y in ((a, b), (b, a)):
                    oi = int(self.geom_obj[x])
                    if oi < 0:
                        continue
                    gc = int(self.geom_grip[y])
                    if gc >= 0:
                        arm, part = self._parts[gc]
                        touch[oi][arm].add(part)
                    elif int(self.geom_obj[y]) != oi:
                        support[oi] = True
        objs: dict[str, ObjectSample] = {}
        for i, name in enumerate(self.names):
            p = data.xpos[self.objects[name]]
            pos = (float(p[0]), float(p[1]), float(p[2]))
            objs[name] = ObjectSample(
                pos,
                pos[2] - self.table_z,
                {k: frozenset(v) for k, v in touch[i].items()},
                support[i],
            )
        return StepSample(t=float(t), step=int(step), objects=objs, turn=turn)
