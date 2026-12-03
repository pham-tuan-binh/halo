"""Privileged scene edits for building reset states: arms, objects, grasps, checks.

Environment construction, runner side only: these read and write ``MjData``
directly and drive the backend's own motion planner. Positions are in the
workspace frame W of ``AbcBackend`` (metres, table surface at z = 0).
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np
from abc_harness.contract import ArmTarget, Pose, Waypoint
from abc_harness.geometry import quat_from_axes, quat_to_matrix, top_down

from ..rung_scene import SceneReader
from ..rungs import ARMS, ObjectBox, RungState, holding_arms

_GRIPPER_JOINT_MAX_M = 0.0475
#: Widest object a parallel gripper closes on (9.6 cm opening, 1 cm clearance).
MAX_GRASP_WIDTH_M = 0.085
_SETTLE_S = 0.3
_STILL_OBJECT_M = 0.01
_STILL_TOOL_M = 0.01


def other(arm: str) -> str:
    return "right" if arm == "left" else "left"


def side_arm(y: float) -> str:
    """The arm whose half of the table holds ``y`` (left arm at +y)."""
    return "left" if y >= 0.0 else "right"


def tilted(tilt_deg: float, yaw: float = 0.0) -> tuple[float, float, float, float]:
    """Approach tilted ``tilt_deg`` from straight down toward +x; fingers close along W y
    rotated by ``yaw``."""
    t = math.radians(tilt_deg)
    closing = (-math.sin(yaw), math.cos(yaw), 0.0)
    return quat_from_axes(approach=(math.sin(t), 0.0, -math.cos(t)), closing=closing)


def orientations(yaw: float) -> list[tuple[float, float, float, float]]:
    """Grasp orientations to try in order: straight down at ``yaw`` (and +pi), then tilted."""
    return [top_down(yaw), top_down(yaw + math.pi), tilted(30, yaw), tilted(45, yaw)]


class Scene:
    """One backend's scene seen with privileged access: objects by joint name, arms, contacts."""

    def __init__(self, backend: Any, object_joint_pattern: str) -> None:
        self.b = backend
        self.m, self.d = backend.sim.model, backend.sim.data
        self.reader = SceneReader(backend, object_joint_pattern)
        self.names: list[str] = list(self.reader.probe.names)
        self._finger_dof = {}
        for arm in ARMS:
            ids = [
                mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_{s}_finger")
                for s in ("left", "right")
            ]
            self._finger_dof[arm] = [int(self.m.jnt_dofadr[j]) for j in ids]

    # ---------------------------------------------------------------- reading
    def state(self) -> RungState:
        return self.reader.read()

    def box(self, name: str) -> ObjectBox:
        return self.reader.box(name)

    def tool(self, arm: str) -> np.ndarray:
        return np.asarray(getattr(self.b.get_state(), arm).pose.position, dtype=float)

    def object_qadr(self, name: str) -> int:
        j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)
        return int(self.m.jnt_qposadr[j])

    def object_dofadr(self, name: str) -> int:
        j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)
        return int(self.m.jnt_dofadr[j])

    def held_by(self, name: str) -> tuple[str, ...]:
        return holding_arms(self.state(), name)

    def grasp_yaw(self, name: str) -> float | None:
        """Yaw of a top-down grasp closing across the object's narrower horizontal side (in
        its own frame), or None when that side is wider than the gripper opening."""
        m, d = self.m, self.d
        body = int(m.jnt_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)])
        rot = d.xmat[body].reshape(3, 3)
        geoms = self.reader.geoms[name]
        aabb = m.geom_aabb[geoms]
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        local = aabb[:, None, :3] + aabb[:, None, 3:] * signs[None]
        world = np.einsum("nij,nkj->nki", d.geom_xmat[geoms].reshape(-1, 3, 3), local)
        world = (world + d.geom_xpos[geoms][:, None, :]).reshape(-1, 3)
        best = None
        for k in range(3):
            axis = rot[:, k]
            if abs(axis[2]) > 0.7:  # a vertical body axis is not a closing direction
                continue
            proj = (world - d.xpos[body]) @ axis
            width = float(proj.max() - proj.min())
            if width <= MAX_GRASP_WIDTH_M and (best is None or width < best[0]):
                best = (width, math.atan2(axis[1], axis[0]))
        if best is None:
            return None
        # top_down(yaw) closes along W y rotated by yaw: (-sin yaw, cos yaw).
        return best[1] - math.pi / 2

    def arm_contacts(self, arm: str, allow: tuple[str, ...] = ()) -> list[str]:
        """Bodies outside ``arm`` it touches, except the subtrees of objects in ``allow``."""
        m, d = self.m, self.d
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{arm}_arm")
        in_arm = np.zeros(m.nbody, dtype=bool)
        for b in range(m.nbody):
            in_arm[b] = b == root or (b > 0 and in_arm[m.body_parentid[b]])
        allowed = set()
        for name in allow:
            allowed |= {int(m.geom_bodyid[g]) for g in self.reader.geoms[name]}
        out = []
        for i in range(d.ncon):
            b1 = int(m.geom_bodyid[d.contact.geom1[i]])
            b2 = int(m.geom_bodyid[d.contact.geom2[i]])
            if in_arm[b1] == in_arm[b2]:
                continue
            other_body = b2 if in_arm[b1] else b1
            if other_body not in allowed:
                out.append(m.body(other_body).name)
        return out

    # ---------------------------------------------------------------- editing
    def place_arm(self, arm: str, pos_W, quat, gripper: float) -> bool:
        """Teleport ``arm`` to a tool pose (IK) with the gripper at ``gripper``; commanded
        targets follow. False, and nothing changes, when no IK solution exists."""
        b, m, d = self.b, self.m, self.d
        r = b.kin.solve(arm, b.W_to_world(pos_W), quat_to_matrix(quat), b._cmd_q[arm], b._home[arm])
        if not r.ok:
            return False
        d.qpos[b.kin.qadr[arm]] = r.q
        d.qvel[b.kin.dofadr[arm]] = 0.0
        left_adr, right_adr = b._finger_qadr[arm]
        d.qpos[left_adr] = gripper * _GRIPPER_JOINT_MAX_M
        d.qpos[right_adr] = -gripper * _GRIPPER_JOINT_MAX_M
        d.qvel[self._finger_dof[arm]] = 0.0
        b._cmd_q[arm] = r.q.copy()
        b._cmd_grip[arm] = float(gripper)
        b._bias[arm] = np.zeros(6)
        mujoco.mj_forward(m, d)
        return True

    def move_object(self, name: str, xyz_W=None, quat=None) -> None:
        """Teleport a free object (its joint frame) to ``xyz_W`` / ``quat``, at rest."""
        adr, dof = self.object_qadr(name), self.object_dofadr(name)
        if xyz_W is not None:
            self.d.qpos[adr : adr + 3] = self.b.W_to_world(xyz_W)
        if quat is not None:
            self.d.qpos[adr + 3 : adr + 7] = quat
        self.d.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def object_origin_W(self, name: str) -> np.ndarray:
        adr = self.object_qadr(name)
        return self.b.world_to_W(self.d.qpos[adr : adr + 3])

    def settle(self, seconds: float = _SETTLE_S) -> None:
        self.b.settle(seconds)

    def move(self, arm: str, pos_W, quats, gripper: float | None = None) -> bool:
        """Planned motion of one arm to the first orientation in ``quats`` it can reach."""
        for q in quats:
            wp = Waypoint(**{arm: ArmTarget(Pose(tuple(map(float, pos_W)), q), gripper)})
            if self.b.check([wp]).status == "ok":
                return self.b.execute([wp]).status == "ok"
        return False

    def grip(self, arm: str, gripper: float) -> bool:
        wp = Waypoint(**{arm: ArmTarget(None, gripper)})
        return self.b.execute([wp]).status == "ok"

    def grasp(self, arm: str, name: str, rng: np.random.Generator, lift_m: float = 0.07) -> bool:
        """Grasp ``name`` with ``arm`` from above (straight down, else tilted forward), close,
        lift ``lift_m`` above its top; True when it ends held by ``arm`` and airborne."""
        yaw = self.grasp_yaw(name)
        if yaw is None:
            return False
        box = self.box(name)
        c, top, bottom = box.center, box.hi[2], box.lo[2]
        z = max(bottom + 0.5 * (top - bottom), top - 0.03, 0.012) + rng.uniform(-0.005, 0.005)
        pre, at = (c[0], c[1], top + 0.05), (c[0], c[1], z)
        for q in orientations(yaw):
            plan = [
                Waypoint(**{arm: ArmTarget(Pose(tuple(map(float, p)), q), 1.0)}) for p in (pre, at)
            ]
            if self.b.check(plan).status != "ok":
                continue
            if self.b.execute(plan).status != "ok":
                return False
            self.grip(arm, 0.0)
            if not self.move(arm, (c[0], c[1], top + lift_m), [q, *orientations(yaw)]):
                return False
            self.settle()
            st = self.state()
            return arm in holding_arms(st, name) and not st.support.get(name, True)
        return False

    def _narrow_axis(self, name: str) -> tuple[np.ndarray, float] | None:
        """The object's horizontal body axis with the smallest width (world frame) and that
        width, or None when every horizontal side is wider than the gripper opening."""
        m, d = self.m, self.d
        body = int(m.jnt_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)])
        rot = d.xmat[body].reshape(3, 3)
        world = self._corners(name)
        best = None
        for k in range(3):
            axis = rot[:, k]
            if abs(axis[2]) > 0.7:
                continue
            proj = (world - d.xpos[body]) @ axis
            width = float(proj.max() - proj.min())
            if width <= MAX_GRASP_WIDTH_M and (best is None or width < best[1]):
                best = (axis.copy(), width)
        return best

    def _corners(self, name: str) -> np.ndarray:
        m, d = self.m, self.d
        geoms = self.reader.geoms[name]
        aabb = m.geom_aabb[geoms]
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        local = aabb[:, None, :3] + aabb[:, None, 3:] * signs[None]
        world = np.einsum("nij,nkj->nki", d.geom_xmat[geoms].reshape(-1, 3, 3), local)
        return (world + d.geom_xpos[geoms][:, None, :]).reshape(-1, 3)

    def grasp_in_air(self, arm: str, name: str, pos_W, approach_quats) -> bool:
        """Put ``name`` between ``arm``'s open fingers at tool position ``pos_W`` and close.

        The arm takes the first orientation of ``approach_quats`` it reaches (each rotated
        about the approach axis so the fingers close across the object's narrow side);
        the object keeps its resting tilt, turned about the vertical so its narrow side
        faces the pads, centred on the tool point. Gravity is off while the fingers close
        and back on for a settle; True when the object then hangs held by ``arm``.
        """
        narrow = self._narrow_axis(name)
        if narrow is None:
            return False
        axis, _ = narrow
        for quat in approach_quats:
            R_tool = quat_to_matrix(quat)
            closing = R_tool[:, 1]
            # Turn the object about world z so its narrow axis lines up with the closing axis.
            a0 = math.atan2(axis[1], axis[0])
            a1 = math.atan2(closing[1], closing[0])
            turn = a1 - a0
            if abs(closing[2]) > 0.5:
                continue
            if not self.place_arm(arm, pos_W, quat, 1.0):
                continue
            adr = self.object_qadr(name)
            q_obj = self.d.qpos[adr + 3 : adr + 7].copy()
            rz = np.array([math.cos(turn / 2), 0.0, 0.0, math.sin(turn / 2)])
            q_new = np.empty(4)
            mujoco.mju_mulQuat(q_new, rz, q_obj)
            self.move_object(name, quat=q_new)
            centre = self._corners(name).mean(axis=0)
            centre = (self._corners(name).min(axis=0) + self._corners(name).max(axis=0)) / 2
            shift = self.b.W_to_world(pos_W) - centre
            adr_pos = self.d.qpos[adr : adr + 3] + shift
            self.move_object(name, self.b.world_to_W(adr_pos))
            if (
                self.arm_contacts(arm)
                or self.arm_contacts(other(arm))
                or self._object_contacts(name)
            ):
                return False
            gravity = self.m.opt.gravity.copy()
            self.m.opt.gravity[:] = 0.0
            try:
                self.grip(arm, 0.0)
            finally:
                self.m.opt.gravity[:] = gravity
            self.settle(0.5)
            st = self.state()
            return arm in holding_arms(st, name) and not st.support.get(name, True)
        return False

    def _object_contacts(self, name: str) -> list[str]:
        """Bodies outside the object touching it."""
        m, d = self.m, self.d
        mine = {int(m.geom_bodyid[g]) for g in self.reader.geoms[name]}
        out = []
        for i in range(d.ncon):
            b1 = int(m.geom_bodyid[d.contact.geom1[i]])
            b2 = int(m.geom_bodyid[d.contact.geom2[i]])
            if (b1 in mine) != (b2 in mine):
                out.append(m.body(b2 if b1 in mine else b1).name)
        return out

    def still(self, names: list[str], seconds: float = _SETTLE_S) -> bool:
        """Whether every object and both tools stay put (within 1 cm) through a settle."""
        before = {n: self.box(n).center for n in names}
        tools = {a: self.tool(a) for a in ARMS}
        self.settle(seconds)
        moved = max(
            (float(np.linalg.norm(self.box(n).center - p)) for n, p in before.items()), default=0
        )
        tool_moved = max(float(np.linalg.norm(self.tool(a) - p)) for a, p in tools.items())
        return moved <= _STILL_OBJECT_M and tool_moved <= _STILL_TOOL_M
