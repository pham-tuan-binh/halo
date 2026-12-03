"""Tool-frame forward kinematics and damped-least-squares IK for the YAM arms."""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import mujoco
import numpy as np

from .geometry import rot_angle, rotvec_from_mat

ARMS = ("left", "right")

POS_TOL_M = 0.002
ROT_TOL_RAD = math.radians(1.0)
_LIMIT_MARGIN_RAD = 0.005
# The finger pads span x in [-0.014, +0.048] m of the grasp-site frame, so the
# site sits at the pad edge; the tool origin is moved to the pad centre.
_TOOL_OFFSET_IN_SITE_M = np.array([0.017, 0.0, 0.0])
_DAMPING = 0.02
_MAX_STEP_RAD = 0.25
_ROT_WEIGHT_M_PER_RAD = 0.3  # 1 rad of orientation error weighs like 0.3 m
_MAX_ITERATIONS = 150
_RESTARTS = 24
_DAMPING_EYE = {n: _DAMPING**2 * np.eye(n) for n in (3, 6)}
# Negating joints 1, 5 and 6 maps a left-arm solution to the right-arm solution
# of the target mirrored in y (the bases sit at y = +-0.31 with the same mounting).
_MIRROR_JOINTS = np.array([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0])


@dataclass(frozen=True)
class IKResult:
    """Best IK attempt; ``pos``/``R`` are the tool pose it reaches in world coordinates."""

    ok: bool
    q: np.ndarray
    pos_err_m: float
    rot_err_rad: float
    pos: np.ndarray
    R: np.ndarray
    at_limit: tuple[int, ...]


class ArmKinematics:
    """FK and IK for both arms on a private ``MjData`` that is never stepped."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.qadr: dict[str, np.ndarray] = {}
        self.dofadr: dict[str, np.ndarray] = {}
        self.lo: dict[str, np.ndarray] = {}
        self.hi: dict[str, np.ndarray] = {}
        self.site: dict[str, int] = {}
        self.joint_names: dict[str, list[str]] = {}
        for arm in ARMS:
            names = [f"{arm}_joint{j}" for j in range(1, 7)]
            ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
            for name, jid in zip(names, ids, strict=True):
                if jid < 0:
                    raise ValueError(f"Joint {name!r} not found in model")
            self.joint_names[arm] = names
            self.qadr[arm] = np.array([model.jnt_qposadr[i] for i in ids])
            self.dofadr[arm] = np.array([model.jnt_dofadr[i] for i in ids])
            ranges = np.array([model.jnt_range[i] for i in ids])
            self.lo[arm] = ranges[:, 0] + _LIMIT_MARGIN_RAD
            self.hi[arm] = ranges[:, 1] - _LIMIT_MARGIN_RAD
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{arm}_grasp_site")
            if sid < 0:
                raise ValueError(f"Site {arm + '_grasp_site'!r} not found in model")
            self.site[arm] = sid
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def fk(self, arm: str, q) -> tuple[np.ndarray, np.ndarray]:
        """Tool position and rotation in world coordinates for joint angles ``q``."""
        self.data.qpos[self.qadr[arm]] = np.asarray(q, dtype=float)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        sid = self.site[arm]
        R = self.data.site_xmat[sid].reshape(3, 3).copy()
        return self.data.site_xpos[sid] + R @ _TOOL_OFFSET_IN_SITE_M, R

    def _jacobian(self, arm: str, tool_pos: np.ndarray) -> np.ndarray:
        body = int(self.model.site_bodyid[self.site[arm]])
        mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr, tool_pos, body)
        dofs = self.dofadr[arm]
        return np.vstack([self._jacp[:, dofs], self._jacr[:, dofs]])

    def _descend(self, arm: str, p_target, R_target, q0) -> IKResult:
        # Same arithmetic as fk() + _jacobian() + np.linalg.norm with less call overhead:
        # this loop runs ~20,000 times per episode.
        lo, hi = self.lo[arm], self.hi[arm]
        m, d = self.model, self.data
        qadr, dofs, sid = self.qadr[arm], self.dofadr[arm], self.site[arm]
        body = int(m.site_bodyid[sid])
        site_xpos, site_xmat = d.site_xpos[sid], d.site_xmat[sid]
        jacp, jacr = self._jacp, self._jacr
        has_rot = R_target is not None
        damping = _DAMPING_EYE[6 if has_rot else 3]
        e_r = np.zeros(3)
        q = np.clip(np.asarray(q0, dtype=float), lo, hi)
        best = None
        for _ in range(_MAX_ITERATIONS):
            d.qpos[qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = site_xmat.reshape(3, 3).copy()
            p = site_xpos + R @ _TOOL_OFFSET_IN_SITE_M
            e_p = p_target - p
            if has_rot:
                e_r = rotvec_from_mat(R_target @ R.T)
            pos_err_m, rot_err_rad = math.sqrt(e_p.dot(e_p)), math.sqrt(e_r.dot(e_r))
            score = pos_err_m + 0.1 * rot_err_rad
            if best is None or score < best[0]:
                best = (score, q.copy(), pos_err_m, rot_err_rad, p, R)
            if pos_err_m < 0.1 * POS_TOL_M and rot_err_rad < 0.1 * ROT_TOL_RAD:
                break
            mujoco.mj_jac(m, d, jacp, jacr, p, body)
            # Built with the same allocations as before: BLAS picks kernels by alignment,
            # and a reused buffer changes the last bit of the step.
            J = np.vstack([jacp[:, dofs], jacr[:, dofs]])
            if has_rot:
                J = np.vstack([J[:3], _ROT_WEIGHT_M_PER_RAD * J[3:]])
                e = np.concatenate([e_p, _ROT_WEIGHT_M_PER_RAD * e_r])
            else:
                J, e = J[:3], e_p
            dq = J.T @ np.linalg.solve(J @ J.T + damping, e)
            step = float(np.max(np.abs(dq)))
            if step > _MAX_STEP_RAD:
                dq *= _MAX_STEP_RAD / step
            q = np.clip(q + dq, lo, hi)
        _, q, pos_err_m, rot_err_rad, p, R = best
        at_limit = tuple(i for i in range(6) if q[i] <= lo[i] + 1e-3 or q[i] >= hi[i] - 1e-3)
        ok = pos_err_m <= POS_TOL_M and rot_err_rad <= ROT_TOL_RAD
        return IKResult(ok, q, pos_err_m, rot_err_rad, p, R, at_limit)

    def solve(self, arm: str, p_target, R_target, q_seed, q_home) -> IKResult:
        """IK for a world tool pose; ``R_target=None`` solves position only.

        Tries ``q_seed``, then ``q_home``, then restarts drawn from a generator
        seeded by the target, so identical inputs give identical solutions.
        Right-arm restarts are the mirror images of the left-arm restarts for
        the mirrored target, so both arms find mirrored solutions alike.
        Returns the first solution within tolerance, else the closest attempt.
        """
        p_target = np.asarray(p_target, dtype=float)
        mirror = arm == "right"
        p_key = p_target * np.array([1.0, -1.0, 1.0]) if mirror else p_target
        rng = np.random.default_rng(zlib.crc32(np.round(p_key, 6).tobytes()))
        lo, hi = self.lo["left"], self.hi["left"]
        draws = [lo + rng.random(6) * (hi - lo) for _ in range(_RESTARTS)]
        if mirror:
            # Joint 1 is asymmetric ([-2.618, 3.054] rad), so a mirrored draw may need clipping.
            draws = [np.clip(_MIRROR_JOINTS * q, self.lo[arm], self.hi[arm]) for q in draws]
        seeds = [q_seed, q_home, *draws]
        best = None
        for seed in seeds:
            r = self._descend(arm, p_target, R_target, seed)
            if r.ok:
                return r
            if (
                best is None
                or r.pos_err_m + 0.1 * r.rot_err_rad < best.pos_err_m + 0.1 * best.rot_err_rad
            ):
                best = r
        return best

    def path_length(self, arm: str, q0, q1, *, samples: int = 8) -> tuple[float, float]:
        """Tool path length (m) and accumulated rotation (rad) along a joint-space line."""
        prev_p, prev_R = self.fk(arm, q0)
        length_m, angle_rad = 0.0, 0.0
        for k in range(1, samples + 1):
            p, R = self.fk(arm, q0 + (q1 - q0) * (k / samples))
            length_m += float(np.linalg.norm(p - prev_p))
            angle_rad += rot_angle(prev_R, R)
            prev_p, prev_R = p, R
        return length_m, angle_rad
