"""ABC-Sim implementation of the ``RobotBackend`` contract for one episode."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import mujoco
import numpy as np
from abc_harness.contract import (
    ARMS,
    ArmState,
    ArmTarget,
    BackendInfo,
    CameraFrame,
    MotionResult,
    Pose,
    RobotState,
    Waypoint,
)

from .. import fast, upstream
from ..fast.pool import model_fingerprint
from .cameras import CAMERAS, CameraRig
from .geometry import MIN_JERK_PEAK, mat_to_quat, min_jerk, quat_to_mat, rot_angle
from .kinematics import POS_TOL_M, ROT_TOL_RAD, ArmKinematics

_GRIPPER_JOINT_MAX_M = 0.0475  # finger travel at gripper 1.0 (ABC's _GRIPPER_CTRL_MAX)
_PAD_GAP_CLOSED_M = 0.0008  # pad surfaces do not touch at finger joint 0
GRIPPER_MAX_WIDTH_M = 2 * _GRIPPER_JOINT_MAX_M + _PAD_GAP_CLOSED_M  # 0.0958

# Speed limits apply to the peak velocity of the min-jerk profile.
_MAX_TOOL_SPEED_M_S = 0.25
_MAX_TOOL_ROT_SPEED_RAD_S = 1.5
_MAX_JOINT_SPEED_RAD_S = np.array([1.5, 1.5, 1.5, 2.5, 2.5, 3.0])
_GRIPPER_FULL_STROKE_S = 0.5
_MIN_SEGMENT_S = 0.1
_MAX_SEGMENT_S = 60.0
_FINAL_HOLD_S = 0.2  # charged hold after the last waypoint, before measuring
# Arm joints have frictionloss 0.1 N m; against kp 10..40 that leaves a 2.5..10
# mrad dead band (~2 mm at the tool). While holding, an integral term on the
# joint error pushes through it; it fades out over the next segment.
_HOLD_KI = 0.2  # per control step
_HOLD_BIAS_MAX_RAD = 0.03
_HOLD_ERR_MAX_RAD = 0.03  # larger errors mean contact; do not wind up
_MIN_TOOL_Z_M = -0.01
_RESET_SETTLE_S = 0.5  # objects spawn 7 cm above the table and roll
# An object still faster than this after the reset settle is in flight in the first
# observation (upstream launches some meshes that spawn inside the table).
_MOVING_AT_RESET_M_S = 0.05
_BLOCKED_POS_M = 0.01
_BLOCKED_ROT_RAD = math.radians(5.0)

# Measured with this IK (see docs/abc_upstream_notes.md); top-down poses only
# reach z <= 0.15 m and x <= 0.5 m.
_WORKSPACE_BOUNDS_M = {"x": (0.05, 0.60), "y": (-0.60, 0.60), "z": (0.0, 0.40)}
_TABLE_EXTENT_W_M = {"x": (0.05, 0.645), "y": (-0.65, 0.65)}
#: Robot facts for profiles without calibration (``minimal_v2``): mounting, reach and
#: heights, nothing about the cameras. Reach measured with ``check`` and the
#: ``abc_harness.orientation`` candidates on a 0.1 m grid at z 0.03 / 0.10 / 0.20.
OPERATOR_NOTES = (
    "Arm bases: left at (0, +0.31, 0), right at (0, -0.31, 0), on the table edge at x = 0. "
    "The table top spans x 0.05 to 0.645 and y -0.65 to +0.65; its surface is z = 0.",
    "Start (home) pose: both grasp points about 0.35 m up in front of their bases, near "
    "(0.20, +0.31, 0.35) for the left arm and (0.16, -0.29, 0.37) for the right, "
    "fingers pointing forward (+x).",
    "Reach: each arm covers the table on its own side and up to about 0.2 m past the "
    "centre line y = 0. Use the left arm for targets at y > 0 and the right arm for y < 0. "
    "Near the table nothing is reachable beyond about x = 0.6.",
    "Pointing straight down works up to about x = 0.45 and 0.12 m above the table; higher "
    "or farther out the robot tilts the gripper forward. The grasp point needs z >= 0.",
    "Objects on the table are 2 to 12 cm tall. A grasp point 0.15 m above the table clears "
    "them; to hover over an object, go about 5 cm above its top.",
)


def _fmt(v) -> str:
    return "(" + ", ".join(f"{float(x):+.3f}" for x in v) + ")"


class AbcBackend:
    """ABC-Sim robot backend bound to one episode.

    Model-facing (contract): ``info``, ``get_state``, ``render``, ``execute``,
    ``home_waypoint``. Runner side only: ``sim``, ``evaluate``, ``scene_config``,
    ``settle``, ``render_external``, ``finish``, ``on_control_step``. Every reset
    starts from the home pose; nothing is shared between instances.
    """

    def __init__(
        self,
        task: str,
        seed: int = 0,
        *,
        image_size: tuple[int, int] = (480, 640),
        enable_depth: bool = True,
        physics_budget: int = 60_000,
        randomization: dict[str, Any] | None = None,
        on_control_step: Callable[[AbcBackend], None] | None = None,
    ):
        t_start = time.perf_counter()
        abc_sim = upstream.import_abc_sim()
        upstream.check_task_assets(task)
        spec = abc_sim.get_task_spec(task)
        self.abc_task = spec.name
        self.env_task = spec.env_task
        self.seed = int(seed)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.enable_depth = bool(enable_depth)
        self.physics_budget = int(physics_budget)
        self.on_control_step = on_control_step
        self._randomization_request = randomization
        self._closed = False
        self._painted: list[tuple[int, int, np.ndarray]] = []  # (geom, matid, rgba) to restore
        self._over = False
        #: Training-only aid (``EnvConfig.execution_offset_m``): every arm move lands at its
        #: commanded position plus a random horizontal offset, so where an arm ends cannot be
        #: predicted from the command; 0 (the default, and evaluation) leaves moves exact.
        self.execution_offset_m = 0.0
        self._offset_rng: np.random.Generator | None = None
        self.execution_offsets: list[tuple[float, float]] = []
        #: Moves planned as commanded because their offset target was out of reach.
        self.execution_offset_fallbacks = 0
        self._idle_canvas = None
        self._reset_kept_model = False

        self.profile = fast.active_profile()
        options = {"randomization": randomization} if randomization is not None else None
        env, self.env_reused = self._acquire_env(abc_sim, spec, options)
        self._env = env
        self.instruction: str = str(env.prompt)
        self._bind_model()

        home = env.get_init_q().astype(float)
        self._home = {"left": home[0:6].copy(), "right": home[7:13].copy()}
        self._cmd_q = {a: self._home[a].copy() for a in ARMS}
        self._cmd_grip = {"left": float(home[6]), "right": float(home[13])}
        self._bias = {a: np.zeros(6) for a in ARMS}
        self._bias_scale = 1.0

        m, d = env.model, env.data
        # Reset writes only the commanded finger; the mimic finger would start closed.
        for arm in ARMS:
            left_adr, right_adr = self._finger_qadr[arm]
            d.qpos[right_adr] = -d.qpos[left_adr]
        mujoco.mj_forward(m, d)

        self.physics_steps = 0
        self.unbudgeted_physics_steps = 0
        self._settle_reset()
        self._model_fingerprint = model_fingerprint(m) if self.profile.reuse_env else None
        self.reset_wall_time_s = time.perf_counter() - t_start
        self.motion_wall_time_s = 0.0
        self.motion_sim_time_s = 0.0

    def _settle_reset(self) -> None:
        """Uncharged settle after reset; the episode clock and initial state start after it."""
        d = self._env.data
        self._advance_uncharged(int(round(_RESET_SETTLE_S / self.physics_dt_s)), callback=False)
        self._t0_s = float(d.time)
        self._lost_objects = self._objects_off_table()
        self._moving_objects = self._objects_moving()
        self._initial_qpos = np.array(d.qpos, dtype=np.float64)
        qpos_bytes = np.asarray(d.qpos, dtype=np.float64).tobytes()
        self._initial_state_hash = hashlib.sha256(qpos_bytes).hexdigest()[:16]

    def set_home_joints(self, offsets_rad: dict[str, Sequence[float]]) -> None:
        """Offset the home joint angles of some arms, then settle again; runner side, before any motion.

        The arm is placed at ``home + offset`` (clipped to the joint limits), becomes the
        new home and commanded pose, and the scene settles for the reset settle time
        without charge. Raises ``ValueError`` and changes nothing if the offset pose
        touches anything outside the arm itself.
        """
        if self._closed or self.physics_steps or self._over:
            raise RuntimeError("Expected a backend straight after reset, got one that has moved")
        m, d = self._env.model, self._env.data
        targets = {}
        for arm, offset in offsets_rad.items():
            if arm not in ARMS:
                raise ValueError(f"Expected arm in {ARMS}, got {arm!r}")
            offset = np.asarray(offset, dtype=float).reshape(6)
            targets[arm] = np.clip(self._home[arm] + offset, self.kin.lo[arm], self.kin.hi[arm])
        if not targets:
            return
        saved_qpos, saved_qvel = d.qpos.copy(), d.qvel.copy()
        for arm, q in targets.items():
            d.qpos[self.kin.qadr[arm]] = q
            d.qvel[self.kin.dofadr[arm]] = 0.0
        mujoco.mj_forward(m, d)
        touching = [arm for arm in targets if self._arm_touches_scene(arm)]
        if touching:
            d.qpos[:], d.qvel[:] = saved_qpos, saved_qvel
            mujoco.mj_forward(m, d)
            raise ValueError(
                f"Expected home offsets that keep the arms clear, got contact for {touching}"
            )
        for arm, q in targets.items():
            self._home[arm] = q.copy()
            self._cmd_q[arm] = q.copy()
            self._bias[arm] = np.zeros(6)
        self.unbudgeted_physics_steps = 0
        self._settle_reset()

    def _arm_touches_scene(self, arm: str) -> bool:
        m, d = self._env.model, self._env.data
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{arm}_arm")
        in_arm = np.zeros(m.nbody, dtype=bool)
        for b in range(m.nbody):  # parents precede children in MuJoCo's body order
            in_arm[b] = b == root or (b > 0 and in_arm[m.body_parentid[b]])
        for i in range(d.ncon):
            g1, g2 = int(d.contact.geom1[i]), int(d.contact.geom2[i])
            a1, a2 = in_arm[m.geom_bodyid[g1]], in_arm[m.geom_bodyid[g2]]
            if a1 != a2:
                return True
        return False

    def _acquire_env(self, abc_sim, spec, options: dict[str, Any] | None):
        """A simulator reset to this episode's seed: an idle one from the pool, else a new one.

        A reused simulator gives the same scene as a new one (tests/test_fast_equivalence.py).
        One whose model was edited during its last episode is discarded unless the reset
        installed a fresh model, so no edit carries over.
        """
        idle = fast.pool.take(spec.name) if self.profile.reuse_env else None
        if idle is not None:
            env, model_before = idle.env, idle.env.model
            # Upstream carries the previous arm pose into a reset; start from init_q instead.
            env.forget_arm_state()
            env.reset(seed=self.seed, options=options)
            if not (idle.dirty and env.model is model_before):
                self._reset_kept_model = env.model is model_before
                self._idle_canvas = idle.canvas
                return env, True
            idle.close()
        # make_env accepts a seed only for the model-swapping inhand_transfer task.
        extra = {"seed": self.seed} if spec.env_task == "inhand_transfer" else {}
        cache_size = self.profile.scene_model_cache_size
        if cache_size is not None and _accepts(abc_sim.make_env, "scene_model_cache_size"):
            extra["scene_model_cache_size"] = cache_size
        env = abc_sim.make_env(
            task=spec.env_task, prompt=spec.prompt, render_cameras=False, **extra
        )
        env.forget_arm_state()
        env.reset(seed=self.seed, options=options)
        return env, False

    def _bind_model(self) -> None:
        env, m = self._env, self._env.model
        self.physics_dt_s = float(m.opt.timestep)
        self.decimation = int(env._control_decimation)
        self.control_dt_s = self.physics_dt_s * self.decimation
        self.kin = ArmKinematics(m)
        self._ctrl_ids = {}
        self._finger_qadr = {}
        for arm in ARMS:
            names = [f"{arm}_joint{j}" for j in range(1, 7)] + [f"{arm}_gripper"]
            self._ctrl_ids[arm] = np.array(
                [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names]
            )
            fingers = [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_{side}_finger")
                for side in ("left", "right")
            ]
            self._finger_qadr[arm] = tuple(int(m.jnt_qposadr[j]) for j in fingers)
        # Workspace frame W: world axes, origin on the table plane midway between
        # the arm bases (world +x already points across the table, left arm at +y).
        base = {
            a: env.data.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{a}_arm")].copy()
            for a in ARMS
        }
        mid = (base["left"] + base["right"]) / 2.0
        self.w_origin_world = np.array([mid[0], mid[1], _table_top_z(m)])
        self.arm_base_W = {a: self.world_to_W(base[a]) for a in ARMS}
        self.cameras = CameraRig(
            m,
            self.image_size,
            self.world_from_W(),
            shadow_size=self.profile.shadow_size,
            msaa_samples=self.profile.msaa_samples,
            shadows=self.profile.shadows,
            canvas=self._idle_canvas,
        )
        self._idle_canvas = None

    # Frames ----------------------------------------------------------------
    def world_to_W(self, p) -> np.ndarray:
        return np.asarray(p, dtype=float) - self.w_origin_world

    def W_to_world(self, p) -> np.ndarray:
        return np.asarray(p, dtype=float) + self.w_origin_world

    def world_from_W(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, 3] = self.w_origin_world
        return T

    def _pose_W(self, p_world, R) -> Pose:
        p = self.world_to_W(p_world)
        return Pose(tuple(float(v) for v in p), tuple(float(v) for v in mat_to_quat(R)))

    # Runner-side handles -----------------------------------------------------
    @property
    def sim(self):
        """The ABC ``MuJoCoYAMEnv`` (``model``, ``data``, ``evaluate_task``); runner side only."""
        return self._env

    @property
    def time_s(self) -> float:
        """Simulated seconds since the end of the reset settle, as in ``RobotState.time_s``."""
        return float(self._env.data.time - self._t0_s)

    @property
    def physics_steps_remaining(self) -> int:
        return max(0, self.physics_budget - self.physics_steps)

    @property
    def episode_over(self) -> bool:
        return self._over

    def evaluate(self) -> dict[str, Any]:
        """Native evaluator output, ``TaskEvalResult.to_info(squeeze=True)``."""
        result = self._env.evaluate_task()
        if result is None:
            return {"reward": 0.0, "success": False}
        return _jsonable(result.to_info(squeeze=True))

    def finish(self) -> None:
        """Mark the episode over; later ``execute`` calls step nothing."""
        self._over = True

    def paint_fingers(self, rgba: dict[str, Sequence[float]]) -> None:
        """Colour the finger meshes of each arm in ``rgba`` (arm -> RGBA in 0..1).

        A marker a real gripper can carry: it changes how the fingers look in every
        camera and nothing else. Undone at ``close`` so a pooled simulator stays clean.
        """
        m = self._env.model
        for arm, colour in rgba.items():
            if arm not in ARMS:
                raise ValueError(f"Expected arm in {list(ARMS)}, got {arm!r}")
            fingers = {
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{arm}_link_{side}_finger")
                for side in ("left", "right")
            }
            for g in range(m.ngeom):
                # Group 2 holds the visual meshes; collision geoms are not rendered.
                if m.geom_bodyid[g] in fingers and m.geom_group[g] == 2:
                    self._painted.append((g, int(m.geom_matid[g]), m.geom_rgba[g].copy()))
                    m.geom_matid[g] = -1
                    m.geom_rgba[g] = np.asarray(colour, dtype=float)

    def close(self) -> None:
        """Free the renderer; the simulator goes back to the process pool when reuse is on."""
        if self._closed:
            return
        self._closed = True
        m = self._env.model
        for g, matid, rgba in reversed(self._painted):
            m.geom_matid[g], m.geom_rgba[g] = matid, rgba
        self._painted.clear()
        if self.profile.reuse_env and fast.pool.capacity > 0:
            dirty = model_fingerprint(self._env.model) != self._model_fingerprint
            # Keep the render context (0.1-0.5 GB) only for tasks whose reset keeps the model.
            keep = self._reset_kept_model and not dirty
            canvas = self.cameras.detach_canvas() if keep else None
            self.cameras.close()
            fast.pool.give(self.abc_task, fast.IdleEnv(self._env, dirty, canvas))
        else:
            self.cameras.close()
            self._env.close()

    def scene_config(self) -> dict[str, Any]:
        """JSON record of everything needed to rebuild this initial scene."""
        env, m = self._env, self._env.model
        rnd = env._last_randomization
        record: dict[str, Any] = {
            "abc_task": self.abc_task,
            "env_task": self.env_task,
            "seed": self.seed,
            "instruction": self.instruction,
            "randomization_request": self._randomization_request,
            "randomization": None,
            "reset_settle_s": _RESET_SETTLE_S,
            "initial_state_hash": self._initial_state_hash,
            "object_lost_at_reset": bool(self._lost_objects),
            "objects_lost_at_reset": list(self._lost_objects),
            "object_moving_at_reset": bool(self._moving_objects),
            "objects_moving_at_reset": dict(self._moving_objects),
            "model": {
                "nq": int(m.nq),
                "nbody": int(m.nbody),
                "ngeom": int(m.ngeom),
                "hash": self._model_hash(),
            },
            "world_from_workspace": self.world_from_W().tolist(),
            "arm_base_W": {a: self.arm_base_W[a].tolist() for a in ARMS},
            "physics_dt_s": self.physics_dt_s,
            "control_decimation": self.decimation,
            "physics_budget": self.physics_budget,
            "image_size": list(self.image_size),
            "versions": upstream.versions(),
            "backend": {"profile": self.profile.name, "env_reused": self.env_reused},
        }
        if rnd is not None:
            record["randomization"] = _jsonable(
                {
                    "seed": rnd.seed,
                    "object_states": rnd.object_states,
                    "scale_states": rnd.scale_states,
                    "metadata": rnd.metadata,
                }
            )
        for key in ("_inhand_category", "_inhand_variant", "_inhand_side"):
            if hasattr(env, key):
                record[key.lstrip("_")] = getattr(env, key)
        return record

    def _objects_off_table(self) -> list[str]:
        """Free-joint objects more than 1 m above or 0.2 m below the table after the reset settle."""
        m, d = self._env.model, self._env.data
        lost = []
        for j in range(m.njnt):
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            # Upstream cheese_grater meshes spawn inside the table and get launched.
            z_m = float(d.qpos[m.jnt_qposadr[j] + 2]) - float(self.w_origin_world[2])
            if z_m > 1.0 or z_m < -0.2:
                lost.append(m.joint(j).name)
        return lost

    def _objects_moving(self) -> dict[str, float]:
        """Free-joint objects faster than 5 cm/s after the reset settle, with their speed in m/s."""
        m, d = self._env.model, self._env.data
        moving = {}
        for j in range(m.njnt):
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            speed_m_s = float(np.linalg.norm(d.qvel[m.jnt_dofadr[j] : m.jnt_dofadr[j] + 3]))
            if speed_m_s > _MOVING_AT_RESET_M_S:
                moving[m.joint(j).name] = round(speed_m_s, 3)
        return moving

    def _model_hash(self) -> str:
        m = self._env.model
        h = hashlib.sha256()
        arrays = (m.body_pos, m.body_quat, m.body_mass, m.geom_size, m.geom_pos, m.geom_friction)
        for arr in (*arrays, m.mesh_vert, m.qpos0):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        return h.hexdigest()[:16]

    # Contract: state and description ----------------------------------------
    def _arm_state(self, arm: str) -> ArmState:
        d = self._env.data
        q = d.qpos[self.kin.qadr[arm]].copy()
        p, R = self.kin.fk(arm, q)
        left_adr, right_adr = self._finger_qadr[arm]
        travel_m = float(d.qpos[left_adr] - d.qpos[right_adr])
        gripper = float(np.clip(travel_m / (2 * _GRIPPER_JOINT_MAX_M), 0.0, 1.0))
        width_m = max(0.0, travel_m + _PAD_GAP_CLOSED_M)
        return ArmState(self._pose_W(p, R), gripper, tuple(float(v) for v in q), width_m)

    def get_state(self) -> RobotState:
        return RobotState(
            left=self._arm_state("left"),
            right=self._arm_state("right"),
            time_s=self.time_s,
            physics_steps=int(self.physics_steps),
        )

    def info(self) -> BackendInfo:
        notes = (
            "Two 6-DoF YAM arms with parallel-jaw grippers. Workspace frame: metres, origin on "
            "the table surface midway between the arm bases, +x forward across the table, +y "
            f"toward the left arm, +z up. Arm bases at left {_fmt(self.arm_base_W['left'])}, "
            f"right {_fmt(self.arm_base_W['right'])}. The table top spans x 0.05..0.645, y "
            "-0.65..0.65. Camera 'top' is fixed above and behind the arm bases, looking forward "
            "and down at the whole table; the arms at the home pose hide parts of it. "
            "'left_wrist' and 'right_wrist' sit on the wrist on the tool -x side and look "
            "toward the fingertips at about 40 degrees from the approach axis; with "
            "top_down(0) they look back toward the bases, with top_down(pi) forward. Home pose: "
            "both arms raised in front of their bases, grippers pointing forward (+x), open. "
            "Tool frame: origin at the centre of the finger pads, 12 mm in from the fingertip "
            "ends; +z approach (out through the fingertips), +y finger closing axis. A pose "
            "rotated 180 degrees about tool z is the same grasp. Reach: pointing straight down "
            "works only for z <= 0.15 and x <= 0.5; tilt the approach axis 30..45 degrees "
            "toward +x for farther or higher targets. Targets need z >= -0.01. Gripper 1.0 = "
            "open (9.6 cm between the pads), 0.0 = closed; a gripper closed on an object stops "
            "at the object width (gripper_width_m). IK tolerance "
            f"{POS_TOL_M * 1000:.0f} mm / {math.degrees(ROT_TOL_RAD):.0f} degree. Durations "
            f"left as None follow a peak tool speed of {_MAX_TOOL_SPEED_M_S} m/s; shorter "
            "requested durations are stretched."
        )
        return BackendInfo(
            name="abc-sim/mujoco",
            cameras=tuple(CAMERAS),
            image_size=self.image_size,
            has_depth=self.enable_depth,
            physics_dt_s=self.physics_dt_s,
            control_dt_s=self.control_dt_s,
            workspace_bounds=dict(_WORKSPACE_BOUNDS_M),
            max_tool_speed_m_s=_MAX_TOOL_SPEED_M_S,
            gripper_max_width_m=GRIPPER_MAX_WIDTH_M,
            notes=notes,
            extra={
                "ik_pos_tol_m": POS_TOL_M,
                "ik_rot_tol_rad": ROT_TOL_RAD,
                "max_tool_rot_speed_rad_s": _MAX_TOOL_ROT_SPEED_RAD_S,
                "arm_base_W": {a: [float(v) for v in self.arm_base_W[a]] for a in ARMS},
                "table_extent_W": {k: list(v) for k, v in _TABLE_EXTENT_W_M.items()},
                "final_hold_s": _FINAL_HOLD_S,
                "min_tool_z_m": _MIN_TOOL_Z_M,
                "operator_notes": list(OPERATOR_NOTES),
            },
        )

    def home_waypoint(self) -> Waypoint:
        targets = {}
        for arm in ARMS:
            p, R = self.kin.fk(arm, self._home[arm])
            targets[arm] = ArmTarget(self._pose_W(p, R), 1.0)
        return Waypoint(left=targets["left"], right=targets["right"], duration_s=None)

    # Contract: cameras --------------------------------------------------------
    def render(self, camera: str, depth: bool = False) -> CameraFrame:
        if depth and not self.enable_depth:
            raise ValueError(
                "Expected enable_depth=True for a depth render, got enable_depth=False"
            )
        d = self._env.data
        return self.cameras.render(d, camera, depth=depth, time_s=self.time_s)

    def render_external(
        self, camera: str | None = None, size: tuple[int, int] = (360, 480)
    ) -> np.ndarray:
        """Third-person RGB for replay video; runner side only."""
        lookat_world = self.W_to_world([0.30, 0.0, 0.10])
        return self.cameras.render_external(
            self._env.data, camera=camera, size=size, lookat_world=lookat_world
        )

    # Physics stepping -----------------------------------------------------------
    def _apply_ctrl(self) -> None:
        d = self._env.data
        for arm in ARMS:
            ids = self._ctrl_ids[arm]
            d.ctrl[ids[:6]] = self._cmd_q[arm] + self._bias_scale * self._bias[arm]
            d.ctrl[ids[6]] = float(np.clip(self._cmd_grip[arm], 0.0, 1.0)) * _GRIPPER_JOINT_MAX_M

    def _integrate_hold(self) -> None:
        if self._bias_scale != 1.0:
            self._bias = {a: self._bias_scale * self._bias[a] for a in ARMS}
            self._bias_scale = 1.0
        qpos = self._env.data.qpos
        for arm in ARMS:
            err_rad = self._cmd_q[arm] - qpos[self.kin.qadr[arm]]
            free = np.abs(err_rad) < _HOLD_ERR_MAX_RAD
            bias = self._bias[arm] + _HOLD_KI * err_rad * free
            self._bias[arm] = np.clip(bias, -_HOLD_BIAS_MAX_RAD, _HOLD_BIAS_MAX_RAD)

    def _step_control(self, *, hold: bool = False) -> bool:
        """One charged control step; False once the budget is spent (last step may be partial)."""
        if self.physics_steps_remaining <= 0:
            return False
        if hold:
            self._integrate_hold()
        steps = min(self.decimation, self.physics_steps_remaining)
        self._apply_ctrl()
        self._env.advance_physics(steps)
        self.physics_steps += steps
        if self.on_control_step is not None:
            self.on_control_step(self)
        return self.physics_steps_remaining > 0 or steps == self.decimation

    def _advance_uncharged(self, steps: int, *, callback: bool) -> int:
        done = 0
        while done < steps:
            k = min(self.decimation, steps - done)
            self._integrate_hold()
            self._apply_ctrl()
            self._env.advance_physics(k)
            done += k
            self.unbudgeted_physics_steps += k
            if callback and self.on_control_step is not None:
                self.on_control_step(self)
        return done

    def settle(self, seconds: float) -> int:
        """Hold the commanded targets for ``seconds`` without charging the policy budget."""
        return self._advance_uncharged(
            int(round(max(0.0, seconds) / self.physics_dt_s)), callback=True
        )

    # Contract: motion -------------------------------------------------------------
    def _result(
        self, status, message, steps, completed, *, failure=None, tracking=None
    ) -> MotionResult:
        return MotionResult(
            status=status,
            message=message,
            physics_steps=int(steps),
            duration_s=float(steps * self.physics_dt_s),
            waypoints_completed=int(completed),
            state=self.get_state(),
            tracking_error=tracking or {},
            failure=failure,
        )

    def _unreachable(self, i: int, arm: str, reason: str, message: str, **extra) -> MotionResult:
        failure = {"waypoint": i, "arm": arm, "reason": reason, **extra}
        text = f"Nothing was executed. Waypoint {i}, {arm} arm: {message}"
        return self._result("unreachable", text, 0, 0, failure=failure)

    def _solve_target(self, i: int, arm: str, target: Pose, q_seed: np.ndarray):
        """IK for one target; returns ``(q, None)`` or ``(None, unreachable MotionResult)``."""
        try:
            p_W = np.asarray(target.position, dtype=float).reshape(3)
            R = quat_to_mat(target.quat)
        except (TypeError, ValueError) as exc:
            return None, self._unreachable(i, arm, "invalid_target", f"invalid pose ({exc}).")
        target_position = [float(v) for v in p_W]
        if not np.all(np.isfinite(p_W)):
            return None, self._unreachable(
                i,
                arm,
                "invalid_target",
                "position must be finite.",
                target_position=target_position,
            )
        if p_W[2] < _MIN_TOOL_Z_M:
            return None, self._unreachable(
                i,
                arm,
                "below_table",
                f"target {_fmt(p_W)} is {-p_W[2] * 100:.1f} cm below the table surface "
                f"(z must be >= {_MIN_TOOL_Z_M} m).",
                target_position=target_position,
                nearest_reachable_position=[target_position[0], target_position[1], 0.0],
            )
        p_world = self.W_to_world(p_W)
        r = self.kin.solve(arm, p_world, R, q_seed, self._home[arm])
        if r.ok:
            return r.q, None
        reach = self.kin.solve(arm, p_world, None, q_seed, self._home[arm])
        if not reach.ok:
            near = self.world_to_W(reach.pos)
            gap_m = float(np.linalg.norm(near - p_W))
            dist_m = float(np.linalg.norm(p_W - self.arm_base_W[arm]))
            message = (
                f"position {_fmt(p_W)} is out of reach ({dist_m:.2f} m from the arm base); the "
                f"closest reachable point in that direction is {_fmt(near)}, {gap_m * 100:.1f} cm away."
            )
            return None, self._unreachable(
                i,
                arm,
                "out_of_reach",
                message,
                target_position=target_position,
                position_error_m=round(gap_m, 4),
                nearest_reachable_position=[round(float(v), 4) for v in near],
            )
        limits = [self.kin.joint_names[arm][j].split("_", 1)[1] for j in r.at_limit]
        at_limit = f"; joint(s) {', '.join(limits)} at their limit" if limits else ""
        message = (
            f"position {_fmt(p_W)} is reachable but not with the requested orientation (best "
            f"attempt is off by {math.degrees(r.rot_err_rad):.0f} degrees and "
            f"{r.pos_err_m * 100:.1f} cm{at_limit}). Try another orientation (for high or far "
            "targets, tilt the approach axis toward +x instead of pointing straight down) or a "
            "lower, closer position. Rotating 180 degrees about the tool z axis gives the same grasp."
        )
        return None, self._unreachable(
            i,
            arm,
            "joint_limit" if limits else "orientation_unreachable",
            message,
            target_position=target_position,
            position_error_m=round(r.pos_err_m, 4),
            orientation_error_deg=round(math.degrees(r.rot_err_rad), 2),
            nearest_reachable_position=[round(float(v), 4) for v in self.world_to_W(r.pos)],
            joints_at_limit=limits,
        )

    def _min_duration_s(self, q0: dict, q1: dict, g0: dict, g1: dict) -> float:
        T = _MIN_SEGMENT_S
        for arm in ARMS:
            dq = np.abs(q1[arm] - q0[arm])
            if np.any(dq > 1e-9):
                T = max(T, float(np.max(MIN_JERK_PEAK * dq / _MAX_JOINT_SPEED_RAD_S)))
                length_m, angle_rad = self.kin.path_length(arm, q0[arm], q1[arm])
                T = max(T, MIN_JERK_PEAK * length_m / _MAX_TOOL_SPEED_M_S)
                T = max(T, MIN_JERK_PEAK * angle_rad / _MAX_TOOL_ROT_SPEED_RAD_S)
            T = max(T, _GRIPPER_FULL_STROKE_S * abs(g1[arm] - g0[arm]))
        return T

    def _plan(self, waypoints: list[Waypoint], notes: list[str]):
        """Joint-space segments ``(q0, q1, g0, g1, n_ctrl)`` or an unreachable MotionResult."""
        plan = []
        q_prev = {a: self._cmd_q[a].copy() for a in ARMS}
        g_prev = dict(self._cmd_grip)
        for i, wp in enumerate(waypoints):
            q_next = {a: q_prev[a].copy() for a in ARMS}
            g_next = dict(g_prev)
            for arm in ARMS:
                target: ArmTarget | None = getattr(wp, arm)
                if target is None:
                    continue
                if target.pose is not None:
                    q, failure = self._solve_target(i, arm, target.pose, q_prev[arm])
                    if failure is not None:
                        return failure
                    q_next[arm] = q
                if target.gripper is not None:
                    g = float(target.gripper)
                    if not math.isfinite(g):
                        message = "gripper must be a number in [0, 1]."
                        return self._unreachable(i, arm, "invalid_gripper", message)
                    if not 0.0 <= g <= 1.0:
                        notes.append(f"waypoint {i}: {arm} gripper {g:.2f} clipped to [0, 1]")
                    g_next[arm] = float(np.clip(g, 0.0, 1.0))
            T_min = self._min_duration_s(q_prev, q_next, g_prev, g_next)
            T = T_min if wp.duration_s is None else float(wp.duration_s)
            if not math.isfinite(T) or T < T_min:
                if wp.duration_s is not None:
                    notes.append(
                        f"waypoint {i}: duration stretched from {wp.duration_s:.2f} s to {T_min:.2f} s"
                    )
                T = T_min
            elif T > _MAX_SEGMENT_S:
                notes.append(f"waypoint {i}: duration capped at {_MAX_SEGMENT_S:.0f} s")
                T = _MAX_SEGMENT_S
            n_ctrl = max(1, math.ceil(T / self.control_dt_s - 1e-9))
            plan.append((q_prev, q_next, g_prev, g_next, n_ctrl))
            q_prev, g_prev = q_next, g_next
        return plan

    # ------------------------------------------------------------------ kinematics queries
    # Plan only: nothing moves, no time passes, the budget is not charged. Robot geometry
    # (joints, limits, the tool point), never the scene.
    def solve_ik(self, arm: str, pose: Pose) -> dict[str, Any]:
        """Joint angles that put ``arm``'s grasp point at ``pose`` (W), seeded from its
        commanded joints, or why none exist (the same reasons ``execute`` reports)."""
        if arm not in ARMS:
            raise ValueError(f"Expected arm in {list(ARMS)}, got {arm!r}")
        q, failure = self._solve_target(0, arm, pose, self._cmd_q[arm].copy())
        if failure is None:
            return {"ok": True, "joints": [float(v) for v in q], "reason": None, "message": "ok"}
        f = dict(failure.failure or {})
        keys = (
            "position_error_m",
            "orientation_error_deg",
            "joints_at_limit",
            "nearest_reachable_position",
        )
        message = failure.message.split(": ", 1)[-1] if failure.message else ""
        return {
            "ok": False,
            "joints": None,
            "reason": f.get("reason"),
            "message": message,
            **{k: f[k] for k in keys if k in f},
        }

    def _joints(self, arm: str, joints: Any) -> np.ndarray:
        if arm not in ARMS:
            raise ValueError(f"Expected arm in {list(ARMS)}, got {arm!r}")
        q = np.asarray(joints, dtype=float).reshape(-1)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError(f"Expected 6 finite joint angles (rad), got {joints!r}")
        return q

    def forward_kinematics(self, arm: str, joints: Any) -> Pose:
        """The grasp-point pose (W) for ``arm`` at ``joints``."""
        p, R = self.kin.fk(arm, self._joints(arm, joints))
        return Pose(
            tuple(float(v) for v in self.world_to_W(p)), tuple(float(v) for v in mat_to_quat(R))
        )

    def joint_limits(self, arm: str) -> tuple[list[float], list[float]]:
        """Usable joint range (rad) of ``arm``, the planner's safety margin included."""
        if arm not in ARMS:
            raise ValueError(f"Expected arm in {list(ARMS)}, got {arm!r}")
        return [float(v) for v in self.kin.lo[arm]], [float(v) for v in self.kin.hi[arm]]

    def kinematic_quality(self, arm: str, joints: Any) -> dict[str, Any]:
        """How well-conditioned ``joints`` are: position manipulability sqrt(det(J J^T)) (m^3,
        0 at a singularity), the smallest singular value of the position Jacobian (m/rad), and
        the margin to the nearest joint limit (rad, which joint)."""
        q = self._joints(arm, joints)
        p, _ = self.kin.fk(arm, q)
        J = self.kin._jacobian(arm, p)[:3]
        sv = np.linalg.svd(J, compute_uv=False)
        lo, hi = self.kin.lo[arm], self.kin.hi[arm]
        margin = np.minimum(q - lo, hi - q)
        j = int(np.argmin(margin))
        return {
            "manipulability": float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0))),
            "min_singular_value": float(sv[-1]),
            "limit_margin_rad": float(margin[j]),
            "closest_limit_joint": self.kin.joint_names[arm][j].split("_", 1)[1],
        }

    def execute_joints(
        self, arm: str, joints: Any, gripper: float | None = None, duration: float | None = None
    ) -> MotionResult:
        """Move ``arm`` straight in joint space to ``joints`` (the other arm holds)."""
        if self._closed:
            raise RuntimeError("Expected an open backend, got a closed one")
        if self._over:
            return self._result("episode_over", "The episode is over; nothing was executed.", 0, 0)
        if self.physics_steps_remaining <= 0:
            return self._result(
                "budget_exhausted", "The motion budget is spent; nothing was executed.", 0, 0
            )
        q = self._joints(arm, joints)
        lo, hi = self.kin.lo[arm], self.kin.hi[arm]
        bad = [
            self.kin.joint_names[arm][j].split("_", 1)[1]
            for j in range(6)
            if not lo[j] <= q[j] <= hi[j]
        ]
        if bad:
            return self._unreachable(
                0,
                arm,
                "joint_limit",
                f"joint(s) {', '.join(bad)} outside their range.",
                joints_at_limit=bad,
            )
        q_prev = {a: self._cmd_q[a].copy() for a in ARMS}
        g_prev = dict(self._cmd_grip)
        q_next = {**q_prev, arm: q}
        g_next = dict(g_prev)
        if gripper is not None:
            g_next[arm] = float(np.clip(float(gripper), 0.0, 1.0))
        T = self._min_duration_s(q_prev, q_next, g_prev, g_next)
        notes: list[str] = []
        if duration is not None:
            if float(duration) < T:
                notes.append(
                    f"waypoint 0: duration stretched from {float(duration):.2f} s to {T:.2f} s"
                )
            T = min(max(T, float(duration)), _MAX_SEGMENT_S)
        n_ctrl = max(1, math.ceil(T / self.control_dt_s - 1e-9))
        return self._run_plan([(q_prev, q_next, g_prev, g_next, n_ctrl)], notes)

    def check(self, waypoints: Sequence[Waypoint]) -> MotionResult:
        """Plan ``waypoints`` from the commanded pose without moving or charging the budget.

        Returns ``ok`` with the planned duration or the ``unreachable`` result that
        ``execute`` would return; ``physics_steps`` is always 0. Runner side until the
        contract exposes it to cells.
        """
        if self._closed:
            raise RuntimeError("Expected an open backend, got a closed one")
        waypoints = [Waypoint.from_dict(w) if isinstance(w, dict) else w for w in waypoints]
        notes: list[str] = []
        plan = self._plan(waypoints, notes)
        if isinstance(plan, MotionResult):
            return plan
        duration_s = sum(n_ctrl for *_, n_ctrl in plan) * self.control_dt_s
        message = " ".join(
            [f"Reachable: {len(plan)} waypoint(s), {duration_s:.2f} s planned; nothing executed."]
            + ([("; ".join(notes)) + "."] if notes else [])
        )
        return self._result("ok", message, 0, 0)

    def set_execution_offset(self, sigma_m: float, seed: int) -> None:
        """Offset each later move's arm targets by N(0, sigma) per horizontal axis (clipped at 2.5
        sigma), one draw per arm and call, seeded per episode; ``execution_offsets`` logs them."""
        self.execution_offset_m = float(sigma_m)
        self._offset_rng = np.random.default_rng([int(seed), 104729])

    def _offset_waypoints(self, waypoints: list[Waypoint]) -> list[Waypoint]:
        sigma = self.execution_offset_m
        moving = [a for a in ARMS if any(getattr(w, a) and getattr(w, a).pose for w in waypoints)]
        if sigma <= 0 or self._offset_rng is None or not moving:
            return waypoints
        shift = {}
        for arm in moving:
            d = np.clip(self._offset_rng.normal(0.0, sigma, 2), -2.5 * sigma, 2.5 * sigma)
            shift[arm] = (float(d[0]), float(d[1]))
            self.execution_offsets.append(shift[arm])
        out = []
        for w in waypoints:
            kw = {}
            for arm in moving:
                t = getattr(w, arm)
                if t is not None and t.pose is not None:
                    p = t.pose.position
                    pose = dataclasses.replace(
                        t.pose, position=(p[0] + shift[arm][0], p[1] + shift[arm][1], p[2])
                    )
                    kw[arm] = dataclasses.replace(t, pose=pose)
            out.append(dataclasses.replace(w, **kw))
        return out

    def execute(self, waypoints: Sequence[Waypoint]) -> MotionResult:
        if self._closed:
            raise RuntimeError("Expected an open backend, got a closed one")
        if self._over:
            return self._result("episode_over", "The episode is over; nothing was executed.", 0, 0)
        if self.physics_steps_remaining <= 0:
            return self._result(
                "budget_exhausted", "The motion budget is spent; nothing was executed.", 0, 0
            )
        waypoints = [Waypoint.from_dict(w) if isinstance(w, dict) else w for w in waypoints]
        if not waypoints:
            return self._result("ok", "No waypoints given; nothing was executed.", 0, 0)
        shifted = self._offset_waypoints(waypoints)
        notes: list[str] = []
        plan = self._plan(shifted, notes)
        if isinstance(plan, MotionResult) and shifted is not waypoints:
            # The offset models where an arm ends, never a refusal: a shifted target the planner
            # cannot reach is planned as commanded instead.
            notes = []
            exact = self._plan(waypoints, notes)
            if not isinstance(exact, MotionResult):
                self.execution_offset_fallbacks += 1
                plan = exact
        if isinstance(plan, MotionResult):
            return plan
        return self._run_plan(plan, notes)

    def _run_plan(self, plan: list, notes: list[str]) -> MotionResult:
        """Step the simulator through joint-space segments ``(q0, q1, g0, g1, n_ctrl)``."""
        t_wall = time.perf_counter()
        steps0 = self.physics_steps
        completed, exhausted = 0, False
        for q0, q1, g0, g1, n_ctrl in plan:
            for k in range(1, n_ctrl + 1):
                s = min_jerk(k / n_ctrl)
                if completed == 0:
                    self._bias_scale = 1.0 - s  # fade out the previous hold bias
                self._cmd_q = {a: q0[a] + s * (q1[a] - q0[a]) for a in ARMS}
                self._cmd_grip = {a: g0[a] + s * (g1[a] - g0[a]) for a in ARMS}
                if not self._step_control():
                    exhausted = True
                    break
            if exhausted:
                break
            completed += 1
        if not exhausted:
            self._bias = {a: np.zeros(6) for a in ARMS}
            self._bias_scale = 1.0
            for _ in range(round(_FINAL_HOLD_S / self.control_dt_s)):
                if not self._step_control(hold=True):
                    exhausted = True
                    break
        steps = self.physics_steps - steps0
        self.motion_wall_time_s += time.perf_counter() - t_wall
        self.motion_sim_time_s += steps * self.physics_dt_s

        tracking, warnings = self._tracking()
        duration_s = steps * self.physics_dt_s
        if exhausted:
            message = (
                f"Motion budget spent after {duration_s:.2f} s; {completed} of {len(plan)} "
                "waypoint(s) completed. The robot stopped where it was."
            )
            return self._result("budget_exhausted", message, steps, completed, tracking=tracking)
        message = " ".join(
            [f"Executed {completed} waypoint(s) in {duration_s:.2f} s."]
            + ([("; ".join(notes)) + "."] if notes else [])
            + warnings
        )
        return self._result("ok", message, steps, completed, tracking=tracking)

    def _tracking(self) -> tuple[dict[str, dict[str, float]], list[str]]:
        """Commanded-versus-measured tool error per arm and plain-language warnings."""
        qpos = self._env.data.qpos
        errors, warnings = {}, []
        for arm in ARMS:
            p_cmd, R_cmd = self.kin.fk(arm, self._cmd_q[arm])
            p_meas, R_meas = self.kin.fk(arm, qpos[self.kin.qadr[arm]].copy())
            pos_m, rot_rad = float(np.linalg.norm(p_cmd - p_meas)), rot_angle(R_cmd, R_meas)
            errors[arm] = {"pos_m": round(pos_m, 5), "rot_rad": round(rot_rad, 5)}
            if pos_m > _BLOCKED_POS_M or rot_rad > _BLOCKED_ROT_RAD:
                warnings.append(
                    f"The {arm} arm is {pos_m * 100:.1f} cm / {math.degrees(rot_rad):.0f} degrees "
                    "away from its commanded pose (probably blocked by contact)."
                )
            state = self._arm_state(arm)
            if state.gripper - self._cmd_grip[arm] > 0.05:
                warnings.append(
                    f"The {arm} gripper was commanded to {self._cmd_grip[arm]:.2f} but stopped at "
                    f"{state.gripper:.2f} ({state.gripper_width_m * 100:.1f} cm between the "
                    "fingers): something is between the fingers."
                )
        return errors, warnings


def _table_top_z(m: mujoco.MjModel) -> float:
    """World z of the table surface: the ``table_plane`` geom, else the top of ``table_collision``."""
    plane = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_plane")
    if plane >= 0:
        return float(m.geom_pos[plane][2])
    # conveyor_pick has only the 5 mm collision box; its top face is the same plane (z 0.75).
    box = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_collision")
    if box >= 0:
        return float(m.geom_pos[box][2] + m.geom_size[box][2])
    raise ValueError("Expected geom 'table_plane' or 'table_collision' in the model, got neither")


def _accepts(fn: Callable, name: str) -> bool:
    return name in inspect.signature(fn).parameters


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return repr(x)
