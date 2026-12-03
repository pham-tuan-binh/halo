"""Calibrated RGB-D rendering of the ABC cameras and a third-person replay view."""

from __future__ import annotations

import math

import mujoco
import numpy as np
from abc_harness.contract import CameraFrame

#: our camera ids -> ABC camera names
CAMERAS = {"top": "top", "left_wrist": "left", "right_wrist": "right"}

# MuJoCo cameras look along -z with +y up; OpenCV looks along +z with +y down.
_MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


class CameraRig:
    """Renderers for one model; owned by exactly one backend."""

    def __init__(
        self, model: mujoco.MjModel, image_size: tuple[int, int], world_from_w: np.ndarray
    ):
        self.model = model
        self.image_size = image_size
        self._w_from_world = np.linalg.inv(world_from_w)
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._depth_renderer: mujoco.Renderer | None = None
        self._cam_ids = {}
        for cam, name in CAMERAS.items():
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid < 0:
                raise ValueError(f"Camera {name!r} not found in model")
            self._cam_ids[cam] = cid
        # The booth walls (far end, both sides) block any view from outside the booth.
        self._wall_geoms = {g for g in range(model.ngeom) if "wall" in (model.geom(g).name or "")}

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        if self._depth_renderer is not None:
            self._depth_renderer.close()
        self._renderers.clear()
        self._depth_renderer = None

    def _renderer(self, size: tuple[int, int]) -> mujoco.Renderer:
        if size not in self._renderers:
            self._renderers[size] = mujoco.Renderer(self.model, height=size[0], width=size[1])
        return self._renderers[size]

    @staticmethod
    def sync(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Recompute body and camera poses from qpos without touching dynamics state.

        After ``mj_step`` the poses in ``data`` lag qpos by one physics step.
        """
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_camlight(model, data)

    def calibration(self, data: mujoco.MjData, camera: str) -> tuple[tuple[float, ...], np.ndarray]:
        """Intrinsics ``(fx, fy, cx, cy)`` in px and the 4x4 camera-to-workspace transform."""
        cid = self._cam_ids[camera]
        h_px, w_px = self.image_size
        fovy_rad = math.radians(float(self.model.cam_fovy[cid]))
        f_px = (h_px / 2.0) / math.tan(fovy_rad / 2.0)
        # Pixel centres sit at integer coordinates, so the image centre is (W-1)/2.
        intrinsics = (f_px, f_px, (w_px - 1) / 2.0, (h_px - 1) / 2.0)
        world_from_cam = np.eye(4)
        world_from_cam[:3, :3] = data.cam_xmat[cid].reshape(3, 3) @ _MJ_TO_CV
        world_from_cam[:3, 3] = data.cam_xpos[cid]
        return intrinsics, self._w_from_world @ world_from_cam

    def render(
        self, data: mujoco.MjData, camera: str, *, depth: bool, time_s: float
    ) -> CameraFrame:
        """Render one camera; depth is metres along the optical axis."""
        if camera not in CAMERAS:
            raise ValueError(f"Unknown camera {camera!r}; expected one of {list(CAMERAS)}")
        self.sync(self.model, data)
        r = self._renderer(self.image_size)
        r.update_scene(data, camera=CAMERAS[camera])
        rgb = r.render().copy()
        depth_m = None
        if depth:
            if self._depth_renderer is None:
                h_px, w_px = self.image_size
                self._depth_renderer = mujoco.Renderer(self.model, height=h_px, width=w_px)
                self._depth_renderer.enable_depth_rendering()
            self._depth_renderer.update_scene(data, camera=CAMERAS[camera])
            depth_m = self._depth_renderer.render().astype(np.float32).copy()
        intrinsics, cam_to_workspace = self.calibration(data, camera)
        return CameraFrame(
            camera=camera,
            rgb=rgb,
            time_s=time_s,
            intrinsics=intrinsics,
            cam_to_workspace=cam_to_workspace,
            depth=depth_m,
        )

    def render_external(
        self,
        data: mujoco.MjData,
        *,
        camera: str | None,
        size: tuple[int, int],
        lookat_world: np.ndarray,
    ) -> np.ndarray:
        """Third-person RGB for replay; ``camera=None`` is a free camera at the far table end."""
        self.sync(self.model, data)
        r = self._renderer((int(size[0]), int(size[1])))
        if camera is not None:
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
                names = [self.model.cam(i).name for i in range(self.model.ncam)]
                raise ValueError(f"Unknown scene camera {camera!r}; expected one of {names}")
            r.update_scene(data, camera=camera)
            return r.render().copy()
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat_world
        cam.distance = 1.5
        cam.azimuth = 160.0  # behind the far table edge, slightly to the robot's left
        cam.elevation = -30.0
        r.update_scene(data, camera=cam)
        for i in range(r.scene.ngeom):
            g = r.scene.geoms[i]
            if g.objtype == int(mujoco.mjtObj.mjOBJ_GEOM) and g.objid in self._wall_geoms:
                g.rgba[3] = 0.0
        return r.render().copy()
