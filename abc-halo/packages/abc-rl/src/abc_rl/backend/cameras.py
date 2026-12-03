"""Calibrated RGB-D rendering of the ABC cameras and a third-person replay view."""

from __future__ import annotations

import ctypes
import math
import threading

import mujoco
import numpy as np
from abc_harness.contract import CameraFrame
from mujoco.rendering.classic import gl_context

#: our camera ids -> ABC camera names
CAMERAS = {"top": "top", "left_wrist": "left", "right_wrist": "right"}

# MuJoCo cameras look along -z with +y up; OpenCV looks along +z with +y down.
_MJ_TO_CV = np.diag([1.0, -1.0, -1.0])
_MAX_GEOM = 10_000  # mujoco.Renderer's default scene capacity


def _release_freed_heap() -> None:
    """Return freed heap pages to the OS; software GL frees hundreds of MB per context."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not glibc
        pass


class _Canvas:
    """One GL context and ``MjrContext`` that renders every image size and the depth pass.

    ``mujoco.Renderer`` allocates a context per instance with the model's full offscreen
    buffer (1920x1080, 16x multisampled in the ABC scenes) and its shadow map, about
    0.4-0.5 GB each under software GL. Rendering a smaller viewport of one buffer sized
    to the largest request gives the same pixels. ``shadow_size`` and ``msaa_samples``
    override the scene's ``<quality>`` values (fidelity trade, see ``abc_rl.fast``).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        size_hw: tuple[int, int],
        *,
        shadow_size: int | None = None,
        msaa_samples: int | None = None,
        shadows: bool = True,
    ):
        self.model = model
        self.size_hw = size_hw
        self.quality = {
            "shadow_size": shadow_size,
            "msaa_samples": msaa_samples,
            "shadows": shadows,
        }
        # A GL context is current on one thread; it is reused only on the thread that made it.
        self.thread_id = threading.get_ident()
        vis = model.vis
        saved = (vis.global_.offwidth, vis.global_.offheight)
        saved_quality = (vis.quality.shadowsize, vis.quality.offsamples)
        vis.global_.offwidth, vis.global_.offheight = size_hw[1], size_hw[0]
        if shadow_size is not None:
            vis.quality.shadowsize = int(shadow_size)
        if msaa_samples is not None:
            vis.quality.offsamples = int(msaa_samples)
        self._gl = None
        try:
            if gl_context.GLContext is not None:
                self._gl = gl_context.GLContext(size_hw[1], size_hw[0])
                self._gl.make_current()
            self._ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
        finally:
            # The buffer sizes are read only when the context is created; leave the model as it was.
            vis.global_.offwidth, vis.global_.offheight = saved
            vis.quality.shadowsize, vis.quality.offsamples = saved_quality
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, self._ctx)
        self._ctx.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
        self.scene = mujoco.MjvScene(model=model, maxgeom=_MAX_GEOM)
        # Scene flags persist across mjv_updateScene, so this holds for every frame.
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = bool(shadows)
        self._option = mujoco.MjvOption()

    def fits(self, size_hw: tuple[int, int]) -> bool:
        return size_hw[0] <= self.size_hw[0] and size_hw[1] <= self.size_hw[1]

    def update_scene(self, data: mujoco.MjData, camera: mujoco.MjvCamera) -> None:
        mujoco.mjv_updateScene(
            self.model,
            data,
            self._option,
            None,
            camera,
            mujoco.mjtCatBit.mjCAT_ALL.value,
            self.scene,
        )

    def render_rgb(self, size_hw: tuple[int, int]) -> np.ndarray:
        """RGB of the current scene, exactly as ``mujoco.Renderer.render``."""
        rect = self._begin(size_hw)
        mujoco.mjr_render(rect, self.scene, self._ctx)
        rgb = np.empty((size_hw[0], size_hw[1], 3), dtype=np.uint8)
        mujoco.mjr_readPixels(rgb, None, rect, self._ctx)
        return np.flipud(rgb).copy() if self._gl is not None else rgb

    def render_depth(self, size_hw: tuple[int, int]) -> np.ndarray:
        """Depth in metres of the current scene, exactly as ``mujoco.Renderer`` in depth mode.

        The depth pass draws with segmentation colours, as ``mujoco.Renderer`` does; the
        depth buffer of the lit pass differs (reflections), so it is not reused.
        """
        flags = self.scene.flags.copy()
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
        self.scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True
        try:
            rect = self._begin(size_hw)
            mujoco.mjr_render(rect, self.scene, self._ctx)
            raw = np.empty(size_hw, dtype=np.float32)
            mujoco.mjr_readPixels(None, raw, rect, self._ctx)
        finally:
            np.copyto(self.scene.flags, flags)
        # Same float32/float64 sequence as mujoco.Renderer, so the metres are bit-identical.
        extent = self.model.stat.extent
        zfar = np.float32(self.model.vis.map.zfar * extent)
        znear = np.float32(self.model.vis.map.znear * extent)
        c_coef = -(zfar + znear) / (zfar - znear)
        d_coef = -(np.float32(2) * zfar * znear) / (zfar - znear)
        c_coef = np.float32(-0.5) * c_coef - np.float32(0.5)
        d_coef = np.float32(-0.5) * d_coef
        depth_m = (d_coef / (raw.astype(np.float64) + c_coef)).astype(np.float32)
        return np.flipud(depth_m).copy() if self._gl is not None else depth_m

    def _begin(self, size_hw: tuple[int, int]) -> mujoco.MjrRect:
        if not self.fits(size_hw):
            raise ValueError(f"Expected an image within {self.size_hw}, got {size_hw}")
        if self._gl is not None:
            self._gl.make_current()
        return mujoco.MjrRect(0, 0, size_hw[1], size_hw[0])

    def close(self) -> None:
        if self._gl is not None:
            self._gl.free()
            self._gl = None
        if self._ctx is not None:
            self._ctx.free()
            self._ctx = None


class CameraRig:
    """Rendering for one model; owned by exactly one backend.

    The GL context is created on the first render and sized to the largest image
    requested so far (recreated if a larger one is asked for later).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        image_size: tuple[int, int],
        world_from_w: np.ndarray,
        *,
        shadow_size: int | None = None,
        msaa_samples: int | None = None,
        shadows: bool = True,
        canvas: _Canvas | None = None,
    ):
        self.model = model
        self.image_size = image_size
        self._w_from_world = np.linalg.inv(world_from_w)
        self._quality = {
            "shadow_size": shadow_size,
            "msaa_samples": msaa_samples,
            "shadows": shadows,
        }
        self._canvas: _Canvas | None = None
        if (
            canvas is not None
            and canvas.model is model
            and canvas.quality == self._quality
            and canvas.thread_id == threading.get_ident()
        ):
            self._canvas = canvas
        elif canvas is not None:
            canvas.close()
        self._cam_ids = {}
        for cam, name in CAMERAS.items():
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid < 0:
                raise ValueError(f"Camera {name!r} not found in model")
            self._cam_ids[cam] = cid
        # The booth walls (far end, both sides) block any view from outside the booth.
        self._wall_geoms = {g for g in range(model.ngeom) if "wall" in (model.geom(g).name or "")}

    def close(self) -> None:
        if self._canvas is not None:
            self._canvas.close()
            self._canvas = None
            _release_freed_heap()

    def detach_canvas(self) -> _Canvas | None:
        """Hand the render context to the caller (for the next episode on the same model)."""
        canvas, self._canvas = self._canvas, None
        return canvas

    def _canvas_for(self, size_hw: tuple[int, int]) -> _Canvas:
        if self._canvas is not None and not self._canvas.fits(size_hw):
            grown = (
                max(size_hw[0], self._canvas.size_hw[0]),
                max(size_hw[1], self._canvas.size_hw[1]),
            )
            self.close()
            size_hw = grown
        if self._canvas is None:
            size_hw = (max(size_hw[0], self.image_size[0]), max(size_hw[1], self.image_size[1]))
            self._canvas = _Canvas(self.model, size_hw, **self._quality)
        return self._canvas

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

    @staticmethod
    def _fixed_camera(cid: int) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = cid
        return cam

    def render(
        self, data: mujoco.MjData, camera: str, *, depth: bool, time_s: float
    ) -> CameraFrame:
        """Render one camera; depth is metres along the optical axis."""
        if camera not in CAMERAS:
            raise ValueError(f"Unknown camera {camera!r}; expected one of {list(CAMERAS)}")
        self.sync(self.model, data)
        canvas = self._canvas_for(self.image_size)
        canvas.update_scene(data, self._fixed_camera(self._cam_ids[camera]))
        rgb = canvas.render_rgb(self.image_size)
        depth_m = canvas.render_depth(self.image_size) if depth else None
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
        size_hw = (int(size[0]), int(size[1]))
        canvas = self._canvas_for(size_hw)
        if camera is not None:
            cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if cid < 0:
                names = [self.model.cam(i).name for i in range(self.model.ncam)]
                raise ValueError(f"Unknown scene camera {camera!r}; expected one of {names}")
            canvas.update_scene(data, self._fixed_camera(cid))
            return canvas.render_rgb(size_hw)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat_world
        cam.distance = 1.5
        cam.azimuth = 160.0  # behind the far table edge, slightly to the robot's left
        cam.elevation = -30.0
        canvas.update_scene(data, cam)
        for i in range(canvas.scene.ngeom):
            g = canvas.scene.geoms[i]
            if g.objtype == int(mujoco.mjtObj.mjOBJ_GEOM) and g.objid in self._wall_geoms:
                g.rgba[3] = 0.0
        return canvas.render_rgb(size_hw)
