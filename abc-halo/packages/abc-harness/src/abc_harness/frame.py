"""Camera frame with pixel and workspace geometry helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from . import contract as C


class Frame:
    """A camera image plus calibration.

    `rgb` (H, W, 3) uint8; `depth` (H, W) float32 metres along the optical
    axis or `None`; `intrinsics` (fx, fy, cx, cy); `cam_to_workspace` 4x4
    (OpenCV camera axes: +x right, +y down, +z forward).  Pixel `(u, v)` =
    (column, row) from the top-left corner.  All helpers accept scalars or
    equally-shaped arrays.
    """

    def __init__(
        self,
        camera: str,
        rgb: np.ndarray,
        intrinsics: Sequence[float],
        cam_to_workspace: Any,
        depth: np.ndarray | None = None,
        time_s: float = 0.0,
    ):
        self.camera = str(camera)
        self.rgb = rgb
        self.depth = depth
        self.intrinsics = tuple(float(v) for v in intrinsics)
        self.cam_to_workspace = np.asarray(cam_to_workspace, dtype=float).reshape(4, 4)
        self.time_s = float(time_s)

    @staticmethod
    def from_camera_frame(f: C.CameraFrame) -> Frame:
        return Frame(f.camera, f.rgb, f.intrinsics, f.cam_to_workspace, f.depth, f.time_s)

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def camera_position(self) -> np.ndarray:
        """Camera optical centre in W."""
        return self.cam_to_workspace[:3, 3].copy()

    def meta(self) -> dict:
        return {
            "camera": self.camera,
            "time_s": self.time_s,
            "height": self.height,
            "width": self.width,
            "intrinsics": list(self.intrinsics),
            "cam_to_workspace": self.cam_to_workspace.tolist(),
            "has_depth": self.depth is not None,
        }

    def ray(self, u: Any, v: Any) -> tuple[np.ndarray, np.ndarray]:
        """(origin, unit direction) in W of the viewing ray through pixel (u, v)."""
        fx, fy, cx, cy = self.intrinsics
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        d_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u + v)], axis=-1)
        d = d_cam @ self.cam_to_workspace[:3, :3].T
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        return self.camera_position, d

    def pixel_to_world(self, u: Any, v: Any, z: Any = 0.0) -> np.ndarray:
        """W point where the ray through pixel (u, v) meets the plane at height `z` m.

        Returns (..., 3), NaN where the ray does not hit the plane in front of the camera.
        """
        fx, fy, cx, cy = self.intrinsics
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        d_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u + v)], axis=-1)
        d = d_cam @ self.cam_to_workspace[:3, :3].T
        o = self.cam_to_workspace[:3, 3]
        z = np.asarray(z, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (z - o[2]) / d[..., 2]
        s = np.where((s > 0) & np.isfinite(s), s, np.nan)
        return o + d * s[..., None]

    def deproject(self, u: Any, v: Any) -> np.ndarray:
        """W point seen at pixel (u, v) from the depth image, rounded to whole pixels.

        Needs `robot.look(camera, depth=True)`. Returns (..., 3), NaN where depth is invalid.
        """
        if self.depth is None:
            raise ValueError(
                f"Expected a frame with depth, got none from camera {self.camera!r}; call robot.look(camera, depth=True) or use pixel_to_world"
            )
        fx, fy, cx, cy = self.intrinsics
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        ui = np.clip(np.rint(u).astype(int), 0, self.width - 1)
        vi = np.clip(np.rint(v).astype(int), 0, self.height - 1)
        dep = np.asarray(self.depth, dtype=float)[vi, ui]
        dep = np.where((dep > 0) & np.isfinite(dep), dep, np.nan)
        p_cam = np.stack([(u - cx) / fx * dep, (v - cy) / fy * dep, dep], axis=-1)
        return p_cam @ self.cam_to_workspace[:3, :3].T + self.cam_to_workspace[:3, 3]

    def project(self, xyz: Any) -> Any:
        """Pixel (u, v) of W point(s): (3,) -> (u, v) floats, (N, 3) -> (N, 2).

        NaN for points behind the camera; points may fall outside the image.
        """
        p = np.asarray(xyz, dtype=float)
        T = self.cam_to_workspace
        pc = (p - T[:3, 3]) @ T[:3, :3]
        fx, fy, cx, cy = self.intrinsics
        with np.errstate(divide="ignore", invalid="ignore"):
            zc = np.where(pc[..., 2] > 1e-9, pc[..., 2], np.nan)
            u = fx * pc[..., 0] / zc + cx
            v = fy * pc[..., 1] / zc + cy
        if p.ndim == 1:
            return (float(u), float(v))
        return np.stack([u, v], axis=-1)

    def __repr__(self) -> str:
        d = "none" if self.depth is None else f"{self.depth.shape[1]}x{self.depth.shape[0]}"
        return f"Frame(camera={self.camera!r}, rgb={self.width}x{self.height}, depth={d}, time_s={self.time_s:.2f})"


class CameraImage:
    """An RGB camera image without calibration: what the ``minimal`` profile's `look` returns.

    `rgb` (H, W, 3) uint8; pixel `(u, v)` = (column, row) from the top-left corner.
    """

    def __init__(self, camera: str, rgb: np.ndarray, time_s: float = 0.0):
        self.camera = str(camera)
        self.rgb = rgb
        self.time_s = float(time_s)

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    def meta(self) -> dict:
        return {
            "camera": self.camera,
            "time_s": self.time_s,
            "height": self.height,
            "width": self.width,
        }

    def __repr__(self) -> str:
        return f"CameraImage(camera={self.camera!r}, rgb={self.width}x{self.height}, time_s={self.time_s:.2f})"


class DepthCameraImage(CameraImage):
    """An uncalibrated RGB image with an estimated depth map: the ``minimal_depth`` `look`.

    `depth` is (H, W) float32 metres, or None when `look` was called without
    `depth=True`. It is an estimate: noisy, smoothed at edges, possibly mis-scaled.
    """

    def __init__(
        self, camera: str, rgb: np.ndarray, depth: np.ndarray | None = None, time_s: float = 0.0
    ):
        super().__init__(camera, rgb, time_s)
        self.depth = depth

    def meta(self) -> dict:
        return {**super().meta(), "has_depth": self.depth is not None}

    def __repr__(self) -> str:
        d = "none" if self.depth is None else f"{self.depth.shape[1]}x{self.depth.shape[0]}"
        return (
            f"CameraImage(camera={self.camera!r}, rgb={self.width}x{self.height}, "
            f"depth={d}, time_s={self.time_s:.2f})"
        )
