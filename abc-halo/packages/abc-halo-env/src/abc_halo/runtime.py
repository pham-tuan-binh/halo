"""Process setup for ABC-Sim inside a Halo actor: the MuJoCo GL backend and the ABC checkout.

MuJoCo fixes its GL backend when ``mujoco`` is first imported, and ``abc_rl``
defaults it to EGL on a headless host. The Halo training image ships neither
libEGL nor OSMesa, so ``select_gl_backend`` must run before ``abc_rl`` is
imported: it keeps an explicit ``MUJOCO_GL``, else picks EGL when libEGL loads,
else OSMesa when libOSMesa loads, else ``disable`` (simulation and evaluation
work; any render raises). A cell that renders without GL is an infrastructure
failure, never a policy one.
"""

from __future__ import annotations

import ctypes.util
import os

_GL_LIBRARIES = (("egl", "EGL"), ("osmesa", "OSMesa"))


def select_gl_backend() -> str:
    """Set ``MUJOCO_GL`` (and ``PYOPENGL_PLATFORM``) for this process and return it."""
    chosen = os.environ.get("MUJOCO_GL")
    if not chosen:
        chosen = next((gl for gl, lib in _GL_LIBRARIES if ctypes.util.find_library(lib)), "disable")
        os.environ["MUJOCO_GL"] = chosen
    if chosen in ("egl", "osmesa"):
        os.environ.setdefault("PYOPENGL_PLATFORM", chosen)
    return chosen


def gl_available() -> bool:
    """Whether a MuJoCo renderer can be built in this process (renders one 8x8 frame)."""
    if select_gl_backend() in ("disable", "disabled", "off", "false", "0"):
        return False
    import mujoco  # noqa: PLC0415  (heavy, and must follow select_gl_backend)

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><geom size='0.1'/></worldbody></mujoco>"
    )
    try:
        with mujoco.Renderer(model, height=8, width=8) as renderer:
            renderer.update_scene(mujoco.MjData(model))
            renderer.render()
    except Exception:
        return False
    return True
