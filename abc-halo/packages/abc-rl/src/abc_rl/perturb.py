"""Seeded visual and physical perturbations applied to an ABC-Sim episode after reset.

Upstream randomizes object layouts only: cameras, lighting, surface colours,
image noise and object physics are fixed. ``apply_perturbation`` draws one
sample per episode from ``np.random.SeedSequence((seed, crc32(task), crc32(preset)))``
and writes plain ``MjModel`` arrays (no recompile), so an episode is reproducible
from ``(task, seed, preset)``. Every sampled value goes into the record that
``AbcCodeEnv`` stores under ``scene_config["perturbation"]``.

Nothing here moves the table, a receptacle, a goal site or a task object, and
nothing recolours a task-defining object, so the native evaluators stay valid.
``table_plane`` (the invisible collision plane several evaluators read) is never
touched; the visible tabletop is the unnamed geom on body ``play_table``.

The edits are made in place on the episode's model and undone by
``AppliedPerturbation.restore``; ``AbcCodeEnv`` restores before it closes the
backend, so a model a later episode reuses comes back unperturbed.
"""

from __future__ import annotations

import colorsys
import dataclasses
import io
import math
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: Hues (degrees) named by colour directives; surfaces avoid them by ``_TASK_HUE_MARGIN_DEG``.
_TASK_HUES_DEG = (0.0, 30.0, 60.0, 120.0, 240.0, 280.0)  # red orange yellow green blue purple
_TASK_HUE_MARGIN_DEG = 25.0
_WALL_GEOMS = ("back_wall", "left_wall", "right_wall", "floor")
_TOP_CAMERA = "top"
_WRIST_CAMERAS = ("left", "right")
Range = tuple[float, float]


@dataclass(frozen=True)
class PerturbationConfig:
    """Ranges of one perturbation preset; a zero or ``(1, 1)`` range disables that term.

    Symmetric terms are half-widths (``±value``); ``*_scale`` terms are uniform
    ``(low, high)`` multipliers. Image terms act on every RGB render the cell
    asks for, after rendering; ``image_noise_sigma`` is in 0..255 units.
    """

    name: str
    top_camera_pos_m: float = 0.0
    top_camera_rot_deg: float = 0.0
    top_camera_fovy_deg: float = 0.0
    wrist_camera_pos_m: float = 0.0
    wrist_camera_rot_deg: float = 0.0
    wrist_camera_fovy_deg: float = 0.0
    light_diffuse_scale: Range = (1.0, 1.0)
    light_tint: float = 0.0
    light_tilt_deg: float = 0.0
    headlight_ambient: Range | None = None
    surface_colours: bool = False
    surface_saturation_max: float = 0.0
    surface_value: Range = (0.5, 0.9)
    image_brightness: float = 0.0
    image_contrast: float = 0.0
    image_channel_gain: float = 0.0
    image_noise_sigma: float = 0.0
    image_jpeg_quality: tuple[int, int] | None = None
    friction_scale: Range = (1.0, 1.0)
    mass_scale: Range = (1.0, 1.0)
    #: Home-pose joint noise (rad) for joints 1-3 and 4-6, via ``AbcBackend.set_home_joints``.
    home_joint_rad: Range = (0.0, 0.0)

    @property
    def is_identity(self) -> bool:
        """Every term disabled: applying it touches nothing and draws nothing."""
        return self == dataclasses.replace(PRESETS["none"], name=self.name)

    @property
    def changes_images(self) -> bool:
        return any(
            (
                self.image_brightness,
                self.image_contrast,
                self.image_channel_gain,
                self.image_noise_sigma,
                self.image_jpeg_quality,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_STRONG = PerturbationConfig(
    name="strong",
    top_camera_pos_m=0.03,
    top_camera_rot_deg=4.0,
    top_camera_fovy_deg=4.0,
    wrist_camera_pos_m=0.005,
    wrist_camera_rot_deg=2.0,
    wrist_camera_fovy_deg=2.0,
    light_diffuse_scale=(0.5, 1.3),
    light_tint=0.1,
    light_tilt_deg=30.0,
    headlight_ambient=(0.2, 0.6),
    surface_colours=True,
    surface_saturation_max=0.4,
    surface_value=(0.4, 0.95),
    image_brightness=0.15,
    image_contrast=0.15,
    image_channel_gain=0.08,
    image_noise_sigma=4.0,
    image_jpeg_quality=(60, 95),
    friction_scale=(0.7, 1.3),
    mass_scale=(0.8, 1.25),
    home_joint_rad=(0.05, 0.1),
)

#: Ranges from docs/abc_task_survey.md section 7; ``mild`` is its stage-1 camera band.
PRESETS: dict[str, PerturbationConfig] = {
    "none": PerturbationConfig(name="none"),
    "mild": PerturbationConfig(
        name="mild",
        top_camera_pos_m=0.01,
        top_camera_rot_deg=1.5,
        top_camera_fovy_deg=2.0,
        wrist_camera_pos_m=0.002,
        wrist_camera_rot_deg=1.0,
        wrist_camera_fovy_deg=1.0,
        light_diffuse_scale=(0.8, 1.15),
        light_tint=0.05,
        light_tilt_deg=15.0,
        headlight_ambient=(0.3, 0.5),
        surface_colours=True,
        surface_saturation_max=0.25,
        surface_value=(0.5, 0.9),
        image_brightness=0.08,
        image_contrast=0.08,
        image_channel_gain=0.04,
        image_noise_sigma=2.0,
        friction_scale=(0.85, 1.15),
        mass_scale=(0.9, 1.1),
        home_joint_rad=(0.02, 0.04),
    ),
    "strong": _STRONG,
    # Held-out band: camera jitter 1.5x the training range.
    "heldout": dataclasses.replace(
        _STRONG,
        name="heldout",
        top_camera_pos_m=0.045,
        top_camera_rot_deg=6.0,
        top_camera_fovy_deg=6.0,
    ),
}


def resolve_perturbation(
    spec: str | dict[str, Any] | PerturbationConfig | None,
) -> PerturbationConfig:
    """A preset name, a config, or ``{"preset": name, **overrides}``; ``None`` is ``none``."""
    if spec is None:
        return PRESETS["none"]
    if isinstance(spec, PerturbationConfig):
        return spec
    if isinstance(spec, str):
        try:
            return PRESETS[spec]
        except KeyError:
            raise ValueError(
                f"Expected perturbation preset in {sorted(PRESETS)}, got {spec!r}"
            ) from None
    if isinstance(spec, dict):
        overrides = dict(spec)
        base = resolve_perturbation(overrides.pop("preset", "none"))
        fields = {f.name for f in dataclasses.fields(PerturbationConfig)}
        unknown = sorted(set(overrides) - fields)
        if unknown:
            raise ValueError(
                f"Expected perturbation keys in {sorted(fields)}, got unknown {unknown}"
            )
        tuples = {k: tuple(v) for k, v in overrides.items() if isinstance(v, list)}
        name = overrides.pop("name", f"{base.name}+custom" if overrides else base.name)
        return dataclasses.replace(base, **{**overrides, **tuples, "name": name})
    raise TypeError(
        f"Expected a preset name, dict or PerturbationConfig, got {type(spec).__name__}"
    )


def perturbation_rng(task: str, seed: int, preset: str) -> np.random.Generator:
    """The episode's perturbation stream, a pure function of ``(task, seed, preset)``."""
    entropy = (int(seed), zlib.crc32(task.encode()), zlib.crc32(preset.encode()))
    return np.random.default_rng(np.random.SeedSequence(entropy))


@dataclass
class AppliedPerturbation:
    """The sampled values (``record``) and how to undo the model edits."""

    record: dict[str, Any]
    _undo: list[Callable[[], None]] = field(default_factory=list, repr=False)

    def restore(self) -> None:
        """Write back every original model value; idempotent."""
        while self._undo:
            self._undo.pop()()


def apply_perturbation(
    backend: Any,
    config: PerturbationConfig,
    *,
    task: str,
    seed: int,
    avoid_task_hues: bool = False,
) -> AppliedPerturbation:
    """Perturb ``backend``'s episode in place and return what was drawn.

    ``backend`` is an ``AbcBackend`` (needs ``sim.model``/``sim.data`` and
    ``render``). ``avoid_task_hues`` keeps surface hues away from the colours a
    task's instructions name. ``none`` touches nothing.
    """
    applied = AppliedPerturbation(record={"preset": config.name, "config": config.to_dict()})
    if config.is_identity:
        return applied
    import mujoco  # lazy: a fake-backend episode never imports MuJoCo

    rng = perturbation_rng(task, seed, config.name)
    # First: the backend re-runs its reset settle from the new home pose.
    home = _jitter_home(backend, rng, config.home_joint_rad)
    model, data = backend.sim.model, backend.sim.data
    edits = _ModelEdits(model, applied)
    rec = applied.record
    if home is not None:
        rec["home_joint_noise_rad"] = home

    rec["top_camera"] = _jitter_camera(
        edits,
        rng,
        _TOP_CAMERA,
        config.top_camera_pos_m,
        config.top_camera_rot_deg,
        config.top_camera_fovy_deg,
    )
    rec["wrist_cameras"] = [
        _jitter_camera(
            edits,
            rng,
            name,
            config.wrist_camera_pos_m,
            config.wrist_camera_rot_deg,
            config.wrist_camera_fovy_deg,
        )
        for name in _WRIST_CAMERAS
    ]
    rec["lights"] = _perturb_lights(edits, rng, config)
    rec["surfaces"] = _recolour_surfaces(edits, rng, config, avoid_task_hues)
    rec["objects"] = _scale_object_physics(edits, rng, config)
    mujoco.mj_forward(model, data)
    if config.changes_images:
        image_seed = int(rng.integers(2**63))
        rec["image_seed"] = image_seed
        _wrap_render(backend, config, image_seed, applied)
    return applied


_HOME_ATTEMPTS = 8


def _jitter_home(backend: Any, rng: np.random.Generator, ranges: Range) -> dict[str, Any] | None:
    """Offset the home joints by ``±ranges`` (joints 1-3, 4-6); an offset that puts an arm in
    contact is redrawn, and after ``_HOME_ATTEMPTS`` refusals the nominal pose stays."""
    lo, hi = ranges
    if not (lo or hi):
        return None
    scale = np.array([lo] * 3 + [hi] * 3)
    for attempt in range(_HOME_ATTEMPTS):
        noise = {arm: rng.uniform(-1.0, 1.0, 6) * scale for arm in ("left", "right")}
        try:
            backend.set_home_joints(noise)
        except ValueError:
            continue
        return {"attempt": attempt, **{arm: v.tolist() for arm, v in noise.items()}}
    return {"attempt": _HOME_ATTEMPTS, "rejected": True}


class _ModelEdits:
    """Writes into ``MjModel`` arrays, each remembered for ``restore``."""

    def __init__(self, model: Any, applied: AppliedPerturbation):
        self.model = model
        self.applied = applied

    def set(self, array: np.ndarray, index: Any, value: Any) -> None:
        old = np.array(array[index], copy=True)
        array[index] = value

        def undo(array=array, index=index, old=old) -> None:
            array[index] = old

        self.applied._undo.append(undo)

    def set_attr(self, obj: Any, name: str, value: Any) -> None:
        old = np.array(getattr(obj, name), copy=True)
        getattr(obj, name)[:] = value
        self.applied._undo.append(lambda: getattr(obj, name).__setitem__(slice(None), old))


def _id(model: Any, kind: str, name: str) -> int:
    import mujoco

    return int(mujoco.mj_name2id(model, getattr(mujoco.mjtObj, kind), name))


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _small_rotation(rng: np.random.Generator, max_deg: float) -> tuple[np.ndarray, list[float]]:
    from scipy.spatial.transform import Rotation

    rpy_deg = rng.uniform(-max_deg, max_deg, 3)
    x, y, z, w = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_quat()
    return np.array([w, x, y, z]), rpy_deg.tolist()


def _jitter_camera(
    edits: _ModelEdits,
    rng: np.random.Generator,
    name: str,
    pos_m: float,
    rot_deg: float,
    fovy_deg: float,
) -> dict[str, Any] | None:
    # Draws happen whether or not the camera exists, so one scene's camera set does not
    # shift the stream for the terms after it.
    d_pos = rng.uniform(-pos_m, pos_m, 3)
    d_rot, rpy_deg = _small_rotation(rng, rot_deg)
    d_fovy = float(rng.uniform(-fovy_deg, fovy_deg))
    model = edits.model
    cid = _id(model, "mjOBJ_CAMERA", name)
    if cid < 0 or not (pos_m or rot_deg or fovy_deg):
        return None
    # Offsets are in the camera's own frame, so "1 cm" means the same for every mount.
    quat = np.array(model.cam_quat[cid], dtype=float)
    rot = np.zeros(9)
    import mujoco

    mujoco.mju_quat2Mat(rot, quat)
    edits.set(model.cam_pos, cid, model.cam_pos[cid] + rot.reshape(3, 3) @ d_pos)
    new_quat = _quat_mul(quat, d_rot)
    edits.set(model.cam_quat, cid, new_quat / np.linalg.norm(new_quat))
    edits.set(model.cam_fovy, cid, model.cam_fovy[cid] + d_fovy)
    return {"camera": name, "d_pos_m": d_pos.tolist(), "d_rpy_deg": rpy_deg, "d_fovy_deg": d_fovy}


def _perturb_lights(
    edits: _ModelEdits, rng: np.random.Generator, config: PerturbationConfig
) -> dict[str, Any]:
    model = edits.model
    out: dict[str, Any] = {"lights": []}
    for i in range(int(model.nlight)):
        scale = float(rng.uniform(*config.light_diffuse_scale))
        tint = rng.uniform(-config.light_tint, config.light_tint, 3)
        tilt = math.radians(float(rng.uniform(0.0, config.light_tilt_deg)))
        azimuth = float(rng.uniform(0.0, 2 * math.pi))
        edits.set(model.light_diffuse, i, np.clip(model.light_diffuse[i] * scale + tint, 0.0, 1.0))
        record = {"diffuse_scale": scale, "tint": tint.tolist()}
        if config.light_tilt_deg:
            direction = np.array(
                [
                    math.sin(tilt) * math.cos(azimuth),
                    math.sin(tilt) * math.sin(azimuth),
                    -math.cos(tilt),
                ]
            )
            edits.set(model.light_dir, i, direction)
            record["dir"] = direction.tolist()
        out["lights"].append(record)
    if config.headlight_ambient is not None:
        ambient = float(rng.uniform(*config.headlight_ambient))
        edits.set_attr(model.vis.headlight, "ambient", [ambient] * 3)
        out["headlight_ambient"] = ambient
    return out


def _surface_hue(rng: np.random.Generator, avoid_task_hues: bool) -> float:
    if not avoid_task_hues:
        return float(rng.uniform(0.0, 360.0))
    for _ in range(1000):
        hue = float(rng.uniform(0.0, 360.0))
        gaps = [abs((hue - h + 180.0) % 360.0 - 180.0) for h in _TASK_HUES_DEG]
        if min(gaps) > _TASK_HUE_MARGIN_DEG:
            return hue
    raise RuntimeError("no surface hue clears the task hues")  # pragma: no cover


def _recolour_surfaces(
    edits: _ModelEdits, rng: np.random.Generator, config: PerturbationConfig, avoid_task_hues: bool
) -> list[dict[str, Any]]:
    if not config.surface_colours:
        return []
    model = edits.model
    targets: list[tuple[str, int]] = []
    table = _id(model, "mjOBJ_BODY", "play_table")
    if table >= 0:
        # The visible tabletop: the unnamed geoms of body play_table (never table_plane).
        targets += [
            ("play_table", g)
            for g in range(int(model.ngeom))
            if int(model.geom_bodyid[g]) == table and not model.geom(g).name
        ]
    targets += [(name, gid) for name in _WALL_GEOMS if (gid := _id(model, "mjOBJ_GEOM", name)) >= 0]
    out = []
    for name, gid in targets:
        hue = _surface_hue(rng, avoid_task_hues)
        sat = float(rng.uniform(0.0, config.surface_saturation_max))
        val = float(rng.uniform(*config.surface_value))
        rgb = colorsys.hsv_to_rgb(hue / 360.0, sat, val)
        if int(model.geom_matid[gid]) >= 0:
            # A material overrides geom_rgba; drop it for this geom only (materials are shared).
            edits.set(model.geom_matid, gid, -1)
        edits.set(model.geom_rgba, gid, [*rgb, float(model.geom_rgba[gid][3])])
        out.append({"geom": name, "id": gid, "hsv": [hue, sat, val]})
    return out


def _free_bodies(model: Any) -> list[int]:
    import mujoco

    free = int(mujoco.mjtJoint.mjJNT_FREE)
    return sorted(
        {int(model.jnt_bodyid[j]) for j in range(int(model.njnt)) if int(model.jnt_type[j]) == free}
    )


def _scale_object_physics(
    edits: _ModelEdits, rng: np.random.Generator, config: PerturbationConfig
) -> list[dict[str, Any]]:
    """Friction and mass of every free body (task objects and free receptacles); the robot
    and its finger pads are welded, so they keep their values."""
    if config.friction_scale == (1.0, 1.0) and config.mass_scale == (1.0, 1.0):
        return []
    model = edits.model
    out = []
    for body in _free_bodies(model):
        friction = float(rng.uniform(*config.friction_scale))
        mass = float(rng.uniform(*config.mass_scale))
        for g in range(int(model.ngeom)):
            if int(model.geom_bodyid[g]) == body:
                edits.set(model.geom_friction, (g, 0), model.geom_friction[g, 0] * friction)
        edits.set(model.body_mass, body, model.body_mass[body] * mass)
        edits.set(model.body_inertia, body, model.body_inertia[body] * mass)
        out.append({"body": model.body(body).name, "friction_scale": friction, "mass_scale": mass})
    return out


def perturb_image(
    rgb: np.ndarray, rng: np.random.Generator, config: PerturbationConfig
) -> np.ndarray:
    """Brightness, contrast, per-channel gain, Gaussian noise and JPEG round trip."""
    img = np.asarray(rgb, dtype=np.float32)
    brightness = float(rng.uniform(-config.image_brightness, config.image_brightness))
    contrast = float(rng.uniform(-config.image_contrast, config.image_contrast))
    gain = rng.uniform(-config.image_channel_gain, config.image_channel_gain, 3)
    mean = float(img.mean())
    img = (img - mean) * (1.0 + contrast) + mean * (1.0 + brightness)
    img = img * (1.0 + gain)
    if config.image_noise_sigma:
        img = img + rng.normal(0.0, config.image_noise_sigma, img.shape)
    out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    if config.image_jpeg_quality is not None:
        from PIL import Image

        quality = int(rng.integers(config.image_jpeg_quality[0], config.image_jpeg_quality[1] + 1))
        buffer = io.BytesIO()
        Image.fromarray(out).save(buffer, format="JPEG", quality=quality)
        out = np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))
    return out


def _wrap_render(
    backend: Any, config: PerturbationConfig, image_seed: int, applied: AppliedPerturbation
) -> None:
    """Noise every ``backend.render`` result; the k-th render of an episode always gets the k-th draw."""
    rng = np.random.default_rng(image_seed)
    render = backend.render

    def noisy_render(camera: str, depth: bool = False):
        frame = render(camera, depth)
        return dataclasses.replace(frame, rgb=perturb_image(frame.rgb, rng, config))

    backend.render = noisy_render
    applied._undo.insert(0, lambda: backend.__dict__.pop("render", None))
