"""Export a live ABC-Sim scene for the browser viewer: a kinematic twin and its visual assets.

The browser runs MuJoCo's own WebAssembly build on ``twin.mjb``: the scene's bodies, joints, geom frames,
cameras and lights with the same qpos layout, without meshes, textures or collision data, so a recorded
qpos row goes through ``mj_forward`` there exactly as here. What the browser draws comes from
``scene.json`` (one entry per visible geom: shape, size, colour, material) and content-addressed mesh
and texture files that every scene drawing the same asset shares.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

#: Geom groups MuJoCo's default render option shows (``mjvOption.geomgroup`` = 1, 1, 1, 0, 0, 0).
VISIBLE_GROUPS = (0, 1, 2)
#: Largest texture side the browser gets; colour textures above it are downscaled.
MAX_TEXTURE_PX = 1024
#: Model cameras the viewer offers as "the model's cameras", in the SDK's order.
MODEL_CAMERAS = ("top", "left", "right")
SCENE_FORMAT = 1
_TWIN_GEOM_SIZE = 1e-3


def _geom_rgba(m: mujoco.MjModel, g: int) -> np.ndarray:
    mat = int(m.geom_matid[g])
    return m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]


def visible_geoms(m: mujoco.MjModel) -> list[int]:
    """Geoms MuJoCo's renderer draws with its default options: a shown group and nonzero alpha."""
    return [
        g
        for g in range(m.ngeom)
        if int(m.geom_group[g]) in VISIBLE_GROUPS and float(_geom_rgba(m, g)[3]) > 0.0
    ]


def build_twin(m: mujoco.MjModel) -> mujoco.MjModel:
    """A model with ``m``'s kinematic tree, geom frames, cameras and lights, nothing else.

    Bodies, joints, geoms and cameras keep their ids and order, so qpos rows, geom ids and camera ids
    mean the same in both. Every geom is a tiny collision-free sphere at its original frame.
    """
    spec = mujoco.MjSpec()
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.option.timestep = float(m.opt.timestep)
    bodies = [spec.worldbody]
    for b in range(1, m.nbody):
        parent = bodies[int(m.body_parentid[b])]
        body = parent.add_body(
            name=m.body(b).name or f"body{b}", pos=m.body_pos[b], quat=m.body_quat[b]
        )
        body.mass = 1.0
        body.inertia = [1e-3, 1e-3, 1e-3]
        body.explicitinertial = True
        bodies.append(body)
    for j in range(m.njnt):
        body = bodies[int(m.jnt_bodyid[j])]
        body.add_joint(
            name=m.joint(j).name or f"joint{j}",
            type=mujoco.mjtJoint(int(m.jnt_type[j])),
            axis=m.jnt_axis[j],
            pos=m.jnt_pos[j],
        )
    for g in range(m.ngeom):
        bodies[int(m.geom_bodyid[g])].add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[_TWIN_GEOM_SIZE, 0, 0],
            pos=m.geom_pos[g],
            quat=m.geom_quat[g],
            contype=0,
            conaffinity=0,
        )
    for c in range(m.ncam):
        bodies[int(m.cam_bodyid[c])].add_camera(
            name=m.cam(c).name, pos=m.cam_pos[c], quat=m.cam_quat[c], fovy=float(m.cam_fovy[c])
        )
    twin = spec.compile()
    same = (
        twin.nq == m.nq
        and twin.nbody == m.nbody
        and twin.ngeom == m.ngeom
        and twin.ncam == m.ncam
        and np.array_equal(twin.jnt_qposadr, m.jnt_qposadr)
    )
    if not same:
        raise ValueError(
            "Expected the twin to keep the model's qpos layout, bodies, geoms and cameras; got "
            f"nq {twin.nq}/{m.nq}, nbody {twin.nbody}/{m.nbody}, ngeom {twin.ngeom}/{m.ngeom}"
        )
    return twin


def model_bytes(m: mujoco.MjModel) -> bytes:
    buf = np.zeros(mujoco.mj_sizeModel(m), dtype=np.uint8)
    mujoco.mj_saveModel(m, None, buf)
    return buf.tobytes()


def _mesh_arrays(m: mujoco.MjModel, i: int) -> dict[str, np.ndarray]:
    """One drawable mesh: corners deduplicated over (vertex, normal, texcoord), indexed triangles."""
    vadr, nv = int(m.mesh_vertadr[i]), int(m.mesh_vertnum[i])
    fadr, nf = int(m.mesh_faceadr[i]), int(m.mesh_facenum[i])
    nadr = int(m.mesh_normaladr[i])
    tadr, nt = int(m.mesh_texcoordadr[i]), int(m.mesh_texcoordnum[i])
    face = m.mesh_face[fadr : fadr + nf].reshape(-1)
    fnorm = m.mesh_facenormal[fadr : fadr + nf].reshape(-1)
    corners = [face, fnorm]
    if tadr >= 0 and nt > 0:
        corners.append(m.mesh_facetexcoord[fadr : fadr + nf].reshape(-1))
    keys = np.stack(corners, axis=1)
    unique, index = np.unique(keys, axis=0, return_inverse=True)
    out = {
        "position": m.mesh_vert[vadr : vadr + nv][unique[:, 0]].astype(np.float32),
        "normal": np.clip(np.round(m.mesh_normal[nadr:][unique[:, 1]] * 127.0), -127, 127).astype(
            np.int8
        ),
        "index": index.reshape(-1).astype(np.uint32),
    }
    if len(corners) == 3:
        out["uv"] = m.mesh_texcoord[tadr:][unique[:, 2]].astype(np.float32)
    return out


def _texture_image(m: mujoco.MjModel, t: int) -> Image.Image:
    w, h, c = int(m.tex_width[t]), int(m.tex_height[t]), int(m.tex_nchannel[t])
    adr = int(m.tex_adr[t])
    data = m.tex_data[adr : adr + w * h * c].reshape(h, w, c)
    image = Image.fromarray(np.ascontiguousarray(data), "RGBA" if c == 4 else "RGB")
    if max(w, h) > MAX_TEXTURE_PX:
        scale = MAX_TEXTURE_PX / max(w, h)
        image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    return image


def _store(blob: bytes, suffix: str, assets: Path) -> str:
    """Write ``blob`` under its content hash; returns the file name the scene refers to."""
    name = hashlib.sha256(blob).hexdigest()[:24] + suffix
    path = assets / name
    if not path.is_file():
        path.write_bytes(blob)
    return name


def _mesh_file(m: mujoco.MjModel, i: int, assets: Path) -> dict[str, Any]:
    arrays = _mesh_arrays(m, i)
    parts, layout, offset = [], {}, 0
    for key in ("position", "normal", "uv", "index"):
        if key not in arrays:
            continue
        raw = arrays[key].tobytes()
        layout[key] = {
            "offset": offset,
            "count": int(arrays[key].size),
            "dtype": arrays[key].dtype.name,
        }
        parts.append(raw + b"\0" * (-len(raw) % 4))
        offset += len(parts[-1])
    blob = gzip.compress(b"".join(parts), compresslevel=6, mtime=0)
    return {"file": _store(blob, ".bin.gz", assets), "layout": layout}


def _texture_file(m: mujoco.MjModel, t: int, assets: Path) -> dict[str, Any]:
    image = _texture_image(m, t)
    buf = io.BytesIO()
    if image.mode == "RGBA":
        image.save(buf, format="PNG", optimize=True)
        suffix = ".png"
    else:
        image.save(buf, format="JPEG", quality=85)
        suffix = ".jpg"
    return {
        "file": _store(buf.getvalue(), suffix, assets),
        "width": image.width,
        "height": image.height,
    }


def _material(
    m: mujoco.MjModel, mat: int, textures: dict[int, dict[str, Any]], assets: Path
) -> dict:
    texid = int(m.mat_texid[mat][mujoco.mjtTextureRole.mjTEXROLE_RGB])
    if texid < 0:
        texid = int(max(m.mat_texid[mat]))
    if texid >= 0 and int(m.tex_type[texid]) == mujoco.mjtTexture.mjTEXTURE_2D:
        if texid not in textures:
            textures[texid] = _texture_file(m, texid, assets)
    else:
        texid = -1
    return {
        "rgba": [float(x) for x in m.mat_rgba[mat]],
        "texture": textures[texid]["file"] if texid >= 0 else None,
        "texrepeat": [float(x) for x in m.mat_texrepeat[mat]],
        "texuniform": bool(m.mat_texuniform[mat]),
        "emission": float(m.mat_emission[mat]),
        "specular": float(m.mat_specular[mat]),
        "shininess": float(m.mat_shininess[mat]),
        "reflectance": float(m.mat_reflectance[mat]),
    }


def export_scene(m: mujoco.MjModel, out: Path, assets: Path) -> dict[str, Any]:
    """Write ``out/twin.mjb`` and ``out/scene.json`` for ``m``; meshes and textures go to ``assets``.

    Returns the scene record (``scene.json``'s content plus the bytes written for this scene).
    """
    out.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    twin = model_bytes(build_twin(m))
    (out / "twin.mjb").write_bytes(twin)
    meshes: dict[int, dict[str, Any]] = {}
    textures: dict[int, dict[str, Any]] = {}
    materials: dict[int, dict[str, Any]] = {}
    geoms = []
    for g in visible_geoms(m):
        kind = int(m.geom_type[g])
        entry: dict[str, Any] = {
            "id": g,
            "type": mujoco.mjtGeom(kind).name.removeprefix("mjGEOM_").lower(),
            "size": [float(x) for x in m.geom_size[g]],
            "rgba": [float(x) for x in m.geom_rgba[g]],
        }
        mat = int(m.geom_matid[g])
        if mat >= 0:
            if mat not in materials:
                materials[mat] = _material(m, mat, textures, assets)
            entry["material"] = mat
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(m.geom_dataid[g])
            if mesh not in meshes:
                meshes[mesh] = _mesh_file(m, mesh, assets)
            entry["mesh"] = mesh
        geoms.append(entry)
    light = {
        "pos": [float(x) for x in m.light_pos[0]] if m.nlight else [0.0, 0.0, 1.5],
        "dir": [float(x) for x in m.light_dir[0]] if m.nlight else [0.0, 0.0, -1.0],
        "diffuse": [float(x) for x in m.light_diffuse[0]] if m.nlight else [0.7, 0.7, 0.7],
        "ambient": [float(x) for x in m.light_ambient[0]] if m.nlight else [0.0, 0.0, 0.0],
        "headlight_ambient": [float(x) for x in m.vis.headlight.ambient],
        "headlight_diffuse": [float(x) for x in m.vis.headlight.diffuse],
    }
    record = {
        "format": SCENE_FORMAT,
        "mujoco": mujoco.__version__,
        "nq": int(m.nq),
        "twin": "twin.mjb",
        "cameras": [
            {"name": m.cam(c).name, "id": c, "fovy": float(m.cam_fovy[c])}
            for c in range(m.ncam)
            if m.cam(c).name in MODEL_CAMERAS
        ],
        "light": light,
        "geoms": geoms,
        "meshes": {str(k): v for k, v in meshes.items()},
        "materials": {str(k): v for k, v in materials.items()},
    }
    (out / "scene.json").write_text(json.dumps(record, separators=(",", ":")))
    files = [out / "twin.mjb", out / "scene.json"]
    files += [assets / v["file"] for v in meshes.values()]
    files += [assets / v["file"] for v in textures.values()]
    record["bytes"] = sum(p.stat().st_size for p in files)
    return record
