"""Re-execution reproduces a live episode, and a scrubbed state puts every geom where the simulator had it."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from conftest import needs_simulator

pytestmark = needs_simulator
TASK, SEED = "spell.grasp_lift", 4321


def _play_teacher(tmp_path: Path, turns: int):
    """A live session the teacher plays; records every geom's world position at each control step, from the
    simulator's own kinematics of that step's qpos (``data.geom_xpos`` after a step lags qpos by one substep)."""
    from abc_space.replay import DEFAULT_CONTRACT  # noqa: PLC0415
    from abc_space.session import Limits, SessionPool, StartSpec  # noqa: PLC0415

    pool = SessionPool(Limits(min_cell_interval_s=0.0), DEFAULT_CONTRACT, tmp_path / "live")
    session = pool.create(StartSpec(task=TASK, seed=SEED, perturbation="mild"))
    import mujoco  # noqa: PLC0415

    backend = session.env.backend
    model, scratch = backend.sim.model, mujoco.MjData(backend.sim.model)

    def kinematics() -> np.ndarray:
        scratch.qpos[:] = backend.sim.data.qpos
        mujoco.mj_kinematics(model, scratch)
        return scratch.geom_xpos.copy()

    geoms = [kinematics()]
    chained = backend.on_control_step

    def probe(b=None):
        chained(b)
        geoms.append(kinematics())

    backend.on_control_step = probe
    for _ in range(turns):
        pool.run(session.id, "teacher")
    return pool, session, geoms


def test_replay_reproduces_the_episode(tmp_path: Path) -> None:
    from abc_space.episodes import EpisodeSource  # noqa: PLC0415
    from abc_space.replay import replay_episode  # noqa: PLC0415

    pool, session, _ = _play_teacher(tmp_path, 3)
    recorded_qpos = np.stack(session.recorder.qpos)
    source = EpisodeSource(
        id="fixture",
        origin="teacher",
        label="teacher",
        task=TASK,
        seed=SEED,
        perturbation="mild",
        sdk_profile="minimal_v2_unaided",
        execution_offset_m=0.0,
        end_on_success=False,
        max_physics_steps=None,
        reset=None,
        instruction="",
        contract=None,
        reset_images=[],
        turns=[
            {"reply": r, "status": None, "observation": o, "images": []}
            for r, o in zip(session.replies, session.observations, strict=True)
        ],
        outcome={},
        images_recorded=False,
    )
    pool.close(session.id)
    record = replay_episode(source, tmp_path / "bundle")
    assert [t["comparison"]["verdict"] for t in record["turns"]] == ["same"] * 3
    raw = gzip.decompress((tmp_path / "bundle/episodes/fixture/timeline.bin.gz").read_bytes())
    n, nq = record["timeline"]["frames"], record["timeline"]["nq"]
    qpos = np.frombuffer(raw, dtype="<f4")[n:].reshape(n, nq)
    assert qpos.shape == recorded_qpos.shape
    np.testing.assert_array_equal(qpos, recorded_qpos)


def test_a_scrubbed_state_places_every_drawn_geom_where_the_simulator_had_it(
    tmp_path: Path,
) -> None:
    import mujoco  # noqa: PLC0415

    pool, session, geoms = _play_teacher(tmp_path, 2)
    rec = session.recorder
    assert len(geoms) == len(rec.qpos)
    scene_dir = tmp_path / "live" / session.scene
    twin = mujoco.MjModel.from_binary_path(str(scene_dir / "twin.mjb"))
    drawn = [g["id"] for g in json.loads((scene_dir / "scene.json").read_text())["geoms"]]
    data = mujoco.MjData(twin)
    for i in np.linspace(0, len(rec.qpos) - 1, 12).astype(int):
        data.qpos[:] = rec.qpos[i]  # float32, as the browser gets it
        mujoco.mj_forward(twin, data)
        gap = np.abs(data.geom_xpos[drawn] - geoms[i][drawn]).max()
        assert gap < 1e-4, f"frame {i}: a drawn geom is {gap * 1000:.3f} mm from the simulator's"
    pool.close(session.id)
