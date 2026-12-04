"""ABC sim_224 expert episodes: the release manifest, a verified fetch, and episode reading.

The release (``https://abc-data.timehorizons.org/dataset/sim_224/``, described by
``manifest.json``) ships one tar per dataset task. An episode directory holds
``states_actions.bin`` ((T, 28) float64: 14 measured then 14 commanded dofs,
``[left_j1..6, left_grip, right_j1..6, right_grip]``, 30 Hz),
``scene_qpos.npy`` (the whole scene's qpos per frame), ``randomization.json``
(the randomizer's seed and record), ``episode_metadata.json`` and the
224x168 three-camera video. Only training families are mapped; asking for a
held-out family or word raises.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MANIFEST_URL = "https://abc-data.timehorizons.org/dataset/sim_224/manifest.json"
MANIFEST_FORMAT = "abc_sim_dataset_manifest/v1"
FPS = 30.0
STATE_DIM = 14
#: Index of each arm's gripper in the 14 dofs.
GRIP_INDEX = {"left": 6, "right": 13}
_HTTP_HEADERS = {"User-Agent": "abc-halo-traj2code"}
_CHUNK = 1 << 20


@dataclass(frozen=True)
class SourceTask:
    """A dataset task and the catalogue task (``abc_rl.tasks``) whose scene it was recorded in."""

    dataset: str
    task: str
    family: str
    #: Several objects handled one after another: demonstrations are cut per object.
    per_object: bool = False


SOURCE_TASKS: dict[str, SourceTask] = {
    t.dataset: t
    for t in (
        SourceTask("sim_inhand_transfer_the_item_to_other_side", "handover", "handover"),
        SourceTask("sim_put_the_plastic_bottles_in_the_bin", "bottle_placement", "bottles", True),
        SourceTask("sim_throw_plastic_bottles_in_bin", "bottle_throw", "bottles", True),
        SourceTask("grab_clutter", "grab_from_clutter", "clutter"),
        SourceTask("put_relative", "put_relative", "relative"),
    )
}
#: Dataset tasks behind held-out evaluation families and words: never read for training data.
HELDOUT_DATASET_TASKS = frozenset(
    {
        "lego_blocks_sorting",
        "sim_load_the_plates_into_the_dish_rack",
        "sim_spell_agi",
        "sim_spell_xdof",
    }
)


def get_source(dataset_task: str) -> SourceTask:
    if dataset_task in HELDOUT_DATASET_TASKS or "bair" in dataset_task:
        raise ValueError(f"{dataset_task!r} belongs to a held-out family or word; never used")
    try:
        return SOURCE_TASKS[dataset_task]
    except KeyError:
        raise ValueError(
            f"Expected a dataset task in {sorted(SOURCE_TASKS)}, got {dataset_task!r}"
        ) from None


def fetch_manifest(cache: Path) -> dict[str, Any]:
    """The release manifest, cached as ``<cache>/manifest.json``."""
    path = cache / "manifest.json"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(MANIFEST_URL, headers=_HTTP_HEADERS)
        with urllib.request.urlopen(req, timeout=60) as resp:
            path.write_bytes(resp.read())
    manifest = json.loads(path.read_text())
    if manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(
            f"Expected manifest format {MANIFEST_FORMAT}, got {manifest.get('format')!r}"
        )
    return manifest


def _members(tf: tarfile.TarFile, dest: Path, max_episodes: int | None) -> int:
    """Extract episode files (``<split>/episode_<id>/<file>``) with tarfile's data filter."""
    seen: set[str] = set()
    for member in tf:
        parts = Path(member.name).parts
        episode = next((p for p in parts if p.startswith("episode_")), None)
        if episode is not None:
            if episode not in seen and max_episodes is not None and len(seen) >= max_episodes:
                break
            seen.add(episode)
        if member.isfile():
            tf.extract(member, dest, filter="data")
    return len(seen)


def fetch_task(dataset_task: str, root: Path, *, max_episodes: int | None = None) -> dict[str, Any]:
    """Download, verify and unpack one dataset task into ``<root>/<dataset_task>/{train,val}``.

    The whole tar is checked against the manifest's SHA-256 before extraction and then
    deleted. ``max_episodes`` streams the tar and stops early instead (no checksum is
    possible then; the record says so). Rerunning skips a task whose marker matches.
    """
    get_source(dataset_task)
    manifest = fetch_manifest(root)
    entry = manifest["tasks"][dataset_task]
    dest = root / dataset_task
    marker = dest / ".fetched.json"
    if marker.exists():
        record = json.loads(marker.read_text())
        if record.get("sha256") == entry["sha256"] and record.get("max_episodes") == max_episodes:
            return record
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    req = urllib.request.Request(entry["uri"], headers=_HTTP_HEADERS)
    if max_episodes is not None:
        with (
            urllib.request.urlopen(req, timeout=120) as resp,
            tarfile.open(fileobj=resp, mode="r|") as tf,
        ):
            n = _members(tf, dest, max_episodes)
        verified = False
    else:
        tar = root / f".{dataset_task}.tar"
        digest = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=120) as resp, tar.open("wb") as f:
            while chunk := resp.read(_CHUNK):
                digest.update(chunk)
                f.write(chunk)
        try:
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"{dataset_task}: SHA-256 mismatch against the manifest")
            with tarfile.open(tar, "r:") as tf:
                n = _members(tf, dest, None)
        finally:
            tar.unlink(missing_ok=True)
        verified = True
    record = {
        "dataset_task": dataset_task,
        "uri": entry["uri"],
        "bytes": entry["bytes"],
        "sha256": entry["sha256"],
        "verified": verified,
        "max_episodes": max_episodes,
        "episodes": n,
        "manifest_generated": manifest.get("generated"),
        "seconds": round(time.time() - t0, 1),
    }
    marker.write_text(json.dumps(record, indent=1))
    return record


@dataclass
class Episode:
    """One recorded expert episode."""

    path: Path
    dataset_task: str
    split: str
    metadata: dict[str, Any]
    states: np.ndarray  # (T, 14) measured
    actions: np.ndarray  # (T, 14) commanded
    scene_qpos: np.ndarray  # (T, nq)
    randomization: dict[str, Any]

    @property
    def id(self) -> str:
        return self.path.name

    @property
    def source(self) -> SourceTask:
        return get_source(self.dataset_task)

    @property
    def seed(self) -> int:
        return int(self.randomization["seed"])

    def __len__(self) -> int:
        return len(self.scene_qpos)


def load_episode(path: str | Path) -> Episode:
    path = Path(path)
    metadata = json.loads((path / "episode_metadata.json").read_text())
    raw = np.fromfile(path / "states_actions.bin", dtype=np.float64)
    if raw.size == 0 or raw.size % (2 * STATE_DIM):
        raise ValueError(f"{path.name}: states_actions.bin holds {raw.size} values")
    table = raw.reshape(-1, 2 * STATE_DIM)
    scene_qpos = np.load(path / "scene_qpos.npy").astype(np.float64)
    if len(scene_qpos) != len(table):
        raise ValueError(f"{path.name}: {len(scene_qpos)} scene rows for {len(table)} steps")
    return Episode(
        path=path,
        dataset_task=str(metadata["task_name"]),
        split=path.parent.name,
        metadata=metadata,
        states=table[:, :STATE_DIM],
        actions=table[:, STATE_DIM:],
        scene_qpos=scene_qpos,
        randomization=json.loads((path / "randomization.json").read_text()),
    )


def episode_dirs(
    root: Path, dataset_task: str, splits: tuple[str, ...] = ("train", "val")
) -> list[Path]:
    """Episode directories of one fetched task, sorted by split then id."""
    get_source(dataset_task)
    out = []
    for split in splits:
        out += sorted(
            p.parent for p in (root / dataset_task / split).glob("episode_*/states_actions.bin")
        )
    return out
