"""Episode trace: ``episode.json``, image artifacts and third-person video.

Layout::

    runs/<run_id>/
      episode.json      # everything, images referenced by relative path, no base64
      images/           # every view a policy saw (reset + after each cell + show())
      video.mp4         # third-person video of the arms (10 fps), or
      frames/*.jpg      # fallback when no encoder is available
      timeline.json     # every contact sample (runner side); ContactTimeline.from_dict
      replay.html       # written by ``abc-rl replay``

``episode.json`` schema (``format: abc-rl-episode/1``)::

    {format, run_id, created, task, task_spec, seed, options, limits, env_config,
     policy: {name, metadata}, instruction, sdk_description, scene_config, versions, backend_info,
     isolation: {sandbox, landlock_abi}, timeline: "timeline.json",
     reset: {observation, native, diagnostics},
     turns: [{turn, input_cell, policy_output, seen: {feedback, images, cell_status},
              cell, physics_steps, sim_t: [start, end], step_range: [start, end], wall_s,
              reward, terminated, truncated, native, native_during_cell, ever_success,
              budgets, events, observation_after}],
     video: {path, kind, fps, size, frames: [[index, turn, t, step], ...]},
     diagnostics, final, summary}

``turns[k].seen`` is the observation the policy received before writing cell
``k``. The file is rewritten atomically after every turn, so a crashed run still
leaves a readable trace.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from abc_harness.contract import ImageRef, Observation

FORMAT = "abc-rl-episode/1"


def new_run_id(task: str = "", seed: int | None = None, policy: str = "") -> str:
    """Sortable run directory name: timestamp, task, policy, seed and a random suffix."""
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    parts = [ts]
    if task:
        parts.append(task)
    if policy:
        parts.append(policy.replace(":", "-").replace("/", "-"))
    if seed is not None:
        parts.append(f"s{seed}")
    parts.append(uuid.uuid4().hex[:4])
    return "_".join(parts)


def _jsonable(x: Any) -> Any:
    from .env import _jsonable as j

    return j(x)


class _VideoWriter:
    """imageio-ffmpeg -> system ffmpeg pipe -> JPEG frames directory."""

    def __init__(self, run_dir: Path, fps: float) -> None:
        self.run_dir, self.fps = run_dir, fps
        self.kind: str | None = None
        self.path: str | None = None
        self._w: Any = None
        self._proc: subprocess.Popen | None = None
        self.n = 0
        self.size: tuple[int, int] | None = None
        self.error: str | None = None

    def _open(self, h: int, w: int) -> None:
        self.size = (h, w)
        target = self.run_dir / "video.mp4"
        try:
            import imageio.v2 as iio

            self._w = iio.get_writer(
                str(target),
                fps=self.fps,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=2,
                quality=7,
                ffmpeg_log_level="error",
            )
            self.kind, self.path = "mp4", "video.mp4"
            return
        except Exception as e:
            self.error = f"imageio: {e!r}"
        exe = shutil.which("ffmpeg")
        if exe:
            try:
                self._proc = subprocess.Popen(
                    [
                        exe,
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        f"{w}x{h}",
                        "-r",
                        str(self.fps),
                        "-i",
                        "-",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-vf",
                        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        str(target),
                    ],
                    stdin=subprocess.PIPE,
                )
                self.kind, self.path = "mp4", "video.mp4"
                return
            except Exception as e:
                self.error = (self.error or "") + f"; ffmpeg: {e!r}"
        (self.run_dir / "frames").mkdir(exist_ok=True)
        self.kind, self.path = "frames", "frames"

    def add(self, img: np.ndarray) -> None:
        img = np.ascontiguousarray(np.asarray(img, dtype=np.uint8)[..., :3])
        if self.kind is None:
            self._open(img.shape[0], img.shape[1])
        if self.size and img.shape[:2] != self.size:
            from PIL import Image

            img = np.asarray(Image.fromarray(img).resize((self.size[1], self.size[0])))
        if self._w is not None:
            self._w.append_data(img)
        elif self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(img.tobytes())
        else:
            from PIL import Image

            Image.fromarray(img).save(self.run_dir / "frames" / f"{self.n:05d}.jpg", quality=85)
        self.n += 1

    def close(self) -> None:
        if self._w is not None:
            self._w.close()
            self._w = None
        if self._proc is not None:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait(timeout=60)
            self._proc = None


class TraceRecorder:
    """Writes one episode's ``episode.json``, images, video and timeline."""

    def __init__(
        self, run_dir: str | os.PathLike, *, run_id: str | None = None, video_fps: float = 10.0
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "images").mkdir(exist_ok=True)
        self.run_id = run_id or self.run_dir.name
        self.doc: dict[str, Any] = {
            "format": FORMAT,
            "run_id": self.run_id,
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "turns": [],
        }
        self._video = _VideoWriter(self.run_dir, video_fps)
        self._video_index: list[list[Any]] = []
        self._img_n = 0
        self._last_obs: dict[str, Any] | None = None
        self._prev_t = 0.0
        self._prev_step = 0

    # ----------------------------------------------------------- artifacts
    def save_images(self, refs: list[ImageRef], prefix: str) -> list[dict[str, Any]]:
        """Write arrays to PNG, set ``ref.path`` (relative), return dicts."""
        from PIL import Image

        out = []
        for ref in refs:
            if ref.path is None and ref.array is not None:
                arr = np.asarray(ref.array)
                if arr.dtype != np.uint8:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
                cam = "".join(c if c.isalnum() or c in "-_" else "_" for c in (ref.camera or "img"))
                rel = f"images/{prefix}_{self._img_n:03d}_{cam}.png"
                self._img_n += 1
                Image.fromarray(arr).save(self.run_dir / rel)
                ref.path = rel
            out.append(ref.to_dict())
        return out

    def obs_dict(self, obs: Observation, prefix: str) -> dict[str, Any]:
        """JSON form of ``obs`` with its images saved under ``images/<prefix>_*``."""
        self.save_images(obs.images, prefix)
        d = obs.to_dict()
        return d

    def add_video_frames(self, frames: list[Any]) -> None:
        """Append third-person frames and index them by turn, sim time and step."""
        for f in frames:
            self._video.add(f.array)
            self._video_index.append(
                [self._video.n - 1, int(f.turn), round(float(f.t), 4), int(f.step)]
            )

    # ----------------------------------------------------------- lifecycle
    def start(
        self,
        *,
        obs: Observation,
        info: dict[str, Any],
        policy_name: str = "",
        policy_metadata: dict[str, Any] | None = None,
        frames: list[Any] | None = None,
    ) -> None:
        """Record the reset: scene, versions, limits, isolation and the first observation."""
        o = self.obs_dict(obs, "t00_reset")
        self._last_obs = o
        task = info.get("task", {})
        self.doc.update(
            {
                "task": task.get("name"),
                "task_spec": task,
                "seed": info.get("seed"),
                "options": info.get("options"),
                "limits": info.get("limits"),
                "env_config": info.get("env_config"),
                "policy": {"name": policy_name, "metadata": _jsonable(policy_metadata or {})},
                "instruction": obs.instruction,
                "abc_instruction": info.get("abc_instruction"),
                "sdk_description": obs.sdk_description,
                "scene_config": info.get("scene_config"),
                "versions": info.get("versions"),
                "backend_info": info.get("backend_info"),
                "isolation": info.get("isolation"),
                "reset": {
                    "observation": o,
                    "native": info.get("native"),
                    "diagnostics": info.get("diagnostics"),
                    "has_control_callback": info.get("has_control_callback"),
                },
            }
        )
        self._prev_t = float(obs.robot_state.time_s)
        self._prev_step = int(obs.robot_state.physics_steps)
        if frames:
            self.add_video_frames(frames)
        self.flush()

    def record_step(
        self,
        *,
        code: str,
        obs: Observation,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any],
        policy_output: dict[str, Any] | None = None,
        frames: list[Any] | None = None,
        wall_s: float | None = None,
    ) -> dict[str, Any]:
        """Record one cell: input, what the policy saw, result, motion, scores and events."""
        turn = int(obs.turn)
        seen = self._last_obs or {}
        cell = dict(info.get("cell") or {})
        o = self.obs_dict(obs, f"t{turn:02d}")
        # cell images are the first len(cell.images) entries of obs.images (shown + auto views)
        n_shown = len(cell.get("images") or [])
        cell["images"] = o["images"][:n_shown]
        diag = info.get("diagnostics") or {}
        events = []
        hv = diag.get("handover") or {}
        for e in list(hv.get("events") or []) + [
            e for od in (diag.get("objects") or {}).values() for e in od.get("events", [])
        ]:
            if e.get("turn") == turn:
                events.append(e)
        t_end, step_end = float(obs.robot_state.time_s), int(obs.robot_state.physics_steps)
        rec = {
            "turn": turn,
            "input_cell": code,
            "policy_output": _jsonable(policy_output or {}),
            "seen": {
                "feedback": seen.get("feedback", ""),
                "images": seen.get("images", []),
                "cell_status": seen.get("cell_status"),
                "turns_remaining": seen.get("turns_remaining"),
                "physics_steps_remaining": seen.get("physics_steps_remaining"),
            },
            "cell": cell,
            "physics_steps": info.get("cell_physics_steps", cell.get("physics_steps")),
            "sim_t": [round(self._prev_t, 4), round(t_end, 4)],
            "step_range": [self._prev_step, step_end],
            "wall_s": wall_s if wall_s is not None else info.get("cell_wall_s"),
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "terminal_reason": info.get("terminal_reason"),
            "native": info.get("native"),
            "native_during_cell": info.get("native_during_cell"),
            "ever_success": info.get("ever_success"),
            "budgets": info.get("budgets"),
            "events": sorted(events, key=lambda e: e.get("t", 0)),
            "handover_verdict_so_far": diag.get("handover_verdict"),
            "observation_after": o,
        }
        if info.get("callback_errors"):
            rec["callback_errors"] = info["callback_errors"]
        self._prev_t, self._prev_step = t_end, step_end
        self._last_obs = o
        self.doc["turns"].append(rec)
        if frames:
            self.add_video_frames(frames)
        if info.get("final") is not None:
            self.doc["final"] = _jsonable(info["final"])
        if diag:
            self.doc["diagnostics"] = _jsonable(diag)
        self.flush()
        return rec

    def record_infrastructure_failure(
        self,
        *,
        code: str | None,
        partial_cell: dict[str, Any] | None,
        error: str,
        budgets: dict[str, Any] | None,
        time_s: float | None = None,
    ) -> None:
        """Record the failing cell with the motions it executed before the crash."""
        t_end = self._prev_t if time_s is None else float(time_s)
        self.doc["turns"].append(
            {
                "turn": len(self.doc["turns"]) + 1,
                "sim_t": [round(self._prev_t, 4), round(t_end, 4)],
                "input_cell": code or "",
                "cell": partial_cell or {"status": "error", "motions": [], "images": []},
                "physics_steps": (partial_cell or {}).get("physics_steps", 0),
                "terminal_reason": "infrastructure_failure",
                "infrastructure_error": error,
                "budgets": budgets,
                "seen": {
                    "feedback": (self._last_obs or {}).get("feedback", ""),
                    "images": (self._last_obs or {}).get("images", []),
                },
            }
        )
        self.flush()

    def write_timeline(self, timeline: dict[str, Any]) -> None:
        """Write the full contact timeline to ``timeline.json`` (runner side, for re-diagnosis)."""
        with open(self.run_dir / "timeline.json", "w") as f:
            json.dump(timeline, f, separators=(",", ":"))
        self.doc["timeline"] = "timeline.json"

    def record_policy_end(self, reason: str, detail: str = "") -> None:
        """Note why the policy stopped without a cell (for example it returned None)."""
        self.doc.setdefault("notes", []).append({"event": reason, "detail": detail})

    def finish(self, summary: dict[str, Any], frames: list[Any] | None = None) -> Path:
        """Close the video, write the summary and flush ``episode.json``."""
        if frames:
            self.add_video_frames(frames)
        self._video.close()
        self.doc["video"] = {
            "path": self._video.path if self._video.n else None,
            "kind": self._video.kind if self._video.n else None,
            "fps": self._video.fps,
            "n_frames": self._video.n,
            "size": list(self._video.size) if self._video.size else None,
            "frames": self._video_index,
            "encoder_note": self._video.error,
        }
        self.doc["summary"] = _jsonable(summary)
        return self.flush()

    def flush(self) -> Path:
        """Rewrite ``episode.json`` atomically."""
        path = self.run_dir / "episode.json"
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(_jsonable(self.doc), f, indent=1)
        os.replace(tmp, path)
        return path


def load_episode(run_dir: str | os.PathLike) -> dict[str, Any]:
    """Parsed ``<run_dir>/episode.json``."""
    with open(Path(run_dir) / "episode.json") as f:
        return json.load(f)
