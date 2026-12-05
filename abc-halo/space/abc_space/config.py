"""The Space's settings, all from the environment (Space variables and secrets); nothing is hard-coded.

| Variable | Meaning | Default |
| --- | --- | --- |
| ``ABC_SPACE_DATASETS`` | teacher sets: ``name=<folder or hf://owner/repo[@rev][/subdir]>[|images=..][|episodes=..];...`` | none |
| ``ABC_SPACE_SAVED`` | saved model episodes JSONL: a local path or ``hf://owner/repo[@rev]/<file>`` | none |
| ``ABC_SPACE_CONTRACTS`` | ``name=path;...`` training-contract YAMLs; the first is the default | ``contracts/*.yaml`` |
| ``ABC_SPACE_BASE_URL`` | OpenAI-compatible endpoint of the served model (secret) | none: model mode off |
| ``ABC_SPACE_MODEL`` | model id at that endpoint | none |
| ``ABC_SPACE_API_KEY`` | its key (secret; sent as the bearer token, never shown or logged) | none |
| ``ABC_SPACE_MAX_EPISODE_S`` | wall-clock cap per live episode | 600 |
| ``ABC_SPACE_REQUEST_TIMEOUT_S`` | per-request timeout for the model | the contract's |
| ``ABC_SPACE_WORKDIR`` | where live episodes write images, traces and videos | ``/tmp/abc-space`` |
| ``ABC_SPACE_KEEP_RUNS`` | finished live episodes kept on disk | 20 |
| ``ABC_SPACE_VIDEO_FPS`` | third-person video frame rate when the viewer asks for video | 4 |
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def _pairs(value: str) -> dict[str, str]:
    out = {}
    for item in filter(None, (s.strip() for s in value.split(";"))):
        name, sep, spec = item.partition("=")
        if sep:
            out[name.strip()] = spec.strip()
        else:
            out[Path(item).stem] = item
    return out


def _default_contracts() -> dict[str, str]:
    """``contracts/`` of the Space build, else the monorepo's signal contracts (local runs)."""
    folder = HERE / "contracts"
    if not folder.is_dir():
        folder = HERE.parent / "baseline-sample" / "signal" / "configs"
        return {
            stem: str(folder / f"{stem}.yaml")
            for stem in ("signal-v3", "signal-v2-frozen")
            if (folder / f"{stem}.yaml").is_file()
        }
    order = {"signal-v3": 0, "signal-v2-frozen": 1}
    paths = sorted(folder.glob("*.yaml"), key=lambda p: (order.get(p.stem, 9), p.stem))
    return {p.stem: str(p) for p in paths}


@dataclass(frozen=True)
class SpaceConfig:
    datasets: str = ""
    saved: str = ""
    contracts: dict[str, str] = field(default_factory=dict)
    base_url: str = ""
    model: str = ""
    api_key: str = field(default="", repr=False)
    max_episode_s: float = 600.0
    request_timeout_s: float | None = None
    workdir: Path = Path("/tmp/abc-space")
    keep_runs: int = 20
    video_fps: float = 4.0

    @property
    def model_enabled(self) -> bool:
        return bool(self.base_url and self.model)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> SpaceConfig:
        e = os.environ if env is None else env
        timeout = e.get("ABC_SPACE_REQUEST_TIMEOUT_S")
        return cls(
            datasets=e.get("ABC_SPACE_DATASETS", ""),
            saved=e.get("ABC_SPACE_SAVED", ""),
            contracts=_pairs(e["ABC_SPACE_CONTRACTS"])
            if e.get("ABC_SPACE_CONTRACTS")
            else _default_contracts(),
            base_url=e.get("ABC_SPACE_BASE_URL", ""),
            model=e.get("ABC_SPACE_MODEL", ""),
            api_key=e.get("ABC_SPACE_API_KEY", ""),
            max_episode_s=float(e.get("ABC_SPACE_MAX_EPISODE_S", 600)),
            request_timeout_s=float(timeout) if timeout else None,
            workdir=Path(e.get("ABC_SPACE_WORKDIR", "/tmp/abc-space")),
            keep_runs=int(e.get("ABC_SPACE_KEEP_RUNS", 20)),
            video_fps=float(e.get("ABC_SPACE_VIDEO_FPS", 4)),
        )


def fetch_file(spec: str) -> Path:
    """A local path as is; ``hf://owner/repo[@rev]/<path>`` downloaded from a dataset repo."""
    if not spec.startswith("hf://"):
        return Path(spec).expanduser()
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    owner, repo_rev, *rest = spec[len("hf://") :].split("/")
    repo, _, revision = repo_rev.partition("@")
    return Path(
        hf_hub_download(
            f"{owner}/{repo}",
            "/".join(rest),
            repo_type="dataset",
            revision=revision or None,
            token=os.environ.get("HF_TOKEN") or None,
        )
    )
