"""The Space's settings, all from the environment (Space variables and secrets), read in one place.

| Variable | Meaning | Default |
| --- | --- | --- |
| ``ABC_SPACE_DATA`` | folder of the curated recordings (``index.json``, ``episodes/``, ``scenes/``, ``assets/``) | ``data`` next to the app |
| ``ABC_SPACE_DATA_URL`` | where the browser fetches recordings from, when not from this server (an HF dataset ``resolve`` URL) | served here at ``/data`` |
| ``ABC_SPACE_WEB`` | the viewer's static files | ``web`` next to the app |
| ``ABC_SPACE_CONTRACT`` | the rollout contract live sessions run under | ``contracts/signal-v3-cap20.yaml`` |
| ``ABC_SPACE_WORKDIR`` | live sessions' scenes, frames and state | ``/tmp/abc-space`` |
| ``ABC_SPACE_MAX_SESSIONS`` | simulators running at once | 2 |
| ``ABC_SPACE_MEMORY_GB`` | memory budget for their scenes (each task's measured peak) | 12 |
| ``ABC_SPACE_IDLE_S`` / ``ABC_SPACE_MAX_SESSION_S`` | a session ends after this long idle / this long in total | 300 / 1800 |
| ``ABC_SPACE_CELL_WALL_S`` | wall-clock cap on one step (the harness's own per-cell compute cap is shorter) | 90 |
| ``ABC_SPACE_BASE_URL`` | OpenAI-compatible endpoint of the served model (secret) | none: model mode off |
| ``ABC_SPACE_MODEL`` | model id at that endpoint | none |
| ``ABC_SPACE_API_KEY`` | its key (secret; sent as the bearer token, never shown, logged or sent to the browser) | none |
| ``ABC_SPACE_LIVE`` | ``0`` serves the viewer and recordings only, with no simulator | ``1`` |
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .session import Limits

HERE = Path(__file__).resolve().parent.parent


def _default_contract() -> Path:
    built = HERE / "contracts" / "signal-v3-cap20.yaml"
    return built if built.is_file() else HERE.parent / "configs" / "signal-v3-cap20.yaml"


@dataclass(frozen=True)
class SpaceConfig:
    data: Path = HERE / "data"
    data_url: str = ""
    web: Path = HERE / "web"
    contract: Path = field(default_factory=_default_contract)
    workdir: Path = Path("/tmp/abc-space")
    limits: Limits = Limits()
    live: bool = True
    base_url: str = ""
    model: str = ""
    api_key: str = field(default="", repr=False)

    @property
    def model_enabled(self) -> bool:
        return bool(self.base_url and self.model)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> SpaceConfig:
        e = os.environ if env is None else env
        limits = Limits(
            max_sessions=int(e.get("ABC_SPACE_MAX_SESSIONS", Limits.max_sessions)),
            memory_budget_gb=float(e.get("ABC_SPACE_MEMORY_GB", Limits.memory_budget_gb)),
            idle_timeout_s=float(e.get("ABC_SPACE_IDLE_S", Limits.idle_timeout_s)),
            max_session_s=float(e.get("ABC_SPACE_MAX_SESSION_S", Limits.max_session_s)),
            cell_wall_s=float(e.get("ABC_SPACE_CELL_WALL_S", Limits.cell_wall_s)),
        )
        return cls(
            data=Path(e.get("ABC_SPACE_DATA", HERE / "data")),
            data_url=e.get("ABC_SPACE_DATA_URL", ""),
            web=Path(e.get("ABC_SPACE_WEB", HERE / "web")),
            contract=Path(e["ABC_SPACE_CONTRACT"])
            if e.get("ABC_SPACE_CONTRACT")
            else _default_contract(),
            workdir=Path(e.get("ABC_SPACE_WORKDIR", "/tmp/abc-space")),
            limits=limits,
            live=e.get("ABC_SPACE_LIVE", "1") != "0",
            base_url=e.get("ABC_SPACE_BASE_URL", ""),
            model=e.get("ABC_SPACE_MODEL", ""),
            api_key=e.get("ABC_SPACE_API_KEY", ""),
        )
