"""Runtime speed and memory patches for upstream ABC-Sim, selected by profile."""

from __future__ import annotations

PROFILES = ("baseline", "default")
_active = "default"


def configure(profile: str = "default") -> None:
    """Select the process-wide profile; ``baseline`` leaves upstream untouched."""
    global _active
    if profile not in PROFILES:
        raise ValueError(f"Expected profile in {PROFILES}, got {profile!r}")
    _active = profile


def active_profile() -> str:
    return _active
