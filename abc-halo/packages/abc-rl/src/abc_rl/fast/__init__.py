"""Speed and memory profiles for the ABC-Sim backend, selected once per process.

``default`` changes no result: a reused simulator gives the same scene, physics and
scores as a fresh one, and the shared render context gives the same pixels.
``isolated`` builds a fresh simulator for every episode. ``render_lite`` (2048 px
shadow map, 4x MSAA) and ``render_no_shadows`` trade RGB fidelity for render time
and memory; physics, scores and depth are unchanged. Measurements: ``docs/abc_perf.md``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

from .pool import EnvPool, IdleEnv


@dataclass(frozen=True)
class Profile:
    """One named set of backend options."""

    name: str
    #: keep the simulator of a closed backend and reset it in place for the next episode
    reuse_env: bool = True
    #: idle simulators kept per process (most recently used first)
    pool_size: int = 1
    #: compiled scene models an upstream randomizer keeps (put_bottles, chess); None = upstream
    scene_model_cache_size: int | None = 2
    #: shadow map side in px; None keeps the scene's value (8192 in the ABC scenes)
    shadow_size: int | None = None
    #: offscreen multisampling; None keeps the scene's value (16)
    msaa_samples: int | None = None
    #: draw shadows in RGB images (depth never has them)
    shadows: bool = True


PROFILES = {
    "default": Profile("default"),
    "isolated": Profile("isolated", reuse_env=False, scene_model_cache_size=None),
    "render_lite": Profile("render_lite", shadow_size=2048, msaa_samples=4),
    "render_no_shadows": Profile(
        "render_no_shadows", shadow_size=1024, msaa_samples=4, shadows=False
    ),
}
_profile = PROFILES[os.environ.get("ABC_RL_PROFILE", "default")]
pool = EnvPool(_profile.pool_size if _profile.reuse_env else 0)


def configure(profile: str = "default", **overrides) -> Profile:
    """Select the process-wide profile, optionally overriding its fields; returns it."""
    global _profile
    if profile not in PROFILES:
        raise ValueError(f"Expected profile in {sorted(PROFILES)}, got {profile!r}")
    _profile = replace(PROFILES[profile], **overrides)
    pool.resize(_profile.pool_size if _profile.reuse_env else 0)
    return _profile


def active_profile() -> Profile:
    return _profile


__all__ = ["PROFILES", "EnvPool", "IdleEnv", "Profile", "active_profile", "configure", "pool"]
