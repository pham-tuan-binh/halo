"""abc-halo tests. Those that need Halo skip unless it imports (``abc-halo/.venv-halo``)."""

from __future__ import annotations

import importlib.util

import pytest

HALO_AVAILABLE = importlib.util.find_spec("halo") is not None


@pytest.fixture
def isolated_registry():
    """Undo the env types a test registers (Halo's registry is process-global)."""
    from halo.environments.registry import _environment_registry

    before = dict(_environment_registry)
    yield
    for name in set(_environment_registry) - set(before):
        del _environment_registry[name]
    _environment_registry.update(before)
