"""Model-facing robot SDK and per-episode cell runtime for code-as-policy agents."""

from __future__ import annotations

from .contract import CONTRACT_VERSION
from .errors import BackendError, InfrastructureError, SandboxCrashed
from .fake import FakeBackend
from .sdk import SDK_DESCRIPTION, describe_sdk
from .session import HarnessSession

__all__ = [
    "CONTRACT_VERSION",
    "BackendError",
    "FakeBackend",
    "HarnessSession",
    "InfrastructureError",
    "SDK_DESCRIPTION",
    "SandboxCrashed",
    "describe_sdk",
]
