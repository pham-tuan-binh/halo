"""Infrastructure failures, kept stdlib-only so other packages can subclass them cheaply."""

from __future__ import annotations

from typing import Any


class InfrastructureError(RuntimeError):
    """The harness could not run a cell for reasons outside the policy's control.

    Episodes ending with it are excluded from policy-failure statistics.
    `partial_result` is a `CellResult` (status `"error"`) holding the motions the
    failing cell had already executed, or None.
    """

    def __init__(self, message: str, partial_result: Any | None = None):
        super().__init__(message)
        self.partial_result = partial_result


class SandboxCrashed(InfrastructureError):
    """The interpreter process was killed from outside, failed to start, or broke the protocol."""


class BackendError(InfrastructureError):
    """The robot backend raised an exception: a backend bug or a simulator crash."""
