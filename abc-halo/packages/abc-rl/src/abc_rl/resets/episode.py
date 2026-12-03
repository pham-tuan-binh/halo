"""A reset state as an episode consumes it: the row record and its restore at reset.

A dataset row's ``reset`` (a ``ResetState`` dict, or its JSON) names the type,
index and difficulty, carries the encoded simulator snapshot, and one sentence
describing what the first camera image shows anyway. ``AbcCodeEnv.reset`` builds
the scene as usual (backend, then perturbation) and calls ``apply_reset``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from ..backend.snapshot import SimSnapshot, restore_state


@dataclass
class ResetState:
    """One validated start state and what it was built from (a dataset row's ``reset``)."""

    task: str
    seed: int
    perturbation: str
    type: str
    index: int
    difficulty: str
    situation: str
    params: dict[str, Any]
    native_reward: float
    noop_success: bool
    release_success: bool
    attempts: int
    state: str = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_row(cls, value: dict[str, Any] | str) -> ResetState:
        d = json.loads(value) if isinstance(value, str) else value
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})

    def record(self) -> dict[str, Any]:
        """What the trace keeps: everything but the snapshot."""
        return {k: v for k, v in self.to_dict().items() if k != "state"}


def apply_reset(backend: Any, value: dict[str, Any] | str, *, task: str, seed: int) -> ResetState:
    """Restore the row's reset state onto a freshly built ``backend`` as the episode start.

    Raises ``ValueError`` when the state belongs to another task or seed, and
    ``SnapshotMismatch`` when the scene (randomization, perturbation) differs from
    the one it was generated on.
    """
    reset = ResetState.from_row(value)
    if reset.task != task or int(reset.seed) != int(seed):
        raise ValueError(
            f"Expected a reset state of ({task!r}, seed {seed}), got ({reset.task!r}, "
            f"seed {reset.seed})"
        )
    restore_state(backend, SimSnapshot.from_b64(reset.state), episode_start=True)
    return reset


def situated_instruction(instruction: str, reset: ResetState | None) -> str:
    """The task's instruction plus the reset state's one sentence, if any."""
    if reset is None or not reset.situation:
        return instruction
    return f"{instruction} Start: {reset.situation}"
