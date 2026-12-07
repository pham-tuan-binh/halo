"""Per-episode HarnessSession that runs cells against a robot backend."""

from __future__ import annotations

import sys
import threading
import time
from typing import Any, Literal

from . import contract as C
from .errors import BackendError, InfrastructureError, SandboxCrashed
from .sandbox.runners import InProcessRunner, SubprocessRunner
from .sandbox.server import BackendServer
from .sdk import describe_sdk

__all__ = ["HarnessSession", "InfrastructureError", "SandboxCrashed", "BackendError"]

SandboxMode = Literal["subprocess", "inprocess"]


class HarnessSession:
    """Per-episode interpreter bound to one backend, exposing one SDK profile.

    One cell runs at a time; independent sessions may run concurrently in
    threads. Interpreter state persists across cells until a timeout, memory
    error or interpreter crash restarts it.
    """

    def __init__(
        self,
        backend: C.RobotBackend,
        limits: C.SessionLimits | None = None,
        sandbox: SandboxMode = "subprocess",
        *,
        max_backend_calls_per_cell: int = 10_000,
        cell_wall_timeout_s: float = 900.0,
        startup_timeout_s: float = 60.0,
        python: str | None = None,
        sdk_profile: str = "full",
        depth_provider: C.DepthProvider | None = None,
    ):
        if sandbox not in ("subprocess", "inprocess"):
            raise ValueError(f"Expected sandbox in ('subprocess', 'inprocess'), got {sandbox!r}")
        self.backend = backend
        limits = limits or C.SessionLimits()
        self.limits = limits
        self.sandbox = sandbox
        self._server = BackendServer(
            backend, max_backend_calls_per_cell, sdk_profile, depth_provider
        )
        self.sdk_profile = sdk_profile
        self.depth_provider = depth_provider
        self.info = self._server.info()
        self.sdk_description: str = describe_sdk(self.info, limits, sdk_profile)
        self._lock = threading.Lock()
        self._closed = False
        self._broken: str | None = None
        self.cells_run = 0
        if sandbox == "subprocess":
            self._runner: Any = SubprocessRunner(
                self._server,
                limits,
                cell_wall_timeout_s,
                python or sys.executable,
                startup_timeout_s,
            )
        else:
            self._runner = InProcessRunner(self._server, limits, cell_wall_timeout_s)

    @property
    def done_requested(self) -> bool:
        """Whether `done()` was called in any cell of this episode."""
        return self._server.done

    @property
    def done_message(self) -> str:
        return self._server.done_message

    @property
    def interpreter_restarts(self) -> int:
        return self._runner.restarts

    @property
    def isolation(self) -> dict[str, Any]:
        """Sandbox mode and the Landlock ABI enforced on the child (0 = unavailable)."""
        return {"sandbox": self.sandbox, "landlock_abi": self._runner.landlock_abi}

    def _rejected(self, why: str) -> C.CellResult:
        return C.CellResult(
            status="rejected",
            stdout="",
            error=why,
            images=[],
            motions=[],
            physics_steps=0,
            compute_time_s=0.0,
        )

    def run_cell(self, code: str) -> C.CellResult:
        """Run one cell; raise `InfrastructureError` for failures the policy did not cause."""
        with self._lock:
            if self._closed:
                raise RuntimeError("HarnessSession is closed")
            if self._broken:
                raise SandboxCrashed(f"session unusable after an earlier failure: {self._broken}")
            if not isinstance(code, str):
                return self._rejected(f"Expected the cell as a str, got {type(code).__name__}")
            if not code.strip():
                return self._rejected("empty cell: nothing to execute")
            if len(code) > self.limits.max_cell_chars:
                return self._rejected(
                    f"cell too long: {len(code)} characters > limit {self.limits.max_cell_chars}; "
                    "split it into several cells"
                )
            self.cells_run += 1
            self._server.begin_cell()
            t0 = time.monotonic()
            try:
                out = self._runner.run(code, self.cells_run)
            except InfrastructureError as e:
                self._broken = str(e).splitlines()[0]
                e.partial_result = self._result(
                    {"status": "error", "stdout": "", "error": str(e), "images": []}, t0
                )
                raise
            except BaseException as e:
                self._retire(e)
                raise
            if self._server.interrupted is not None:  # inprocess: model code may have swallowed it
                self._retire(self._server.interrupted)
                raise self._server.interrupted
            err = self._server.infra_error
            if err is not None:  # inprocess: model code may have swallowed it
                self._broken = str(err)
                err.partial_result = self._result({**out, "status": "error", "error": str(err)}, t0)
                raise err
            return self._result(out, t0)

    def _retire(self, e: BaseException) -> None:
        # Ctrl-C or a bug while the child or backend was mid-call leaves the protocol and
        # the backend in an unknown state, so the interpreter and the session are retired.
        self._broken = f"cell {self.cells_run} interrupted by {type(e).__name__}"
        self._runner.abort()

    def _result(self, out: dict, t0: float) -> C.CellResult:
        motions = list(self._server.motions)
        status = out["status"]
        error = out.get("error")
        budget = next((m for m in motions if m.status == "budget_exhausted"), None)
        if budget is not None and status != "timeout":
            if status != "budget_exhausted":
                note = f"BudgetExhausted: {budget.message or 'the physics budget ran out during this cell'}"
                error = f"{error}\n{note}" if error else note
            status = "budget_exhausted"
        stdout = out.get("stdout") or ""
        cap = self.limits.max_stdout_chars
        # The child caps its own output; this guards the inprocess path and a misbehaving child.
        if len(stdout) > cap + 200:
            stdout = stdout[:cap] + f"\n...[output truncated: {len(stdout) - cap} more characters]"
        images = [
            C.ImageRef(
                camera=im["camera"],
                label=im["label"],
                time_s=im["time_s"],
                array=im["array"],
                meta=im["meta"],
            )
            for im in out.get("images") or []
        ]
        return C.CellResult(
            status=status,
            stdout=stdout,
            error=error,
            images=images,
            motions=motions,
            physics_steps=int(sum(int(m.physics_steps) for m in motions)),
            compute_time_s=max(0.0, time.monotonic() - t0 - self._server.backend_time),
            done_requested=self._server.done_in_cell,
            done_message=self._server.done_message if self._server.done_in_cell else "",
            motion_lines=list(self._server.motion_lines),
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._runner.close()

    def __enter__(self) -> HarnessSession:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        # Best effort for sessions that were never closed: never leave a child behind.
        try:
            if not self._closed:
                self._runner.close()
        except Exception:
            pass
