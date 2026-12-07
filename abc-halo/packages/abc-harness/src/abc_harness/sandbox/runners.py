"""Interpreter runners: in the caller's process, or in a sandboxed child process."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from .. import contract as C
from ..errors import InfrastructureError, SandboxCrashed
from ..sdk import RemoteRefusal
from .executor import LOST_STATE, CellExecutor, InfraAbort, cell_line
from .protocol import Channel, ProtocolError, roundtrip
from .server import BackendServer, Refusal

_VALID_STATUS = ("ok", "error", "unreachable", "timeout", "budget_exhausted")
_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MAX_IMAGE_SIDE_PX = 4096
# Signals a process raises against itself (bad memory access, abort, bad instruction).
# A child that dies from one of these while running cell code was killed by that code,
# e.g. numpy stride or array-interface tricks; it is a policy error, not infrastructure.
_SELF_INFLICTED_SIGNALS = frozenset(
    {signal.SIGSEGV, signal.SIGBUS, signal.SIGILL, signal.SIGFPE, signal.SIGABRT, signal.SIGSYS}
)


def _timeout_message(limit_s: float, *, wall: bool) -> str:
    what = (
        f"wall-clock limit of {limit_s:g} s"
        if wall
        else f"compute limit of {limit_s:g} s (time in robot calls excluded)"
    )
    return f"TimeoutError: the cell exceeded its {what}. {LOST_STATE}"


def _restarted(status: str, error: str) -> dict:
    return {"status": status, "stdout": "", "error": error, "images": [], "restart": True}


class _InProcessTransport:
    def __init__(self, server: BackendServer):
        self._server = server

    def call(self, op: str, args: dict) -> Any:
        try:
            value = self._server.handle(op, roundtrip(args), line=cell_line())
        except Refusal as r:
            raise RemoteRefusal(r.kind, r.message) from None
        except InfrastructureError:
            raise InfraAbort() from None
        return roundtrip(value)


class InProcessRunner:
    def __init__(self, server: BackendServer, limits: C.SessionLimits, wall_timeout_s: float):
        self.server = server
        self.limits = limits
        self.wall_timeout_s = wall_timeout_s
        self._t0 = 0.0
        self.restarts = 0
        self.landlock_abi: int | None = None
        self._new()

    def _over(self) -> bool:
        if self.server.in_call:
            return False
        elapsed_s = time.monotonic() - self._t0
        if elapsed_s > self.wall_timeout_s:
            return True
        return elapsed_s - self.server.backend_time > self.limits.cell_compute_timeout_s

    def _new(self) -> None:
        self.executor = CellExecutor(
            _InProcessTransport(self.server),
            {**self.limits.to_dict(), "sdk_profile": self.server.profile.name},
            timeout_check=self._over,
        )

    def run(self, code: str, index: int) -> dict:
        self._t0 = time.monotonic()
        try:
            out = self.executor.run(code, index)
        except InfraAbort:
            out = {"status": "error", "stdout": self.executor.out.getvalue(), "error": None}
            out.update(images=[], restart=False)
        if out["status"] == "timeout":
            elapsed_s = time.monotonic() - self._t0
            wall = elapsed_s > self.wall_timeout_s
            limit_s = self.wall_timeout_s if wall else self.limits.cell_compute_timeout_s
            out["error"] = _timeout_message(limit_s, wall=wall)
            out["restart"] = True
        if out.get("restart"):
            self.restarts += 1
            self._new()
        return out

    def abort(self) -> None:
        pass

    def close(self) -> None:
        pass


def _child_env(workdir: str) -> dict:
    return {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "HOME": workdir,
        "TMPDIR": workdir,
    }


class _Child:
    """One sandbox interpreter process, its pipes, stderr file and work directory."""

    def __init__(
        self, python: str, limits: C.SessionLimits, startup_timeout_s: float, sdk_profile: str
    ):
        self.proc: subprocess.Popen | None = None
        self.chan: Channel | None = None
        self.landlock_abi = 0
        self.workdir = tempfile.mkdtemp(prefix="abc-harness-ep-")
        self._errfile = tempfile.TemporaryFile(prefix="abc-harness-stderr-")
        try:
            self._start(python, limits, startup_timeout_s, sdk_profile)
        except BaseException:
            self.kill()
            raise

    def _start(
        self, python: str, limits: C.SessionLimits, startup_timeout_s: float, sdk_profile: str
    ) -> None:
        from .child import BOOTSTRAP

        os.chmod(self.workdir, 0o700)
        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        self.chan = Channel(c2p_r, p2c_w)
        args = [
            str(p2c_r),
            str(c2p_w),
            json.dumps({**limits.to_dict(), "sdk_profile": sdk_profile}),
            _PKG_PARENT,
        ]
        try:
            self.proc = subprocess.Popen(
                [python, "-I", "-c", BOOTSTRAP, *args],
                cwd=self.workdir,
                env=_child_env(self.workdir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._errfile,
                pass_fds=(p2c_r, c2p_w),
                close_fds=True,
                start_new_session=True,
            )
        except OSError as e:
            raise SandboxCrashed(f"could not start sandbox interpreter {python!r}: {e}") from None
        finally:
            os.close(p2c_r)
            os.close(c2p_w)
        if not self.chan.poll(startup_timeout_s):
            raise SandboxCrashed(
                f"sandbox interpreter did not start within {startup_timeout_s:g} s"
            )
        try:
            msg = self.chan.recv()
        except (EOFError, ProtocolError, OSError) as e:
            raise SandboxCrashed(
                f"sandbox interpreter failed to start: {e}\n{self.stderr_tail()}"
            ) from None
        if not isinstance(msg, dict) or msg.get("t") != "ready":
            raise SandboxCrashed(f"Expected a 'ready' handshake from the sandbox, got {msg!r}")
        self.landlock_abi = int(msg.get("landlock_abi") or 0)

    def stderr_tail(self, n_bytes: int = 2000) -> str:
        try:
            self._errfile.seek(0, os.SEEK_END)
            self._errfile.seek(max(0, self._errfile.tell() - n_bytes))
            return self._errfile.read().decode("utf-8", "replace")
        except (OSError, ValueError):
            return ""

    def self_inflicted_signal(self) -> signal.Signals | None:
        """The fatal signal the child raised against itself, once it has exited."""
        try:
            rc = self.proc.wait(timeout=2) if self.proc else None
        except subprocess.TimeoutExpired:
            return None
        if rc is None or rc >= 0 or -rc not in _SELF_INFLICTED_SIGNALS:
            return None
        return signal.Signals(-rc)

    def kill(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if self.chan is not None:
            self.chan.close()
        self._errfile.close()
        shutil.rmtree(self.workdir, ignore_errors=True)

    def shutdown(self) -> None:
        if self.proc is not None and self.proc.poll() is None and self.chan is not None:
            try:
                self.chan.send({"t": "shutdown"})
                self.proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.kill()


class SubprocessRunner:
    def __init__(
        self,
        server: BackendServer,
        limits: C.SessionLimits,
        wall_timeout_s: float,
        python: str,
        startup_timeout_s: float,
    ):
        self.server = server
        self.limits = limits
        self.wall_timeout_s = wall_timeout_s
        self.python = python
        self.startup_timeout_s = startup_timeout_s
        self.restarts = 0
        self.child: _Child | None = _Child(python, limits, startup_timeout_s, server.profile.name)

    @property
    def landlock_abi(self) -> int | None:
        return None if self.child is None else self.child.landlock_abi

    def _restart(self) -> None:
        self.abort()
        self.restarts += 1
        self.child = _Child(
            self.python, self.limits, self.startup_timeout_s, self.server.profile.name
        )

    def _crash(self, why: str) -> SandboxCrashed:
        child = self.child
        tail = child.stderr_tail().strip() if child else ""
        rc = child.proc.poll() if child and child.proc else None
        self.abort()
        msg = f"sandbox interpreter crashed ({why}; exit code {rc})"
        if tail:
            msg += f"\n--- child stderr (tail) ---\n{tail}"
        return SandboxCrashed(msg)

    def _lost(self, why: str) -> dict:
        """The child stopped answering: a policy error if cell code killed it."""
        sig = self.child.self_inflicted_signal() if self.child else None
        if sig is None:
            raise self._crash(why)
        self._restart()
        return _restarted(
            "error", f"InterpreterCrash: the interpreter died from {sig.name}. {LOST_STATE}"
        )

    def run(self, code: str, index: int) -> dict:
        if self.child is None or self.child.chan is None:
            raise SandboxCrashed("sandbox interpreter is not running (previous crash)")
        chan = self.child.chan
        t0 = time.monotonic()
        try:
            chan.send({"t": "run", "code": code, "index": index})
        except OSError as e:
            return self._lost(f"send failed: {e}")
        while True:
            elapsed_s = time.monotonic() - t0
            compute_left_s = self.limits.cell_compute_timeout_s - (
                elapsed_s - self.server.backend_time
            )
            wall_left_s = self.wall_timeout_s - elapsed_s
            if min(compute_left_s, wall_left_s) <= 0 or not chan.poll(
                min(compute_left_s, wall_left_s)
            ):
                wall = wall_left_s <= compute_left_s
                limit_s = self.wall_timeout_s if wall else self.limits.cell_compute_timeout_s
                self._restart()
                return _restarted("timeout", _timeout_message(limit_s, wall=wall))
            try:
                msg = chan.recv()
            except (EOFError, OSError) as e:
                return self._lost(f"connection lost: {type(e).__name__}")
            except ProtocolError as e:
                raise self._crash(f"protocol error: {e}") from None
            if not isinstance(msg, dict):
                raise self._crash("protocol error: message is not a dict")
            t = msg.get("t")
            if t == "call":
                try:
                    value = self.server.handle(
                        str(msg.get("op")), msg.get("args"), line=msg.get("line")
                    )
                    reply = {"t": "reply", "ok": True, "value": value}
                except Refusal as r:
                    reply = {"t": "reply", "ok": False, "kind": r.kind, "message": r.message}
                except InfrastructureError:
                    self.abort()  # the backend failed; this episode cannot continue
                    raise
                try:
                    chan.send(reply)
                except OSError as e:
                    return self._lost(f"send failed: {e}")
            elif t == "result":
                out = self._validate(msg)
                if out.get("restart"):
                    self._restart()
                return out
            else:
                raise self._crash(f"protocol error: unexpected message type {t!r}")

    def _validate(self, msg: dict) -> dict:
        status = msg.get("status")
        if status not in _VALID_STATUS:
            raise self._crash(f"protocol error: bad status {status!r}")
        err = msg.get("error")
        raw_images = msg.get("images")
        images = []
        for im in (raw_images if isinstance(raw_images, list) else [])[
            : self.limits.max_images_per_cell
        ]:
            if not isinstance(im, dict):
                continue
            a = im.get("array")
            if not (
                isinstance(a, np.ndarray)
                and a.dtype == np.uint8
                and a.ndim == 3
                and a.shape[2] == 3
            ):
                continue
            if a.shape[0] > _MAX_IMAGE_SIDE_PX or a.shape[1] > _MAX_IMAGE_SIDE_PX:
                continue
            meta = im.get("meta") if isinstance(im.get("meta"), dict) else {}
            try:
                json.dumps(meta)
            except (TypeError, ValueError):
                meta = {}
            t = im.get("time_s")
            images.append(
                {
                    "camera": str(im.get("camera", "image"))[:64],
                    "label": str(im.get("label", ""))[:200],
                    "time_s": float(t) if isinstance(t, (int, float)) else 0.0,
                    "array": a,
                    "meta": meta,
                }
            )
        return {
            "status": status,
            "stdout": str(msg.get("stdout") or ""),
            "error": None if err is None else str(err),
            "images": images,
            "restart": bool(msg.get("restart")),
        }

    def abort(self) -> None:
        if self.child is not None:
            self.child.kill()
            self.child = None

    def close(self) -> None:
        if self.child is not None:
            self.child.shutdown()
            self.child = None
