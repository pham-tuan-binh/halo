"""Cell executor that owns one interpreter namespace."""

from __future__ import annotations

import ast
import contextlib
import sys
import threading
import traceback
import types
from collections.abc import Callable
from typing import Any

from ..sdk import BudgetExhausted, CellContext, UnreachableError, build_namespace
from . import guard
from .source_check import SandboxViolation, check_and_transform


def cell_line() -> int | None:
    """The line of the running cell's own statement (its outermost ``<cell N>`` frame), or None outside a cell.

    Recorded beside each motion for viewers of an episode; never part of what the cell or the model reads.
    """
    frame, line = sys._getframe(1), None
    while frame is not None:
        if frame.f_code.co_filename.startswith("<cell"):
            line = frame.f_lineno
        frame = frame.f_back
    return line


class CellTimeout(BaseException):
    """Raised in an inprocess cell by the watchdog once the time limit is exceeded.

    A BaseException so that `except Exception` does not catch it; the watchdog
    raises it again every poll, so a bare `except:` does not stop it either.
    """


class InfraAbort(BaseException):
    """Unwinds an inprocess cell after a backend failure; the session raises the real error."""


class _CappedWriter:
    def __init__(self, cap: int):
        self.cap = int(cap)
        self.parts: list[str] = []
        self.size = 0
        self.overflow = 0

    def write(self, s: Any) -> int:
        s = str(s)
        room = self.cap - self.size
        if room > 0:
            self.parts.append(s[:room])
            self.size += min(len(s), room)
        self.overflow += max(0, len(s) - max(room, 0))
        return len(s)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False

    def getvalue(self) -> str:
        out = "".join(self.parts)
        if self.overflow:
            out += f"\n...[output truncated: {self.overflow} more characters]"
        return out


MAX_ECHO_CHARS = 2000
MAX_ERROR_CHARS = 4000
LOST_STATE = (
    "The interpreter was restarted: all variables and helper functions from earlier "
    "cells were lost (the robot itself kept its state)."
)


class CellExecutor:
    """One interpreter namespace that runs cells and reports their outcome.

    With `timeout_check` the executor runs in the caller's process: a watchdog
    thread enforces the timeout and a real Ctrl-C propagates. Without it, it is
    the sandbox child: the parent enforces the timeout, and `sys.stdout` and
    `sys.stderr` are redirected into the cell output during a cell.
    """

    def __init__(
        self,
        transport: Any,
        limits: dict,
        *,
        timeout_check: Callable[[], bool] | None = None,
    ):
        self.limits = dict(limits)
        self.timeout_check = timeout_check
        self.out = _CappedWriter(self.limits.get("max_stdout_chars", 4000))
        self.ctx = CellContext(self.limits.get("max_images_per_cell", 4), self.out.write)
        self.sources: dict[str, list[str]] = {}
        # dataclasses looks up sys.modules[cls.__module__] for classes defined in a cell.
        sys.modules.setdefault(guard.CELL_MODULE, types.ModuleType(guard.CELL_MODULE))
        ns = build_namespace(transport, self.ctx, self.limits.get("sdk_profile", "full"))
        ns["__builtins__"] = guard.make_builtins(self._print)
        ns["__name__"] = guard.CELL_MODULE
        ns["__doc__"] = None
        self.namespace = ns

    def _print(
        self,
        *args: Any,
        sep: str | None = " ",
        end: str | None = "\n",
        file: Any = None,
        flush: bool = False,
    ) -> None:
        sep = " " if sep is None else sep
        end = "\n" if end is None else end
        self.out.write(sep.join(str(a) for a in args) + end)

    def _format_exc(self, exc: BaseException) -> str:
        frames = traceback.StackSummary.extract(
            traceback.walk_tb(exc.__traceback__), lookup_lines=False
        )
        lines = []
        for f in frames:
            if not f.filename.startswith("<cell"):
                continue
            lines.append(f'  File "{f.filename}", line {f.lineno}, in {f.name}\n')
            src = self.sources.get(f.filename)
            if src and f.lineno and 0 < f.lineno <= len(src):
                lines.append("    " + src[f.lineno - 1].strip() + "\n")
        head = ["Traceback (most recent call last):\n"] if lines else []
        try:
            tail = traceback.format_exception_only(type(exc), exc)
        except Exception:
            tail = [f"{type(exc).__name__}\n"]
        text = "".join(head + lines + tail).rstrip()
        if len(text) > MAX_ERROR_CHARS:
            text = (
                text[: MAX_ERROR_CHARS // 2]
                + "\n...[traceback trimmed]...\n"
                + text[-MAX_ERROR_CHARS // 2 :]
            )
        return text

    @contextlib.contextmanager
    def _watchdog(self) -> Any:
        """Interrupt the cell thread with `CellTimeout` once `timeout_check()` is true.

        Used in inprocess mode only, where the cell cannot be killed. The async
        exception is delivered between bytecodes, so tight loops are interrupted
        but a single long numpy call is not.
        """
        check = self.timeout_check
        if check is None:
            yield
            return
        import ctypes

        set_async_exc = ctypes.pythonapi.PyThreadState_SetAsyncExc
        tid = ctypes.c_ulong(threading.get_ident())
        lock = threading.Lock()
        active = [True]
        stop = threading.Event()

        def watch() -> None:
            # Re-fire every poll so a bare `except:` in model code cannot swallow it.
            while not stop.wait(0.02):
                if check():
                    with lock:
                        if active[0]:
                            set_async_exc(tid, ctypes.py_object(CellTimeout))

        thread = threading.Thread(target=watch, name="abc-harness-watchdog", daemon=True)
        thread.start()
        try:
            yield
        finally:
            with lock:
                active[0] = False
                set_async_exc(tid, None)  # drop an exception that was not delivered yet
            stop.set()
            thread.join()

    def run(self, code: str, index: int) -> dict:
        """Execute `code`; return a dict with status, stdout, error, images and restart."""
        self.out = _CappedWriter(self.limits.get("max_stdout_chars", 4000))
        self.ctx.begin(self.out.write)
        filename = f"<cell {index}>"
        result: dict[str, Any] = {"status": "ok", "error": None, "restart": False}
        try:
            tree = ast.parse(code, filename=filename, mode="exec")
        except SyntaxError as e:
            return self._finish(result, "error", self._format_exc(e))
        except (ValueError, MemoryError, RecursionError) as e:
            return self._finish(result, "error", f"{type(e).__name__}: {e}")
        try:
            tree = check_and_transform(tree)
        except SandboxViolation as e:
            where = f' File "{filename}", line {e.lineno}\n' if e.lineno else ""
            return self._finish(result, "error", f"{where}SandboxError: {e}")
        except RecursionError:
            return self._finish(result, "error", "SyntaxError: cell is nested too deeply")
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = tree.body.pop()
        self.sources[filename] = code.splitlines()
        try:
            body_code = compile(tree, filename, "exec")
            last_code = (
                compile(ast.Expression(last.value), filename, "eval") if last is not None else None
            )
        except (SyntaxError, ValueError, RecursionError) as e:
            return self._finish(result, "error", self._format_exc(e))

        redirect = (
            contextlib.ExitStack() if self.timeout_check is not None else _redirect_std(self.out)
        )
        try:
            with redirect, self._watchdog():
                exec(body_code, self.namespace)
                if last_code is not None:
                    value = eval(last_code, self.namespace)
                    if value is not None:
                        r = repr(value)
                        if len(r) > MAX_ECHO_CHARS:
                            r = r[:MAX_ECHO_CHARS] + f"...[{len(r) - MAX_ECHO_CHARS} more chars]"
                        self.out.write(r + "\n")
                        self.namespace["_"] = value
        except CellTimeout:
            return self._finish(result, "timeout", None)
        except InfraAbort:
            raise
        except KeyboardInterrupt as e:
            if self.timeout_check is not None:
                raise
            return self._finish(result, "error", self._format_exc(e))
        except UnreachableError as e:
            return self._finish(result, "unreachable", self._format_exc(e))
        except BudgetExhausted as e:
            return self._finish(result, "budget_exhausted", self._format_exc(e))
        except MemoryError as e:
            result["restart"] = True
            msg = f"{self._format_exc(e)}\nThe cell exceeded the memory limit. {LOST_STATE}"
            return self._finish(result, "error", msg)
        except BaseException as e:  # any model error, including SystemExit
            return self._finish(result, "error", self._format_exc(e))
        return self._finish(result, "ok", None)

    def _finish(self, result: dict, status: str, error: str | None) -> dict:
        result["status"] = status
        result["error"] = error
        result["stdout"] = self.out.getvalue()
        result["images"] = list(self.ctx.images)
        return result


@contextlib.contextmanager
def _redirect_std(writer: Any) -> Any:
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = writer
    try:
        yield
    finally:
        sys.stdout, sys.stderr = old_out, old_err
