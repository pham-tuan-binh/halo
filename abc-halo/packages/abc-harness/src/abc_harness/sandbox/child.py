"""Entry point of the per-episode interpreter child process."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any

BOOTSTRAP = (
    "import sys; sys.path.insert(0, sys.argv[4]); "
    "from abc_harness.sandbox.child import main; main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])"
)

_BLOCKED_EVENT_PREFIXES = (
    "socket.",
    "ctypes.",
    "subprocess.",
    "shutil.",
    "os.exec",
    "os.spawn",
    "os.posix_spawn",
    "winreg.",
)
_BLOCKED_EVENTS = frozenset(
    {
        "open",
        "os.system",
        "os.fork",
        "os.forkpty",
        "os.kill",
        "os.killpg",
        "os.remove",
        "os.rename",
        "os.rmdir",
        "os.mkdir",
        "os.listdir",
        "os.scandir",
        "os.chdir",
        "os.chmod",
        "os.chown",
        "os.link",
        "os.symlink",
        "os.truncate",
        "os.putenv",
        "os.unsetenv",
        "os.startfile",
        "os.utime",
        "os.chflags",
        "os.lchown",
        "os.setxattr",
        "os.removexattr",
        "os.listxattr",
        "os.getxattr",
        "glob.glob",
        "sys.addaudithook",
        "builtins.input",
        "pdb.Pdb",
        "webbrowser.open",
        "import",
        "marshal.load",
        "marshal.loads",
        "pickle.find_class",
        "code.__new__",
        "function.__new__",
        "sys.setprofile",
        "sys.settrace",
        "cpython.run_command",
        "cpython.run_file",
        "mmap.__new__",
        "resource.setrlimit",
        "resource.prlimit",
        "fcntl.ioctl",
    }
)

# Landlock (Linux >= 5.13). Syscall numbers are shared by every architecture.
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1
_PR_SET_NO_NEW_PRIVS = 38
_PARENT_POLL_S = 0.5


def _set_limits(limits: dict) -> None:
    import resource

    mem = int(limits.get("max_memory_mb", 2048)) * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))


def _landlock(ctypes: Any) -> int:
    """Deny all filesystem access, TCP, abstract sockets and signals; return the ABI.

    Returns 0 (and changes nothing) when the kernel lacks Landlock. Applies to the
    calling thread and threads it starts later, so call it before starting any.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = libc.syscall(
        _SYS_LANDLOCK_CREATE_RULESET, None, ctypes.c_size_t(0), _LANDLOCK_CREATE_RULESET_VERSION
    )
    if abi < 1:
        return 0
    fs = (1 << 13) - 1  # ABI 1: execute, read/write files, read dirs, remove/make anything
    fs |= (1 << 13) if abi >= 2 else 0  # refer (cross-directory links and renames)
    fs |= (1 << 14) if abi >= 3 else 0  # truncate
    fs |= (1 << 15) if abi >= 5 else 0  # ioctl on devices
    net = 0b11 if abi >= 4 else 0  # bind and connect TCP
    scoped = 0b11 if abi >= 6 else 0  # abstract unix sockets and signals
    attr = (ctypes.c_uint64 * 3)(fs, net, scoped)
    size = 8 if abi < 4 else 16 if abi < 6 else 24  # the struct grew with each field
    fd = libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.c_size_t(size), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")
    try:
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
        if libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, fd, 0) != 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    finally:
        os.close(fd)
    return int(abi)


def _seal_file_descriptors() -> int:
    """Make the open descriptors the only ones the process can ever have; return their count.

    Gaps in the fd table are filled with copies of /dev/null (fd 0) and RLIMIT_NOFILE is
    set to the table size, so every later socket(), open() or pipe() fails with EMFILE.
    This covers UDP and pathname Unix sockets, which Landlock does not restrict.
    """
    import resource

    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    open_fds = [fd for fd in range(soft) if _is_open(fd)]
    top = open_fds[-1] + 1
    for fd in set(range(top)) - set(open_fds):
        os.dup2(0, fd)
    resource.setrlimit(resource.RLIMIT_NOFILE, (top, top))
    return top


def _is_open(fd: int) -> bool:
    try:
        os.fstat(fd)
        return True
    except OSError:
        return False


def _exit_with_parent() -> None:
    # A child busy in a cell never reads the pipe, so it would outlive a dead parent.
    parent = os.getppid()

    def watch() -> None:
        while True:
            time.sleep(_PARENT_POLL_S)
            if os.getppid() != parent:
                os._exit(0)

    threading.Thread(target=watch, name="abc-harness-parent-watch", daemon=True).start()


def _install_audit_hook() -> None:
    # Bound as locals so that a cell that reaches this module cannot edit the lists.
    blocked, prefixes = _BLOCKED_EVENTS, _BLOCKED_EVENT_PREFIXES

    def hook(event: str, args: tuple) -> None:
        if event in blocked or event.startswith(prefixes):
            raise PermissionError(f"operation {event!r} is not permitted in the robot sandbox")

    sys.addaudithook(hook)


def main(rfd: int, wfd: int, limits_json: str) -> None:
    limits = json.loads(limits_json)
    _set_limits(limits)
    import ctypes

    # numpy imports ctypes optionally; hide it before numpy loads so cells cannot reach it.
    sys.modules["ctypes"] = None  # type: ignore[assignment]
    sys.modules["_ctypes"] = None  # type: ignore[assignment]
    import importlib

    from abc_harness.sandbox import guard

    for m in guard.PRELOAD_MODULES:
        importlib.import_module(m)
    from abc_harness.sandbox.executor import CellExecutor, cell_line
    from abc_harness.sandbox.protocol import Channel
    from abc_harness.sdk import RemoteRefusal

    chan = Channel(rfd, wfd)

    class ChildTransport:
        __slots__ = ()

        def call(self, op: str, args: dict) -> object:
            chan.send({"t": "call", "op": op, "args": args, "line": cell_line()})
            reply = chan.recv()
            if reply.get("t") != "reply":
                os._exit(3)
            if reply.get("ok"):
                return reply.get("value")
            raise RemoteRefusal(str(reply.get("kind")), str(reply.get("message")))

    executor = CellExecutor(ChildTransport(), limits)
    # Warm up lazily initialised numpy machinery while imports can still read files.
    executor.run("x = np.zeros(3) @ np.ones(3); del x", 0)
    executor.sources.clear()
    sys.stdin = None  # type: ignore[assignment]
    landlock_abi = _landlock(ctypes)
    del ctypes
    _exit_with_parent()
    import resource

    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))  # no new processes or threads
    _seal_file_descriptors()
    _install_audit_hook()
    chan.send({"t": "ready", "pid": os.getpid(), "landlock_abi": landlock_abi})
    while True:
        try:
            msg = chan.recv()
        except EOFError:
            os._exit(0)
        t = msg.get("t")
        if t == "run":
            res = executor.run(str(msg.get("code", "")), int(msg.get("index", 0)))
            try:
                chan.send({"t": "result", **res})
            except MemoryError:
                res["images"] = []
                chan.send({"t": "result", **res})
        elif t == "shutdown":
            os._exit(0)
        else:
            os._exit(4)
