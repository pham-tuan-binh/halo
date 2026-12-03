"""Isolation hygiene: import allowlist, builtins, attribute guard, child process."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest
from abc_harness import FakeBackend, HarnessSession
from abc_harness.contract import SessionLimits


@pytest.fixture(scope="module")
def sub():
    limits = SessionLimits(cell_compute_timeout_s=5.0, max_memory_mb=5000)
    s = HarnessSession(FakeBackend(), limits, sandbox="subprocess")
    yield s
    s.close()


@pytest.fixture(scope="module")
def inproc():
    s = HarnessSession(
        FakeBackend(), SessionLimits(cell_compute_timeout_s=5.0), sandbox="inprocess"
    )
    yield s
    s.close()


FORBIDDEN = [
    "import os",
    "import sys",
    "import subprocess",
    "import socket",
    "import pathlib",
    "import importlib",
    "import ctypes",
    "import builtins",
    "from numpy import ctypeslib",
    "import numpy.ctypeslib",
    "from numpy.lib import npyio",
    "from numpy import load",
    "from numpy.lib.format import open_memmap",
    "from numpy import *",
    "from . import x",
    "open('/etc/hostname')",
    "exec('1')",
    "eval('1')",
    "compile('1', 'x', 'exec')",
    "breakpoint()",
    "input()",
    "globals()",
    "vars(np)",
    "__import__('os')",
    "__builtins__",
    "getattr(np, '__dict__')",
    "(lambda: 0).__globals__",
    "().__class__.__base__.__subclasses__()",
    "type(robot).move.__globals__",
    "robot._transport",
    "np.load",
    "np.lib.format",
    "np.zeros(3).tofile",
    "np.ndarray.tofile",
    "getattr(np, 'lo' + 'ad')",
    "import json\njson.codecs",
    "import dataclasses\ndataclasses.sys",
    "def g():\n    yield 1\ng().gi_frame",
    "np.core",
    "np._core",
    # str.format resolves {0.attr} fields itself, outside the rewritten attribute loads.
    "'{0._transport}'.format(robot)",
    "'{0.__globals__}'.format(robot.move)",
    "'{r._transport}'.format_map({'r': robot})",
    "str.format('{0._transport}', robot)",
    # typing.get_type_hints and singledispatch.register eval() annotation strings.
    "import typing\ntyping.get_type_hints",
    "from typing import get_type_hints",
    "import functools\nfunctools.singledispatch",
    "from functools import singledispatchmethod",
    "import time\ntime.sleep(0)",
    "from time import sleep",
    # Rewriting __module__ must not make a library class count as cell-defined.
    "import functools\ndef f(): pass\n"
    "functools.update_wrapper(type(robot), f, assigned=('__module__',), updated=())\n"
    "robot._transport",
    # Attribute stores are guarded too: no monkeypatching modules or library classes.
    "np.zeros = None",
    "import math\ndel math.pi",
    "type(robot).move = None",
    "Pose.offset = None",
    "class K:\n    def peek(self, o):\n        return o.__transport\nK().peek(robot)",
    "raise KeyboardInterrupt",
]


@pytest.mark.parametrize("code", FORBIDDEN)
def test_forbidden_code_is_an_error(sub, inproc, code):
    for s in (sub, inproc):
        r = s.run_cell(code)
        assert r.status == "error", (code, r.stdout)


ALLOWED = [
    ("import numpy as np\nimport math\nmath.floor(np.pi)", "3\n"),
    ("from collections import deque\nlen(deque([1, 2]))", "2\n"),
    ("import json, re\njson.dumps(re.findall(r'\\d', 'a1b2'))", '\'["1", "2"]\'\n'),
    ("float(np.linalg.det(np.eye(3)))", "1.0\n"),
    # numpy's C code imports private submodules through the cell's builtins.
    ("m = np.zeros((4, 4), dtype=bool)\nint(m.sum()) + int(np.median([1, 2, 3]))", "2\n"),
    ("float(np.ma.masked_array([1.0, 5.0], [0, 1]).mean())", "1.0\n"),
    (
        "a = np.arange(6.0).reshape(3, 2)\nfloat(np.percentile(a, 50) + np.std(a) * 0 + np.cov(a.T)[0, 0])",
        "6.5\n",
    ),
    ("round(float(np.random.default_rng(0).normal()), 3)", "0.126\n"),
    (
        "from dataclasses import dataclass\n@dataclass\nclass P:\n    x: int\n    _y: int = 2\nP(1)._y",
        "2\n",
    ),
    (
        "class A:\n    def __init__(self):\n        self._c = 5\nclass B(A):\n    def __init__(self):\n        super().__init__()\nB()._c",
        "5\n",
    ),
    ("import time\nt = time.monotonic()\ntype(t).__name__", "'float'\n"),
    ("import statistics, itertools, functools, random\nstatistics.mean([1, 3])", "2\n"),
    ("'{0} {1:.2f} {x[0]!r} {0:>{2}}'.format('a', 1.5, 3, x=['b'])", "\"a 1.50 'b'   a\"\n"),
    ("'{p.position[0]}'.format(p=Pose((0.5, 0, 0)))", "'0.5'\n"),
    (
        "class K:\n    def __init__(self):\n        self.__v = 4\n"
        "    def get(self):\n        return self.__v\nK().get()",
        "4\n",
    ),
    ("f = robot.look('top')\nf.note = 'x'\nf.note", "'x'\n"),
    (
        "import functools\ndef deco(fn):\n    @functools.wraps(fn)\n"
        "    def inner(*a):\n        return fn(*a) + 1\n    return inner\n"
        "@deco\ndef g(x):\n    return x\ng(1), g.__name__",
        "(2, 'g')\n",
    ),
    (
        "import typing\nclass Q(typing.Protocol):\n    pass\nclass R(Q):\n"
        "    def __init__(self):\n        self._v = 7\nR()._v",
        "7\n",
    ),
]


@pytest.mark.parametrize("code,expected", ALLOWED)
def test_allowed_code_runs(sub, inproc, code, expected):
    for s in (sub, inproc):
        r = s.run_cell(code)
        assert (r.status, r.stdout) == ("ok", expected), r.error


def test_child_environment_is_scrubbed(monkeypatch):
    monkeypatch.setenv("ABC_HARNESS_CANARY", "s3cret-canary")
    with HarnessSession(FakeBackend(), sandbox="subprocess") as s:
        pid = s._runner.child.proc.pid
        with open(f"/proc/{pid}/environ", "rb") as f:
            env = dict(kv.split(b"=", 1) for kv in f.read().split(b"\0") if kv)
        assert b"ABC_HARNESS_CANARY" not in env
        assert not any(b"s3cret" in v for v in env.values())
        assert set(env) <= {
            b"PATH",
            b"LANG",
            b"LC_ALL",
            b"OPENBLAS_NUM_THREADS",
            b"OMP_NUM_THREADS",
            b"MKL_NUM_THREADS",
            b"NUMEXPR_NUM_THREADS",
            b"PYTHONDONTWRITEBYTECODE",
            b"PYTHONHASHSEED",
            b"HOME",
            b"TMPDIR",
        }
        assert os.readlink(f"/proc/{pid}/cwd") == s._runner.child.workdir


def test_child_inherits_only_rpc_fds():
    with HarnessSession(FakeBackend(), sandbox="subprocess") as s:
        pid = s._runner.child.proc.pid
        fds = sorted(int(x) for x in os.listdir(f"/proc/{pid}/fd"))
        targets = [os.readlink(f"/proc/{pid}/fd/{fd}") for fd in fds]
        # stdin/stdout -> /dev/null, stderr -> parent temp file, two RPC pipes, and
        # /dev/urandom which numpy.random opens in the child before lockdown.
        assert sum(t.startswith("pipe:") for t in targets) == 2
        others = [t for t in targets if not t.startswith("pipe:")]
        assert targets[:2] == ["/dev/null", "/dev/null"]
        assert all(t in ("/dev/null", "/dev/urandom") or t.startswith("/tmp/") for t in others)
        with open(f"/proc/{pid}/limits") as f:
            limit = next(ln.split()[3] for ln in f if ln.startswith("Max open files"))
        assert int(limit) == len(fds)


def test_canary_file_is_unreadable(tmp_path, sub):
    canary = tmp_path / "canary.txt"
    canary.write_text("top-secret")
    for code in (
        f"open({str(canary)!r}).read()",
        f"np.loadtxt({str(canary)!r})",
        f"np.fromfile({str(canary)!r})",
        f"np.genfromtxt({str(canary)!r})",
    ):
        r = sub.run_cell(code)
        assert r.status == "error"
        assert "top-secret" not in r.stdout + (r.error or "")


def test_child_has_rlimits(sub):
    pid = sub._runner.child.proc.pid
    with open(f"/proc/{pid}/limits") as f:
        rows = {ln[:26].strip(): ln[26:].split() for ln in f.read().splitlines()[1:]}
    assert rows["Max file size"][0] == "0"
    assert rows["Max address space"][0] == str(5000 * 1024 * 1024)


def test_audit_hook_blocks_open_and_processes(tmp_path):
    # The hook is the layer below the AST guard; exercise it directly in a fresh interpreter.
    canary = tmp_path / "canary.txt"
    canary.write_text("top-secret")
    script = (
        "from abc_harness.sandbox.child import _install_audit_hook\n"
        "import os, subprocess\n"
        "_install_audit_hook()\n"
        f"for fn in (lambda: open({str(canary)!r}).read(), lambda: os.listdir('/'), lambda: os.system('true'),\n"
        "           lambda: subprocess.run(['true'])):\n"
        "    try:\n"
        "        fn(); print('ALLOWED')\n"
        "    except PermissionError:\n"
        "        print('blocked')\n"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert out.stdout.split() == ["blocked"] * 4, out.stderr


def test_time_sleep_is_refused_with_a_pointer_to_robot_wait(sub):
    r = sub.run_cell("import time\ntime.sleep(1)")
    assert r.status == "error" and "robot.wait" in r.error


def _run_isolated(script: str) -> list[str]:
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return out.stdout.split()


def test_landlock_denies_files_and_tcp_without_the_audit_hook(tmp_path):
    # Landlock is the layer below the audit hook: it must hold even if a cell escapes Python.
    canary = tmp_path / "canary.txt"
    canary.write_text("top-secret")
    script = (
        "import ctypes, socket\n"
        "from abc_harness.sandbox.child import _landlock\n"
        "abi = _landlock(ctypes)\n"
        "print(abi)\n"
        f"for fn in (lambda: open({str(canary)!r}).read(), lambda: open('/etc/hostname').read(),\n"
        "           lambda: socket.create_connection(('127.0.0.1', 9), timeout=1)):\n"
        "    try:\n"
        "        fn(); print('ALLOWED')\n"
        "    except PermissionError:\n"
        "        print('blocked')\n"
        "    except OSError as e:\n"
        "        print('blocked' if e.errno == 13 else f'errno{e.errno}')\n"
    )
    abi, *results = _run_isolated(script)
    if abi == "0":
        pytest.skip("kernel without Landlock")
    assert results == ["blocked"] * 3


def test_sealed_descriptor_table_refuses_new_sockets():
    # Landlock does not cover UDP or pathname Unix sockets; the full fd table does.
    script = (
        "import socket\n"
        "from abc_harness.sandbox.child import _seal_file_descriptors\n"
        "_seal_file_descriptors()\n"
        "for family, kind in ((socket.AF_INET, socket.SOCK_DGRAM), (socket.AF_UNIX, socket.SOCK_STREAM)):\n"
        "    try:\n"
        "        socket.socket(family, kind); print('ALLOWED')\n"
        "    except OSError as e:\n"
        "        print(e.errno)\n"
    )
    assert _run_isolated(script) == ["24", "24"]  # EMFILE


def test_session_reports_landlock_and_child_cannot_spawn(sub):
    assert sub.isolation["sandbox"] == "subprocess"
    pid = sub._runner.child.proc.pid
    with open(f"/proc/{pid}/status") as f:
        assert "NoNewPrivs:\t1" in f.read()
    with open(f"/proc/{pid}/limits") as f:
        assert any(ln.startswith("Max processes") and ln.split()[2] == "0" for ln in f)
    if sub.isolation["landlock_abi"] == 0:
        pytest.skip("kernel without Landlock")
    assert sub.isolation["landlock_abi"] >= 1


def test_child_exits_when_parent_is_killed():
    script = (
        "import sys, time\n"
        "from abc_harness import FakeBackend, HarnessSession\n"
        "s = HarnessSession(FakeBackend())\n"
        "print(s._runner.child.proc.pid, flush=True)\n"
        "s._runner.child.chan.send({'t': 'run', 'code': 'while True:\\n    pass', 'index': 1})\n"
        "time.sleep(60)\n"
    )
    parent = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    child_pid = int(parent.stdout.readline())
    parent.kill()
    parent.wait()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and _alive(child_pid):
        time.sleep(0.1)
    assert not _alive(child_pid)


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False
