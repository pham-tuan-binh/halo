"""Behaviour of HarnessSession in both sandbox modes against FakeBackend."""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import pytest
from abc_harness import BackendError, FakeBackend, HarnessSession, SandboxCrashed
from abc_harness.contract import SessionLimits
from abc_harness.sdk import SDK_DESCRIPTION

MODES = ("inprocess", "subprocess")


@pytest.fixture(params=MODES)
def mode(request):
    return request.param


def _session(mode, backend=None, **limits):
    lim = SessionLimits(**{"cell_compute_timeout_s": 2.0, **limits})
    return HarnessSession(backend or FakeBackend(), lim, sandbox=mode)


def test_state_persists_across_cells(mode):
    with _session(mode) as s:
        assert s.run_cell("def lift(p, dz):\n    return p.offset(dz=dz)\nk = 41").status == "ok"
        r = s.run_cell("k += 1\nprint(k)\nlift(robot.state().left.pose, 0.1).position[2]")
        assert r.status == "ok"
        assert r.stdout.splitlines() == ["42", "0.35"]


def test_last_expression_is_echoed_and_none_is_not(mode):
    with _session(mode) as s:
        assert s.run_cell("[1, 2][0] + 1").stdout == "2\n"
        assert s.run_cell("None").stdout == ""


def test_syntax_error_reports_cell_relative_line(mode):
    with _session(mode) as s:
        r = s.run_cell("x = 1\ny = (\n")
        assert r.status == "error"
        assert "<cell 1>" in r.error and "SyntaxError" in r.error


def test_runtime_error_traceback_has_no_host_paths(mode):
    with _session(mode) as s:
        s.run_cell("def f(v):\n    return 1 / v")
        r = s.run_cell("a = 1\nf(0)")
        assert r.status == "error"
        assert 'File "<cell 2>", line 2' in r.error
        assert 'File "<cell 1>", line 2' in r.error
        assert "ZeroDivisionError" in r.error
        assert "/" + "home" not in r.error and "abc_harness" not in r.error


def test_empty_and_oversize_cells_are_rejected(mode):
    with _session(mode, max_cell_chars=50) as s:
        assert s.run_cell("   \n").status == "rejected"
        r = s.run_cell("x = 1\n" * 20)
        assert r.status == "rejected" and "too long" in r.error
        assert s.cells_run == 0


def test_motion_steps_counted_when_later_statement_fails(mode):
    fb = FakeBackend()
    with _session(mode, fb) as s:
        r = s.run_cell("robot.move(left=(0.4, 0.2, 0.2))\nrobot.wait(0.5)\nundefined_name")
        assert r.status == "error"
        assert len(r.motions) == 2
        assert r.physics_steps == sum(m.physics_steps for m in r.motions) == fb.physics_steps > 0


def test_unreachable_is_reported_and_executes_nothing(mode):
    fb = FakeBackend()
    with _session(mode, fb) as s:
        r = s.run_cell("robot.move(left=(0.4, 0.2, 0.2))\nrobot.move(left=(2.0, 0.0, 0.1))")
        assert r.status == "unreachable"
        assert "UnreachableError" in r.error and "left" in r.error and "residual_m" in r.error
        assert [m.status for m in r.motions] == ["ok", "unreachable"]
        assert r.motions[1].physics_steps == 0
        assert r.physics_steps == r.motions[0].physics_steps


def test_unreachable_is_catchable(mode):
    with _session(mode) as s:
        code = (
            "try:\n    robot.move(right=(0.4, -0.2, -0.3))\n"
            "except UnreachableError as e:\n    print(e.result.status, e.failure['arm'])"
        )
        r = s.run_cell(code)
        assert r.status == "ok"
        assert r.stdout == "unreachable right\n"


def test_budget_exhausted_status_and_latch(mode):
    fb = FakeBackend(physics_budget=600)
    with _session(mode, fb) as s:
        r = s.run_cell("try:\n    robot.wait(5.0)\nexcept BudgetExhausted:\n    print('caught')")
        assert r.status == "budget_exhausted"
        assert r.physics_steps == 600 and r.stdout == "caught\n"
        calls = fb.execute_calls
        r = s.run_cell("robot.wait(0.1)")
        assert r.status == "budget_exhausted" and r.motions == []
        assert fb.execute_calls == calls


def test_done_blocks_further_motion_without_touching_backend(mode):
    fb = FakeBackend()
    with _session(mode, fb) as s:
        r = s.run_cell("done('placed it')")
        assert r.done_requested and r.done_message == "placed it" and s.done_requested
        calls = fb.execute_calls
        r = s.run_cell("robot.home()")
        assert r.status == "error" and "EpisodeOver" in r.error
        assert fb.execute_calls == calls
        assert not r.done_requested


def test_episode_over_from_backend(mode):
    fb = FakeBackend()
    with _session(mode, fb) as s:
        fb.finish()
        r = s.run_cell("robot.wait(0.1)")
        assert r.status == "error" and "EpisodeOver" in r.error
        assert [m.status for m in r.motions] == ["episode_over"]


def test_timeout_kills_infinite_loop_and_restarts(mode):
    with _session(mode, cell_compute_timeout_s=0.5) as s:
        s.run_cell("keep = 1")
        t0 = time.monotonic()
        r = s.run_cell("robot.wait(0.2)\nwhile True:\n    pass")
        assert r.status == "timeout"
        assert time.monotonic() - t0 < 5
        assert "restarted" in r.error
        assert len(r.motions) == 1 and r.physics_steps > 0
        r = s.run_cell("keep")
        assert r.status == "error" and "NameError" in r.error
        assert s.run_cell("robot.state().physics_steps").status == "ok"
        assert s.interpreter_restarts == 1


class _SlowBackend(FakeBackend):
    def execute(self, waypoints):
        time.sleep(0.6)
        return super().execute(waypoints)


def test_compute_time_excludes_backend_time(mode):
    with _session(mode, _SlowBackend(), cell_compute_timeout_s=0.5) as s:
        r = s.run_cell("robot.wait(0.1)\nrobot.wait(0.1)")
        assert r.status == "ok"
        assert r.compute_time_s < 0.5


def test_memory_limit_is_policy_error_and_restarts():
    with _session("subprocess", max_memory_mb=1024) as s:
        s.run_cell("keep = 1")
        r = s.run_cell("big = np.ones((40000, 40000))")
        assert r.status == "error" and "MemoryError" in r.error
        assert s.run_cell("keep").status == "error"
        assert s.run_cell("1 + 1").stdout == "2\n"


def test_show_returns_images_and_drops_extra(mode):
    with _session(mode, max_images_per_cell=2) as s:
        r = s.run_cell(
            "f = robot.look('top')\nshow(f, 'raw')\nshow(annotate(f, grid=40), 'grid')\nshow(f, 'extra')"
        )
        assert r.status == "ok"
        assert [(i.camera, i.label) for i in r.images] == [("top", "raw"), ("image", "grid")]
        assert r.images[0].array.shape == (120, 160, 3) and r.images[0].array.dtype == np.uint8
        assert r.images[0].meta["intrinsics"]
        assert "dropped" in r.stdout


def test_unknown_camera_lists_valid_ids(mode):
    with _session(mode) as s:
        r = s.run_cell("robot.look('front')")
        assert r.status == "error" and "ValueError" in r.error and "left_wrist" in r.error


def test_backend_exception_is_infrastructure_error(mode):
    class Broken(FakeBackend):
        def execute(self, waypoints):
            if self.execute_calls >= 1:
                raise RuntimeError("simulator exploded")
            return super().execute(waypoints)

    with _session(mode, Broken()) as s:
        with pytest.raises(BackendError) as ei:
            s.run_cell("robot.wait(0.1)\ntry:\n    robot.wait(0.1)\nexcept Exception:\n    pass")
        partial = ei.value.partial_result
        assert partial is not None and len(partial.motions) == 1 and partial.physics_steps > 0
        with pytest.raises(SandboxCrashed):
            s.run_cell("1")


def test_backend_is_not_called_again_after_it_failed(mode):
    class Broken(FakeBackend):
        def execute(self, waypoints):
            self.execute_calls += 1
            raise RuntimeError("simulator exploded")

    fb = Broken()
    with _session(mode, fb) as s:
        code = "for _ in range(3):\n    try:\n        robot.wait(0.1)\n    except BaseException:\n        pass"
        with pytest.raises(BackendError):
            s.run_cell(code)
    assert fb.execute_calls == 1


def test_self_inflicted_child_crash_is_a_policy_error_and_restarts():
    with _session("subprocess") as s:
        s.run_cell("keep = 1\nrobot.wait(0.1)")
        crash = (
            "from numpy.lib.stride_tricks import as_strided\n"
            "robot.wait(0.1)\n"
            "float(as_strided(np.zeros(1), shape=(2,), strides=(1 << 44,))[1])"
        )
        r = s.run_cell(crash)
        assert r.status == "error" and "SIGSEGV" in r.error and "restarted" in r.error
        assert len(r.motions) == 1 and r.physics_steps > 0
        assert s.run_cell("keep").status == "error"
        assert s.run_cell("robot.state().physics_steps").stdout.strip() == str(2 * r.physics_steps)
        assert s.interpreter_restarts == 1


def test_interrupt_retires_the_interpreter_and_breaks_the_session(mode):
    class Interrupted(FakeBackend):
        def execute(self, waypoints):
            raise KeyboardInterrupt

    s = _session(mode, Interrupted())
    child = getattr(s._runner, "child", None)
    with pytest.raises(KeyboardInterrupt):
        s.run_cell("try:\n    robot.wait(0.1)\nexcept BaseException:\n    pass")
    if child is not None:
        assert child.proc.poll() is not None and not os.path.exists(child.workdir)
    with pytest.raises(SandboxCrashed, match="interrupted"):
        s.run_cell("1")
    s.close()


def test_failed_child_start_leaves_no_workdir(monkeypatch):
    import tempfile

    made = []
    real = tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kw: made.append(real(**kw)) or made[-1])
    with pytest.raises(SandboxCrashed, match="could not start"):
        HarnessSession(FakeBackend(), sandbox="subprocess", python="/nonexistent/python3")
    assert made and not any(os.path.exists(d) for d in made)


def test_child_crash_is_sandbox_crashed():
    with _session("subprocess", cell_compute_timeout_s=10.0) as s:
        pid = s._runner.child.proc.pid
        threading.Timer(0.3, os.kill, (pid, 9)).start()
        with pytest.raises(SandboxCrashed) as ei:
            s.run_cell("while True:\n    pass")
        assert ei.value.partial_result is not None


def test_two_sessions_do_not_share_state(mode):
    a, b = _session(mode), _session(mode)
    try:
        a.run_cell("secret = 'A'\nimport random\nrandom.seed(1)")
        r = b.run_cell("secret")
        assert r.status == "error" and "NameError" in r.error
        a.run_cell("robot.move(left=(0.5, 0.1, 0.1))")
        assert b.run_cell("robot.state().left.pose.position[0]").stdout == "0.3\n"
    finally:
        a.close()
        b.close()


def test_concurrent_sessions_in_threads(mode):
    results = {}

    def run(name, x):
        with _session(mode) as s:
            s.run_cell(f"tag = {name!r}")
            for _ in range(3):
                s.run_cell(f"robot.move(left=({x}, 0.2, 0.15))\nrobot.wait(0.05)")
            results[name] = (
                s.run_cell("tag").stdout,
                s.run_cell("robot.state().left.pose.position[0]").stdout,
            )

    threads = [threading.Thread(target=run, args=(n, x)) for n, x in (("a", 0.35), ("b", 0.55))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == {"a": ("'a'\n", "0.35\n"), "b": ("'b'\n", "0.55\n")}


def test_close_removes_workdir_and_child():
    s = _session("subprocess")
    child = s._runner.child
    workdir = child.workdir
    assert os.path.isdir(workdir)
    s.close()
    assert not os.path.exists(workdir)
    assert child.proc.poll() is not None


@pytest.mark.parametrize("mode", MODES)
def test_sdk_description_example_runs(mode):
    with _session(mode) as s:
        text = s.sdk_description
        example = text.split("```python\n", 1)[1].split("```", 1)[0]
        r = s.run_cell(example)
    assert r.status == "ok", r.error
    assert [m.status for m in r.motions] == ["ok"] * 4
    assert "cannot reach" not in r.stdout and len(r.images) == 1


@pytest.mark.parametrize(
    "snippet",
    [
        "quat_from_axes(approach=(1, 0, 0), closing=(0, 0, 1))",
        "show(annotate(f, grid=True))",
        "top_down(yaw) == rpy(0, math.pi, yaw)",
        "try: robot.move(left=p)\n      except UnreachableError as e: print(e)",
    ],
)
def test_sdk_description_inline_snippets_run(snippet):
    assert snippet in SDK_DESCRIPTION
    prelude = "f = robot.look('top')\nyaw = 0.3\np = (0.4, 0.2, 0.1)\n"
    code = prelude + "\n".join(line.strip() for line in snippet.splitlines())
    with _session("inprocess") as s:
        r = s.run_cell(code)
    assert r.status == "ok", r.error


def test_sdk_description_is_specialised():
    with _session("inprocess") as s:
        text = s.sdk_description
    for needle in (
        "top_down(yaw=0.0)",
        "UnreachableError",
        "left_wrist",
        "0.0 = fully closed",
        "+y to the robot's left",
    ):
        assert needle in text
