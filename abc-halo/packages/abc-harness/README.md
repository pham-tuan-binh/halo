# abc-harness

`abc-harness` is the model-facing Python SDK and the per-episode cell runtime
for code-as-policy robot agents. A policy (frozen VLM or scripted controller)
writes Python cells; each cell runs in a persistent, sandboxed interpreter that
can reach only the robot SDK, and the outcome comes back as a `CellResult`. The
package depends on the standard library and numpy only and knows nothing about
MuJoCo or ABC: a simulator or robot plugs in through the `RobotBackend`
protocol in `src/abc_harness/contract.py`.

Contents: Quickstart · Backend contract · Session API · SDK reference ·
SDK profiles · Isolation model · Implementing a backend · Tests · Limitations

## Quickstart

```bash
cd abc-halo && uv sync                                    # the workspace; abc-harness needs only numpy
uv run pytest packages/abc-harness -q                     # 154 passed in ~12 s
```

```python
from abc_harness import FakeBackend, HarnessSession
from abc_harness.contract import SessionLimits

with HarnessSession(FakeBackend(), SessionLimits(), sandbox="subprocess") as session:
    print(session.sdk_description[:60])  # text shown to the model at reset
    result = session.run_cell("robot.move(left=(0.4, 0.2, 0.1))\nrobot.state().left.pose")
    print(result.status, result.physics_steps, result.stdout)
```

Expect `ok 187 Pose(position=(0.400, 0.200, 0.100), quat=(0.000, 0.000, 1.000, 0.000))`:
the fake arm moves 0.187 m at 0.5 m/s, 187 physics steps of 2 ms.

## Backend contract

`contract.py` (owned by the lead; changes are announced in
`docs/COORDINATION.md`) defines the records and the `RobotBackend` protocol.
Its module docstring is the reference for frames and units:

| Item | Convention |
|---|---|
| Workspace frame `W` | metres; +x forward across the table, +y to the robot's left, +z up; z = 0 table surface; x = 0 line through the arm bases; y = 0 midway |
| Tool frame `T` | origin at the grasp point, centred between the finger pads; +z approach, +y finger closing axis |
| `Pose` | `position` in `W`; `quat` = (w, x, y, z) rotating tool axes into `W` |
| Gripper | 0.0 closed .. 1.0 open |
| Time | physics steps; `BackendInfo.physics_dt_s`, `control_dt_s` |
| Camera | OpenCV axes (+x right, +y down, +z optical axis); `intrinsics` = (fx, fy, cx, cy) in px; depth in metres along the optical axis |

A backend implements `info()`, `get_state()`, `render(camera, depth)`,
`execute(waypoints) -> MotionResult` and `home_waypoint()`. `execute` checks
every waypoint first; if any is unreachable it returns status `unreachable` and
executes nothing. It never raises for policy-caused failures. An exception from
any backend method is an infrastructure failure.

## Session API

```python
from abc_harness import FakeBackend, HarnessSession
from abc_harness.contract import SessionLimits

session = HarnessSession(
    FakeBackend(),
    SessionLimits(),  # cell size, compute timeout, stdout, images per cell, memory
    sandbox="subprocess",  # or "inprocess" (debugging only, see Isolation model)
    max_backend_calls_per_cell=10_000,
    cell_wall_timeout_s=900.0,
    startup_timeout_s=60.0,
    python=None,  # interpreter for the child; default sys.executable
)
print(session.isolation)  # {'sandbox': 'subprocess', 'landlock_abi': 8} on this machine
result = session.run_cell("done('nothing to do')")
print(result.status, result.done_requested, session.done_requested, session.interpreter_restarts)
session.close()  # also a context manager
```

`CellResult.status`:

| Status | Cause |
|---|---|
| `ok` | cell ran to completion |
| `error` | syntax error, uncaught exception, refused import or attribute, memory limit, motion after `done()`, or the child killed by a signal it raised itself (SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT, SIGSYS) |
| `unreachable` | uncaught `UnreachableError` |
| `budget_exhausted` | any motion in the cell returned `budget_exhausted`, even if the cell caught the exception |
| `timeout` | compute time over `cell_compute_timeout_s` (default 20 s) or wall time over `cell_wall_timeout_s` |
| `rejected` | empty cell or longer than `max_cell_chars`; nothing ran |

A timeout, a memory error and a self-inflicted child crash restart the
interpreter with an empty namespace; the error text says so.
`interpreter_restarts` counts them.

`motions` lists every `backend.execute` result of the cell in order, including
motions before a later failing statement, a timeout or a crash;
`physics_steps` is their sum. `compute_time_s` is cell wall time minus time
spent inside backend calls, so a 3 s motion does not count against the compute
limit. `error` holds a traceback with line numbers relative to `<cell N>` and
no host paths. `images` are the cell's `show()` calls as `ImageRef` with
`camera` = the source camera id (`"image"` for arbitrary arrays), `label`,
`array`, `meta`.

`run_cell` raises `InfrastructureError` for failures the policy did not cause:
`SandboxCrashed` (child failed to start, was killed from outside, or broke the
protocol) and `BackendError` (the backend raised). Both carry
`partial_result`, a `CellResult` with the motions already executed. The
session is unusable afterwards. A `KeyboardInterrupt` during a cell kills the
child, propagates, and also leaves the session unusable. The classes live in
`abc_harness.errors` (stdlib only) and are re-exported from `abc_harness`.

After `done()`, or after a motion returned `episode_over` or
`budget_exhausted`, motion calls raise `EpisodeOver` or `BudgetExhausted`
inside the cell without reaching the backend.

## SDK reference

The exact model-facing text is `abc_harness.sdk.SDK_DESCRIPTION`, rendered
with the session limits and a section generated from `backend.info()` by
`describe_sdk(info, limits)`; it is the source of truth for the model, and
its worked example is executed by the tests. Names available in every cell:

| Name | Meaning |
|---|---|
| `robot.state()` | measured `RobotState`: `.left/.right` with `.pose`, `.gripper`, `.gripper_width_m`, `.joints` (rad); `.time_s`, `.physics_steps` |
| `robot.look(camera="top", depth=False)` | `Frame`: `.rgb`, `.depth`, `.width`, `.height`, `.camera`, `.intrinsics`, `.cam_to_workspace`, `.time_s` |
| `frame.pixel_to_world(u, v, z=0.0)` | ray through the pixel intersected with the plane at height z (W, m); NaN on a miss |
| `frame.deproject(u, v)` | W point from the depth image (needs `depth=True`) |
| `frame.project(xyz)` | pixel (u, v) of W point(s); (N, 3) -> (N, 2) |
| `frame.ray(u, v)` | (origin, unit direction) in W |
| `robot.info()` | `BackendInfo` as a dict |
| `robot.move(left=None, right=None, left_gripper=None, right_gripper=None, duration=None)` | one synchronized waypoint; a target is a `Pose` or an (x, y, z) tuple that keeps the current orientation |
| `robot.move_waypoints([{...}, ...])` | several timed waypoints with keys `left`, `right`, `left_gripper`, `right_gripper`, `duration` (s, relative to the previous waypoint) |
| `robot.gripper(left=None, right=None, duration=None)` | grippers only |
| `robot.wait(seconds)` | hold current targets for simulated seconds |
| `robot.home()` | `backend.home_waypoint()`: reset pose, grippers open |
| `show(frame_or_array, label="")` | attach an image to the cell result; at most `max_images_per_cell` (default 4), extras are dropped with a note in stdout; at most 2048 px per side |
| `annotate(image, points=[(u, v, "A")], grid=False)` | copy of the image with labelled markers and an optional labelled pixel grid |
| `done(message="")` | declare the task finished; the episode ends after the cell |
| `Pose(position, quat)` | validated, normalised `contract.Pose` subclass; `.offset(dx, dy, dz)`, `.with_position()`, `.with_quat()`, `.matrix()`, `.approach`, `.closing_axis` |
| `top_down(yaw=0.0)` | approach = W -z; yaw = 0 closes the fingers along W y with tool +x = W -x; positive yaw is counter-clockwise seen from above; equals `(0, -sin(yaw/2), cos(yaw/2), 0)` |
| `rpy(roll, pitch, yaw)` | `Rz(yaw) @ Ry(pitch) @ Rx(roll)` applied to a W-aligned tool; `top_down(yaw) == rpy(0, pi, yaw)` |
| `quat_from_axes(approach, closing=None)` | tool +z along `approach`, tool +y as close as possible to `closing` |
| `quat_multiply`, `quat_conjugate`, `quat_to_matrix`, `quat_from_matrix`, `rotate` | quaternion algebra, (w, x, y, z) |
| `UnreachableError`, `BudgetExhausted`, `EpisodeOver`, `SDKError` | catchable in cells; `UnreachableError.result` / `.failure` come from the backend's `MotionResult` |
| `np`, `math` | preloaded |

Unreachable targets: the whole motion call is rejected before anything moves.
The `UnreachableError` message is the backend's `MotionResult.message`
followed by the `failure` fields (at least `waypoint` and `arm`) and "Nothing
in this motion call was executed." Motions earlier in the same cell did
execute and are in `CellResult.motions`.

Allowed imports: math, cmath, numpy, itertools, functools, collections,
dataclasses, typing, random, statistics, json, re, time, copy, heapq, bisect,
fractions. Refused names inside those, with the reason in the error:
`time.sleep` (it does not advance the simulation; the error points to
`robot.wait`), `typing.get_type_hints` and `functools.singledispatch*` (they
`eval` annotation strings outside the guard), and numpy file I/O and raw
memory (`np.load`, `np.fromfile`, `ndarray.tofile`, `ndarray.ctypes`, ...).

The last expression of a cell is echoed as its `repr`, truncated to 2000
characters, like a REPL.

## SDK profiles

`HarnessSession(..., sdk_profile=...)` picks the SDK surface a cell sees
(`src/abc_harness/profiles.py`). The parent enforces it: an operation outside
the profile is refused, and for an uncalibrated profile `look` returns only
the RGB array, so calibration never enters the cell process.

| Profile | Cell names | `robot.look` returns | Used by |
| --- | --- | --- | --- |
| `full` (default) | every name above, including `annotate`, `Frame`, `robot.info()` | `Frame`: RGB, optional depth, intrinsics, `cam_to_workspace`, `pixel_to_world`/`deproject`/`project`/`ray` | scripted controllers, frozen-VLM runs, tests |
| `minimal` | `robot` (`state`, `look`, `move`, `move_waypoints`, `gripper`, `wait`, `home`), `show`, `done`, `Pose` and the orientation helpers, the SDK exceptions, `np`, `math` | `CameraImage`: `.rgb`, `.width`, `.height`, `.camera`, `.time_s` | RL training on spatial reasoning without calibration |

The `minimal` SDK description says the cameras are uncalibrated and may move
between episodes, and suggests inferring positions by moving a gripper and
finding it in the image. It leaves out the workspace bounds and the backend
notes, which carry scene geometry. The `full` description is pinned byte for
byte by `tests/data/sdk_description_full.txt`.

## Isolation model

`subprocess` mode (default) starts one child interpreter per session, i.e. per
episode, in about 0.13 s, and restarts it after a timeout, a memory error or a
self-inflicted crash. From the outside in:

- **Process.** `python -I` with a scrubbed environment (`PATH=/usr/bin:/bin`,
  locale, BLAS thread counts of 1, `PYTHONHASHSEED=0`, `HOME`/`TMPDIR` = the
  work directory); no parent variable reaches the child. The cwd is a fresh
  `0700` temporary directory, deleted on close, restart and failed start. The
  child is in its own session, so a terminal Ctrl-C reaches only the parent.
- **Descriptors.** stdin/stdout are `/dev/null`, stderr is a parent-held
  temporary file (its tail is included in `SandboxCrashed`), plus the two RPC
  pipes and numpy's `/dev/urandom`. After lockdown the gaps in the fd table are
  filled and `RLIMIT_NOFILE` equals the table size, so no new file, socket or
  pipe can be created (EMFILE).
- **Kernel limits.** `RLIMIT_AS = max_memory_mb`, `RLIMIT_FSIZE = 0`,
  `RLIMIT_CORE = 0`, `RLIMIT_NPROC = 0` (no new processes or threads),
  `PR_SET_NO_NEW_PRIVS`.
- **Landlock.** After the allowed modules are preloaded, the child denies
  itself every filesystem access right (read, write, execute, ...), TCP bind
  and connect (ABI >= 4), and abstract Unix sockets and signals outside its
  domain (ABI >= 6). This holds even if cell code escapes Python entirely.
  `session.isolation["landlock_abi"]` reports the ABI in force; it is 8 on the
  development machine (Linux 7.0) and 0 on kernels without Landlock, where the
  child runs without this layer.
- **Audit hook.** `sys.addaudithook` refuses `open`, imports of modules not
  already loaded, process creation, sockets, ctypes, directory listing and
  filesystem mutation. Its block lists are bound in a closure, not read from
  module globals at call time.
- **Parent death.** A thread in the child polls its parent id every 0.5 s and
  exits when the parent is gone, even while a cell is running.
- **RPC.** The parent owns the backend. Messages are a length-prefixed JSON
  header plus raw numpy buffers (no pickle in either direction). A 640x480 RGB
  + depth frame is 2.15 MB and adds about 35 ms per `look` over in-process
  mode. The parent validates every request and every returned image.
- **Cell guard.** An AST pass refuses forbidden imports, star and relative
  imports, and names such as `__builtins__`/`__import__`. Every attribute load
  `a.b` becomes a guarded getattr that refuses dunder internals (`__globals__`,
  `__subclasses__`, `__dict__`, ...), frame and code objects, private
  attributes of objects whose class was not defined by a `class` statement in
  a cell, modules outside the allowlist, and the refused names above. Every
  attribute store or delete is checked the same way and refuses modules and
  library classes. `str.format` and `format_map` resolve `{0.attr}` fields
  through the same guard. Builtins exclude `open`, `exec`, `eval`, `compile`,
  `input`, `breakpoint`, `globals`, `vars`, `locals`, `help`, `exit` and
  `KeyboardInterrupt`.
- **Timeouts.** The parent enforces the compute and wall limits and kills the
  child; cell code cannot catch or delay that.

The cell guard is not a security boundary. numpy's array-interface protocol
gives cell code a raw memory read/write primitive inside the child (for
example `np.asarray` on an object whose `__getattr__` returns an
`__array_interface__` dict with an arbitrary address), and from there the
child can run arbitrary code. What then contains it is the process boundary
and the kernel layers above: the child holds no privileged data (no backend,
no evaluator, no object state), cannot open files or create sockets,
processes or threads, and can only send RPC requests that the parent
validates like any SDK call. It still runs as the same Unix user, shares the
network namespace and can use the descriptors it already holds. A deployment
facing untrusted models should add a dedicated user or user namespace, a
seccomp filter and a cgroup memory, CPU and pid limit around the child.

`inprocess` mode runs the same executor and RPC server in the calling process.
It has the cell guard and restricted builtins but no process boundary, no
kernel limits, no Landlock, no audit hook and no environment scrubbing; cell
code that escapes the guard reaches the backend and the evaluator. A compute
timeout is an asynchronous exception between bytecodes, so a single long
numpy call is not interrupted. A Ctrl-C propagates out of `run_cell`. Use it
for debugging and fast tests only.

Sessions share no module-level state. Two sessions in subprocess mode run in
separate processes and are independent; the tests run two sessions
concurrently in threads in both modes.

## Implementing a backend

1. Implement the five `RobotBackend` methods with the conventions above; report
   `info().cameras`, `image_size`, `has_depth`, `workspace_bounds`,
   `max_tool_speed_m_s`, `gripper_max_width_m` and model-visible `notes`.
2. In `execute`, solve every waypoint before moving; on failure return
   `MotionResult(status="unreachable", physics_steps=0, failure={"waypoint": i,
   "arm": arm, ...})` with a `message` that says which waypoint and arm and by
   how much. Stop at the physics budget with `budget_exhausted` and report the
   steps actually executed. Never put object poses, contacts or evaluator
   output in `message` or `failure`: they reach the model.
3. `render` raises `ValueError` listing the valid ids for an unknown camera.
4. Use the `FakeBackend` tests as a template; `abc_rl.backend.AbcBackend` is
   the ABC-Sim implementation.

`FakeBackend` (`abc_harness.fake`) is a deterministic kinematics-free backend:
tools move exactly to their targets, each arm reaches a 0.75 m sphere around
its base at (0, ±0.3, 0.1) clipped to z ≥ 0, a closing gripper within 3 cm of
an object attaches it, and the three cameras ray-cast the table, object top
faces and tool markers with the calibration they report. Runner-side
attributes: `objects`, `physics_steps`, `physics_budget`, `execute_calls`,
`finish()`, `evaluate()`, `camera_pose(camera)`.

## Tests

```bash
uv run pytest packages/abc-harness -q    # 154 passed in ~12 s (from abc-halo/)
```

| File | Covers |
|---|---|
| `tests/test_session.py` | persistence, REPL echo, every `CellStatus`, steps counted before a later failure, unreachable feedback, budget and `done()` latches, timeout restart, compute time excluding backend time, memory limit, self-inflicted crash as a policy error, `show()` limit, backend failure latch, interrupts, external kill, failed start cleanup, independent and concurrent sessions, workdir cleanup, the SDK description's example and inline snippets |
| `tests/test_sandbox.py` | forbidden imports, builtins, attribute loads and stores, format-string fields, annotation `eval` side doors, class-ownership spoofing, allowed library use, scrubbed environment, inherited and sealed descriptors, Landlock, rlimits, audit hook, parent-death exit |
| `tests/test_sdk.py` | `top_down`/`rpy`/`quat_from_axes` against the contract, `project`/`pixel_to_world`/`deproject` round trips, top-camera orientation, `annotate` |
| `tests/test_readme.py` | every Python block in this README runs |

## Limitations

- The cell guard can be bypassed through numpy's raw-memory protocols (see
  Isolation model); containment then rests on the child process and kernel
  layers. Library helpers that call `setattr` themselves
  (`functools.update_wrapper`, `copy`) can still modify library classes inside
  the child; this no longer grants private-attribute access.
- On a timeout or crash in subprocess mode the cell's partial stdout and
  `show()` images are lost with the child; in-process mode keeps them.
- Private attributes work only on instances of classes created by a `class`
  statement in a cell; classes built with `type(name, bases, dict)` or
  `@dataclass(slots=True)` do not count.
- The child validates nothing the parent sends; the parent is trusted.
- `cell_wall_timeout_s` (default 900 s) bounds cells that loop on cheap robot
  calls, whose time is excluded from compute time; `max_backend_calls_per_cell`
  bounds their count.
