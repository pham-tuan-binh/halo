# abc-rl

`abc_rl` owns the episode environment and the ABC-Sim backend: simulator
instances, task and seed selection, camera rendering, YAM kinematics,
conversion to ABC joint targets, physics-step accounting, scoring,
termination, and trajectory recording. It binds an `abc_harness` session to an
episode through the backend contract in `abc_harness/contract.py`.

## Quickstart

```bash
python abc-halo/run.py setup --assets && cd abc-halo   # workspace + the pinned ABC checkout and its assets
uv run abc-rl policies
uv run abc-rl run --task handover --policy scripted:handover --seed 5 --out runs/demo
```

Expect `runs/demo/{episode.json, timeline.json, images/, video.mp4,
replay.html}` and a final line with `terminal_reason='success'`,
`handover_verdict='completed'`, `turns=7` and `physics_steps=21590` (about 11 s
on CPU).

## Episode API

```python
from abc_harness.contract import EpisodeLimits
from abc_rl.env import AbcCodeEnv, EnvConfig

env = AbcCodeEnv(EnvConfig(enable_depth=True))
obs, info = env.reset(task="handover", seed=5, limits=EpisodeLimits())
obs, reward, terminated, truncated, info = env.step("print(robot.state())")
env.close()
```

`obs` is an `Observation`: instruction, feedback text, images with camera
ids, robot state, remaining budgets, and the SDK description at reset. It
never contains evaluator output. `reward` is the native ABC evaluator value
after the cell. `info` is runner-side: `terminal_reason`, `native`,
`diagnostics`, `cell`, `budgets`.

| Outcome | Effect |
| --- | --- |
| `success` | native evaluator reports success at the end of a cell; terminated |
| `agent_done` | the cell called `done()`; terminated |
| `turn_budget`, `physics_budget` | truncated |
| invalid code (`cell_status` `error`, `timeout` or `rejected`) | turn consumed, episode continues |
| unreachable motion (`cell_status="unreachable"`) | nothing executed, turn consumed, episode continues |
| `infrastructure_failure` | simulator, sandbox or provider crash; excluded from policy-failure counts |

Physics steps executed by a cell are recorded even when a later command in
the same cell fails. At episode end physics settles for 0.5 s, not charged to
the budget, and both the end-of-cell and the settled score are recorded.

## Tasks

| Task | ABC task | Default limits |
| --- | --- | --- |
| `bottle_placement` | `put_plastic_bottles_in_bin` | 16 turns, 90,000 physics steps |
| `handover` | `inhand_transfer_item_to_other_side` | 12 turns, 60,000 physics steps |

## Backend conventions

Measured values and their sources are in `docs/abc_upstream_notes.md`.

- Workspace frame: metres, `+x` forward, `+y` to the robot's left, `+z` up,
  `z = 0` on the table. Arm bases at `(0, ±0.31, 0.01)`.
- Tool frame: origin between the finger pads, `+z` approach, `+y` closing axis.
  Quaternions are `(w, x, y, z)`.
- Gripper: `1.0` open (9.58 cm between pads), `0.0` closed.
- Physics step 2 ms, control step 34 ms. Peak tool speed 0.25 m/s; a duration
  that is too short is stretched and reported.
- IK tolerance 2 mm and 1°. All waypoints of a call are solved before anything
  moves; one unreachable target executes nothing and returns the reason.
- A straight-down approach in front of the arm's own base (`|y| = 0.2`)
  reaches `x = 0.45` at `z <= 0.09` and `z = 0.19` at `x <= 0.25`; on the
  centreline (`y = 0`) it reaches `x = 0.40` only at table height. Farther or
  higher targets need the approach tilted forward.
- IK runs 24 restarts mirrored between the arms. On 300 random in-limit poses
  above the table it missed 6 (2 %), all folded configurations with a wrist
  joint at its limit. An unreachable waypoint costs about 0.5 s of IK.
- Free-space tool position error 0.6–0.9 mm. Top camera depth reprojection
  within 5 mm.

## Scoring and diagnostics

The native handover evaluator checks only the object's final position. It
cannot tell a transfer from a push. `diagnostics.py` samples gripper-object
contacts at every control step and derives events and a verdict
(`completed`, `transferred_not_placed`, `transferred_via_table`,
`pushed_or_thrown`, `dropped_during_transfer`, `receiver_touched_only`,
`grasped_no_transfer`, `never_grasped`). Events are listed per object, for the
handover, and merged in time order under `diagnostics.events`; the full contact
series is in `timeline.json`. Diagnostics are runner-side and never shown to
the policy. The verdicts of the recorded scripted, failed-handover and VLM
episodes were checked against their video frames.

Over handover seeds 0–49, upstream launches the cheese grater at spawn on
seeds 1, 6 and 9; the scene config flags them `object_lost_at_reset`, and
`batch`, `summarize` and `validate` leave them out of rates and count them in
`n_object_lost_at_reset`. Seeds 8, 22, 27, 30 and 42 are flagged
`object_moving_at_reset` (still moving after the 0.5 s reset settle; on seed 27
the dish brush starts 0.66 m above the table) but land on the table and are
scored.

Termination uses the score at the cell boundary. An object still held by a
gripper can satisfy the native handover scorer there: scripted seed 27 ends
`success` with the object in the giving gripper, 0.5 mm past the line, and
fails after the settle (`settled_success=False`). Read `settled_success` next
to `success`.

## CLI

| Command | What it does |
| --- | --- |
| `abc-rl run --task T --policy P --seed N` | one episode; writes trace and replay |
| `abc-rl batch` | several seeds; writes `summary.json` and `index.html` |
| `abc-rl replay <run_dir> [--inline] [--index out.html]` | regenerate the replay page |
| `abc-rl rerun <run_dir>` | re-execute the recorded cells and report `reproduced=True\|False` |
| `abc-rl validate --task T` | gold scripted policy versus a no-op policy on the same seeds; exit 0 when gold wins |
| `abc-rl summarize <runs_dir>`, `abc-rl policies` | tables |

`abc-rl validate --task handover` uses seeds 5, 7, 8, 11 and 12 by default,
the first five the scripted controller attempts (seeds 0–4 hold cans and a
cheese grater lost at reset, which it declines, so both policies would score
0). Measured on 2026-12-03, 59 s on CPU:

```text
validate policy=scripted:handover n_episodes=5 n_valid=5 ... success_rate=0.6 mean_native_reward=0.6936320483684539 ... handover_verdicts={'completed': 3, 'dropped_during_transfer': 1, 'transferred_not_placed': 1}
validate policy=noop n_episodes=5 n_valid=5 ... success_rate=0.0 mean_native_reward=0.0 ... handover_verdicts={'never_grasped': 5}
validate passed=True gold_reward=0.6936320483684539 noop_reward=0.0
```

`--task bottle_placement` defaults to seeds 0–2.

Policy specs: `scripted:handover`, `scripted:handover_drop`,
`scripted:bottle_place`, `noop`, `cells:<file.py>`, `replay:<run_dir>`,
`vlm:openai:<model>@<base_url>`, `vlm:bridge:<label>`, `vlm:mock`. Provider
dependencies are imported only inside `abc_rl/adapters/`.

Scripted controller strategy and results: `src/abc_rl/policies/scripted/README.md`.
Measured results for all policies: the top-level `README.md`.

## Limitations

- Video frames are captured during motions and settling only.
- `backend/core.py` (705 lines) and `env.py` (763 lines) exceed the style
  guide's module size; each is one class with no seam that helps a reader.
- Cells cannot ask whether a pose is reachable without moving. The backend has
  `AbcBackend.check`; exposing it needs a contract change (proposed on the
  coordination board).

## Tests

```bash
uv run pytest packages/abc-rl -q                 # about 16 s
uv run pytest packages/abc-rl/tests/test_env_abc.py -q -m slow       # 8 tests, 15 s
uv run pytest packages/abc-rl/tests/test_scripted_sim.py -q -m slow  # 3 tests, 60 s
uv run pytest packages/abc-rl/tests/test_backend.py -q              # 27 tests, 16 s
```

The fast set already loads one simulator instance (`test_backend.py`). Slow
tests run full episodes; on a shared host run them one file at a time.
Diagnostics regression tests replay contact series recorded from real
episodes (`tests/data/*.json.gz`).
