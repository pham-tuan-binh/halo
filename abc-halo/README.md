# abc-halo

`abc-halo/` trains and evaluates a code-as-policy robot agent with Halo's
environmental GRPO. A model drives ABC-Sim's two YAM arms by writing one Python
cell per turn; the `abc_code` Halo environment runs the cell in a sandboxed
interpreter against the simulator and returns the feedback as the next user
turn. The episode reward is the task's native evaluator, measured as
improvement over the reset state.

This folder is a uv workspace. The copies of `abc-harness` and `abc-rl` under
`packages/` are canonical; the older copies at the project root are not.
Upstream ABC stays outside the repository and is fetched by a script.

Contents: Layout · Quickstart on CPU · Halo mapping · SDK profiles ·
Perturbations · Task catalogue · Dataset · Training · Evaluation ·
What is validated · Runtime on the Halo image · Limitations

## Layout

| Path | What it holds |
| --- | --- |
| `packages/abc-harness/` | model-facing SDK, per-episode sandboxed interpreter, backend contract, SDK profiles |
| `packages/abc-rl/` | episode environment `AbcCodeEnv`, ABC-Sim backend, task catalogue, perturbations, diagnostics, scripted and VLM policies |
| `packages/abc-halo-env/` | `abc_halo`: the Halo environment (`environment.py`), prompts, GL backend selection |
| `train_abc_grpo.py` | registers `abc_code`, runs Halo's `scripts/training/grpo/environmental.py` |
| `eval_abc.py` | registers `abc_code`, runs Halo's `scripts/environments/inference/eval_env.py` |
| `configs/` | `grpo-abc-text-smoke.yaml`, `grpo-abc-text.yaml` |
| `scripts/` | `fetch_abc.sh`, `install_runtime.sh`, `make_dataset.py`, `eval_abc.sh`, `check_config.py`, `bridge_wait.py` |
| `tests/` | Halo-interface, eval and dataset tests |

Python 3.12, as in the Halo image (`requires-python >=3.11,<3.13`). numpy
2.4.6, pillow 13.0.0 and scipy 1.17.1 are pinned to the image's versions.

## Quickstart on CPU

```bash
cd abc-halo
uv sync                                  # mujoco, numpy, scipy, pillow, gymnasium, imageio; no torch, no Halo
bash scripts/fetch_abc.sh                # ABC at the pinned commit into .abc/ (git-ignored), ~0.5 GB of assets
uv run pytest                            # 381 passed, 2 skipped (need Halo), 50 deselected (slow), ~30 s
uv run pytest -m slow packages/abc-rl/tests/test_tasks.py   # every catalogue task resets and steps, ~45 s
uv run abc-rl run --task handover --policy scripted:handover --seed 5 --out runs/demo
```

Set `ABC_ROOT` to use an ABC checkout elsewhere. The simulator renders through
EGL or OSMesa; nothing needs a GPU. Run one simulator process at a time on a
small host: a scene peaks at 1-2 GB, `bottle_placement` at 5.6 GB.

The Halo-side tests need Halo importable. On a host without a GPU, a CPU venv
works (CPU torch, Halo editable, its pure-Python dependencies):

```bash
uv venv --python 3.12 .venv-halo
uv pip install --python .venv-halo/bin/python "torch==2.11.*" --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-halo/bin/python --no-deps -e .. -e packages/abc-harness -e packages/abc-rl -e packages/abc-halo-env
# then Halo's runtime dependencies (pyproject.toml of the checkout) without CUDA wheels; 2.9 GB in total
.venv-halo/bin/python -m pytest -p no:cacheprovider tests      # 28 passed, 1 deselected (slow)
```

## Halo mapping

| Halo concept | Here |
| --- | --- |
| `environment_type` | `abc_code`, registered by importing `abc_halo.environment` |
| class | `AbcCodeEnvironment(AsyncEnvironmentBase)`, `DEFAULT_MAX_TURNS = 12` |
| dataset row | `prompt` + `task`, `seed`, `perturbation`, `sdk_profile`, `max_physics_steps` (`context_fields`) |
| `_reset_single_async` | builds an `AbcCodeEnv` (task, seed, perturbation, SDK profile, limits) on the episode's own worker thread; system turn = rules + SDK description; first user turn = instruction, robot state, budgets |
| assistant turn | a short plan and one ```python block; extraction rules of `abc_rl.policies.text.extract_code` |
| `_step_single_async` | runs the block as one cell (`AbcCodeEnv.step`); the feedback is the next user turn. No tool calls, so the server runs without a tool parser |
| unproductive turns | `LENGTH_CUTOFF_NUDGE`, `EMPTY_TURN_NUDGE`; a reply without code costs a turn and says so |
| `_grade_episode` | `EpisodeGrade(objective=improvement)`, `improvement = clip((settled - reset) / (1 - reset), 0, 1)`; no shaping terms |
| invalid episode | simulator or sandbox crash, settle failure, or an object lost at reset: `EPISODE_INVALID_KEY` and the reason, so it leaves the group baseline |
| `_release_episode` | closes the simulator and the sandbox on the episode's thread, on every path |
| `rollout_metrics` | `outcome/{success, solve_rate, native_reward, reset_reward, improvement, handover_completed}`, `episode/{turns, invalid, physics_steps, no_code_turns, cells, cells_<status>}`; `info["slices"] = {"task": ...}` |
| `verify_backend` | fails the launch when the ABC checkout is missing or MuJoCo cannot render |

`environment_kwargs`: `observation` (`text` or `image`), `sdk_profile`
(default `minimal`), `perturbation` (default `none`), `sandbox`
(`subprocess`), `image_size` (480x640), `max_images_per_observation` (2),
`image_history_turns` (2), `enable_depth`, `backend` (`fake` for CPU tests).
A row's `sdk_profile` and `perturbation` override the defaults.

Observation modes are one `environment_kwargs` key:

- `text` (default): feedback text only. A cell reads `robot.look(camera).rgb`
  as a numpy array and prints numbers. Trains on Halo as it is.
- `image`: each user turn also carries the top view and the cell's `show()`
  images as OpenAI `image_url` PNG data URIs at 480x640 (whole 32 px
  patches). Only the last `image_history_turns` user turns keep their images
  (`rewrites_history_in_view` is set). `eval_env.py` rollouts carry the images
  to the server today; training on them needs the trainer patch described in
  `docs/halo_image_grpo_feasibility.md`, which this folder does not apply.

Each episode's simulator calls run on one dedicated thread: physics never
blocks the actor's event loop, and a GL context stays on the thread that made
it. `abc_rl` and MuJoCo are imported inside that thread, so the module imports
on any node that has Halo. A failed reset raises after closing what it opened,
because Halo's driver cleans up only episodes whose reset returned.

## SDK profiles

| Profile | Cell names | `robot.look` |
| --- | --- | --- |
| `full` | every SDK name, `annotate`, `Frame`, `robot.info()` | RGB, depth, intrinsics, `cam_to_workspace`, `pixel_to_world`/`deproject`/`project` |
| `minimal` | `robot.state/look/move/move_waypoints/gripper/wait/home`, `show`, `done`, `Pose` and orientation helpers, SDK exceptions, `np`, `math` | `CameraImage`: `.rgb`, `.width`, `.height`, `.camera`, `.time_s` |

The parent process enforces the profile: `info` and depth are refused and no
calibration crosses into the cell. The `minimal` SDK description states that
the cameras are uncalibrated and may differ between episodes and suggests
measuring the pixel-to-workspace mapping by moving a gripper. It also leaves
out the workspace bounds and backend notes. Training uses `minimal`; scripted
controllers and the `full` description (pinned byte for byte by a test) are
unchanged.

## Perturbations

`abc_rl/perturb.py` draws one sample per episode from
`SeedSequence((seed, crc32(task), crc32(preset)))` after reset and records it
in `scene_config["perturbation"]`. It edits only model arrays (no recompile),
undoes them before the backend closes, and never moves the table, a
receptacle, a goal site or a task object, never touches `table_plane`, and
keeps surface hues 25 degrees away from the colours that colour tasks name.

| Term | mild | strong | heldout |
| --- | --- | --- | --- |
| top camera position / rotation / fovy | ±1 cm / ±1.5° / ±2° | ±3 cm / ±4° / ±4° | ±4.5 cm / ±6° / ±6° |
| wrist cameras position / rotation / fovy | ±2 mm / ±1° / ±1° | ±5 mm / ±2° / ±2° | as strong |
| light diffuse / tint / tilt / headlight ambient | ×0.8-1.15 / ±0.05 / 15° / 0.3-0.5 | ×0.5-1.3 / ±0.1 / 30° / 0.2-0.6 | as strong |
| tabletop, walls, floor colour | S ≤ 0.25, V 0.5-0.9 | S ≤ 0.4, V 0.4-0.95 | as strong |
| image brightness / contrast / gain / noise σ / JPEG | ±8 % / ±8 % / ±4 % / 2 / none | ±15 % / ±15 % / ±8 % / 4 / q 60-95 | as strong |
| object friction / mass (free bodies) | ×0.85-1.15 / ×0.9-1.1 | ×0.7-1.3 / ×0.8-1.25 | as strong |
| home joints 1-3 / 4-6 | ±0.02 / ±0.04 rad | ±0.05 / ±0.1 rad | as strong |

Ranges follow `docs/abc_task_survey.md` section 7; `none` touches nothing and
the scripted handover on seed 5 still succeeds under it. A home offset that
puts an arm in contact is redrawn (up to 8 times). Actuator gains, latency and
distractor objects are not implemented.

## Task catalogue

`abc_rl/tasks.py`, measured at ABC `d0832d1`. Every task below resets, runs a
cell and scores a no-op as improvement ≤ 0.05 on seed 0 on this host.

| Tier | Tasks | Notes |
| --- | --- | --- |
| core | `handover`, `bottle_placement`, `bottle_throw`, `grab_from_clutter`, `put_relative`, `spell_{cat,dog,fish,abc,yam}` | handover seeds 1, 6, 9 excluded (object launched at reset) |
| stretch | `count_into_box`, `sweep_scraps`, `chess_setup` (`scenario=table_setup`), `sort_nuts_bolts`, `conveyor_pick` | long, slow or strict |
| heldout | `sort_lego`, `dish_rack`, `spell_{bair,xdof,agi}` | never trained on |
| excluded | ball tray, drawers, wood tower, multi-drawer search, pouring, mug rack, mug flip, `count_{one..four}` | reasons in `EXCLUDED` |

Each spec carries an operator instruction (no coordinates; grab, put_relative
and count fill in the episode's sampled directive at reset), default limits,
the object-joint pattern for diagnostics, `colour_directive`, `peak_memory_gb`
and the seeds it excludes.

Several evaluators pay for the reset scene (spell 0.57-0.6, put_relative up to
0.72, sweep up to 0.33), which is why the objective is the improvement over
the reset score; `info["final"]` and the metrics keep both raw values.

## Dataset

```bash
uv run python scripts/make_dataset.py --out data/abc-v1 --generator-seed 0 --screen
```

Expect `train.jsonl` (2,000 rows, core tasks, seeds 0-9,999, perturbation mix
none 0.2 / mild 0.4 / strong 0.4), `eval.jsonl` (100 rows, core, seeds
10,000-19,999, mild), `heldout.jsonl` (100 rows: held-out tasks plus core
tasks under the `heldout` band, seeds 20,000-29,999), `README.md` (dataset
card) and `manifest.json`. Rows are balanced per family. `--screen` resets
each seed (one process per task) and drops scenes that lose an object or
already succeed at reset, and writes the real instruction into `prompt`; 12
screened rows take about 14 s. The same generator seed writes the same files;
a new one writes fresh items. Data goes to the Hugging Face Hub, not the
repository (`data/` is git-ignored).

## Training

Two H-class GPUs on one node: the trainer on one, vLLM on the other (the
weight sync needs distinct devices). From the checkout root, inside the Halo
training image:

```bash
bash abc-halo/scripts/install_runtime.sh            # each container start; prints runtime_ok mujoco_gl=... renders=True
python abc-halo/scripts/make_dataset.py --out abc-halo/data/abc-v1 --screen
VLLM_MODEL=Qwen/Qwen3.5-4B VLLM_CUDA_DEVICES=1 VLLM_TOOL_CALLING_FLAGS= VLLM_REASONING_PARSER=qwen3 \
  VLLM_EXTRA_ARGS="--chat-template /jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja --max-model-len 32768" \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
CUDA_VISIBLE_DEVICES=0 DIST_NCCL_TIMEOUT_MINUTES=60 python abc-halo/train_abc_grpo.py abc-halo/configs/grpo-abc-text.yaml
```

`grpo-abc-text-smoke.yaml` is the same run on Qwen3.5-2B with 4 turns, groups
of 4 and 3 steps. Both configs use LoRA r=32 on attention and MLP projections
(Qwen3.5-2B/4B tie their embeddings, so no adapter on `embed_tokens` or
`lm_head`), `rollout_thinking: false`, `beta: 0` and the text observation mode.
Every key parses with Halo's own parser:

```bash
abc-halo/.venv-halo/bin/python abc-halo/scripts/check_config.py abc-halo/configs/grpo-abc-text.yaml   # config_ok ...
```

Actor concurrency is the memory budget: one simulator per concurrent episode,
1-2 GB each and 6 GB for `bottle_placement`. `max_concurrent_rollouts: 32`
and `rollout_actor_budget: 16` are guesses for a large node.

## Evaluation

One command scores a served model on fresh, screened eval items under the
training run's rollout contract (thinking off, token caps, temperature):

```bash
bash abc-halo/scripts/eval_abc.sh http://localhost:8000/v1 Qwen/Qwen3.5-4B 0 100       # base model
bash abc-halo/scripts/eval_abc.sh http://localhost:8000/v1 <tuned-model> 0 100         # tuned, same items
```

Expect `/tmp/abc-eval-seed0/{data/eval.jsonl, results.json, trajectories.jsonl}`
and Halo's report: mean reward (the improvement) and success@1 per task. A
different third argument draws fresh items. `eval_abc.py` takes every
`eval_env.py` flag; `ABC_OBSERVATION=image` sends images.

## What is validated

| Claim | Where | Status |
| --- | --- | --- |
| workspace installs and fast tests pass | this host, CPU | 381 passed |
| every catalogue task resets, steps and scores a no-op ≤ 0.05 | this host, CPU + EGL | 20/20 |
| perturbations deterministic, each term changes the model or image, `none` keeps the scripted handover successful | this host | 4 slow tests |
| Halo interface: registry, reset from a row, step, grading, invalid episodes, release, slices, text vs image shape | Halo CPU venv, fake backend | 19 tests |
| scripted handover seed 5 graded 1.0 through `AbcCodeEnvironment` | Halo CPU venv, real simulator | 1 slow test |
| `eval_abc.py` end to end in text and image mode, and under `--training_config` | Halo CPU venv, stub endpoint | 3 tests |
| configs parse; the script's pre-load refusals pass | Halo CPU venv | `check_config.py` |
| training, vLLM serving, weight sync of Qwen3.5-2B/4B, any reward curve | GPU | not run |

## Runtime on the Halo image

The training image runs Python 3.12 and ships numpy, pillow and scipy, but no
MuJoCo, Gymnasium, EGL or OSMesa. `install_runtime.sh` pip-installs the three
packages (editable, no dependency changes), `mujoco~=3.8.0`, `gymnasium` and
`tyro` with numpy held at the image's version, installs `libosmesa6` with
apt when no GL library loads, and fetches ABC with its assets. It needs root,
network and about 1.7 GB of disk for the assets.

`abc_halo.runtime.select_gl_backend()` keeps an explicit `MUJOCO_GL`, else
picks EGL if libEGL loads, else OSMesa, else `disable`. With `disable`,
simulation and grading work and any `robot.look` raises, which marks that
episode invalid. No pip wheel provides a software GL renderer for this
platform. EGL through the NVIDIA driver needs the container to run with
`NVIDIA_DRIVER_CAPABILITIES` including `graphics` (not verified on the image).

The judges' rerun installs nothing. What would remain without an install:

- The Python dependencies fit the repository limits: the cp312 manylinux
  wheels are mujoco 7.3 MB (22.9 MB unpacked, largest file 5.5 MB), pyopengl
  3.2 MB, gymnasium 0.5 MB and five small pure-Python packages. MuJoCo has
  compiled extensions, so it would have to be committed unpacked (zip import
  cannot load them) and put on `PYTHONPATH` by the eval wrapper. Not done.
- ABC itself and its assets (0.5 GB download) are public downloads; whether
  a download at eval time counts as installing is a question for the
  organisers.
- GL is unsolved: without EGL or OSMesa in the image, every cell that calls
  `robot.look` fails, so a judged text-mode eval would mostly measure
  infrastructure failures.

## Limitations

- Nothing here has run on a GPU: no training step, no served Qwen3.5 model, no
  weight sync of a dense Qwen3.5 composite (admitted by Halo's sync gate, not
  verified).
- The spell tasks score 0 at reset through `AbcBackend` because it builds the
  scene from `env_task="blocks"`, which carries no evaluator (fix requested
  from the backend owner; a strict-xfail test tracks it). Until then the spell
  tasks give no learning signal.
- `fetch_abc.sh` pins the fork `pham-tuan-binh/abc` at `64a6350`. The fork
  must be public for anyone else to fetch it.
- The native evaluators check only final states: handover pays for pushing an
  object across, bottles count a bottle hovering over the bin. The handover
  diagnostics verdict is logged as `outcome/handover_completed`, not rewarded.
- Turns spent on cut, empty or code-free replies count against `max_turns`
  but not against the episode's cell count, so an episode can end on Halo's
  turn budget before the environment's; it is then settled and graded.
- The sandbox is a separate process with Python-level guards, Landlock and
  resource limits; it is not a hardened jail (`packages/abc-harness/README.md`).
