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

Contents: Reproduce · Pipeline · The judged eval and installs nothing ·
Layout · Quickstart on CPU · Halo mapping · SDK profiles · Estimated depth ·
Perturbations · Task catalogue · Rungs · Diverse resets · Dataset · Training ·
Warm start · Demonstrations from ABC trajectories · Evaluation · What is validated · Runtime on the Halo image ·
Limitations

## Reproduce

Everything runs through one task runner, `abc-halo/run.py` (standard library,
Python >= 3.11), with one target per stage. Each stage writes its outputs and a
`run.json` (command lines, resolved config, repository and ABC commits, package
versions, model, seeds, hardware, times, exit status) under an output root
outside the repository (`--out`, default `~/abc-runs/<profile>`).

Prerequisites: Linux x86_64, git and [uv](https://docs.astral.sh/uv/) (it
provides Python 3.12). For the cloud: [SkyPilot](https://docs.skypilot.co/)
with a cloud account (the task files were run on GCP). Training needs two
H100 80 GB on one node, Docker and `whitehalo==1.3.0`; `train-h100x2.sky.yaml`
sets all of it up. No token is needed; models and data are public.

```bash
git clone <this repository> halo && cd halo && git checkout work
alias abc='uv run --no-project --python 3.12 python abc-halo/run.py'

abc setup --assets --halo-cpu   # uv workspace, CPU Halo venv, ABC fork + 0.5 GB assets, GL check
abc smoke                       # the whole chain in miniature on CPU: fake backend, stub model server
abc all --profile full --to teacher-data   # task rows, reset states, teacher demonstrations (sft: exits 3, recipe pending)
abc grpo --profile full                    # inside the Halo container on 2x H100: train-h100x2.sky.yaml runs it there
ABC_EVAL_BASE_URL=http://127.0.0.1:8000/v1 abc eval --profile full \
    --set 'eval.models={base="Qwen/Qwen3.5-9B",tuned="tuned"}'      # against a server (infra/sky/serve_*.sh)
abc judged-eval --model Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --seed 1   # the manifest's eval
```

Expect `<out>/<stage>/run.json` for every stage, `<out>/eval/metrics.json`
and `<out>/report/report.md` (a stage table and the eval table: episodes,
invalid episodes, mean reward and success rate with their spread over seeds).
`abc smoke` prints `stage=<name> status=ok` seven times and exits 0; its scores
are 0 by construction (the stub ends every episode at once).

The same targets on cloud machines, from the checkout root. Outputs stay on the
VM until fetched with `sky rsync-down` (or set `OUTPUT_URI=gs://...`). Autostop
counts SkyPilot jobs, not ssh sessions: run long work with `sky exec`, or the VM
goes down 30 minutes after its last job even while a command started over ssh
is still running.

```bash
sky launch -c abc-cpu   abc-halo/infra/sky/cpu.sky.yaml --infra gcp -y                       # setup + smoke
sky exec   abc-cpu      abc-halo/infra/sky/cpu.sky.yaml --env TARGET=all --env PROFILE=full --env ARGS="--to teacher-data"
sky launch -c abc-gpu   abc-halo/infra/sky/gpu.sky.yaml --infra gcp -y                       # smoke-gpu, Qwen3.5-2B, one L4
sky launch -c abc-train abc-halo/infra/sky/train-h100x2.sky.yaml --use-spot -y --env TARGET=grpo --env PROFILE=full
sky launch -c abc-judge abc-halo/infra/sky/judged-eval.sky.yaml --use-spot -y                 # the judged eval, one H100
```

Measured from a clean clone (`cpu` = GCP n4-highcpu-32 at $1.22/h on demand;
`L4` = g2-standard-16; `2xH100` = a3-highgpu-2g at $8.40/h spot):

| Step | Machine | Wall time | Cost | Notes |
| --- | --- | --- | --- | --- |
| `sky launch` to a ready VM (`host_setup.sh cpu`) | cpu | 4 min | $0.08 | provisioning 2-3 min; `setup` itself 65 s (uv sync 2 s, CPU Halo venv 14 s, ABC + assets 38 s) |
| `smoke` | cpu | 2 min 20 s | $0.05 | data 0.3 s, reset-states 2 s, teacher-data 35 s, sft 10 s, grpo 15 s, eval 78 s (16 episodes per model) |
| `data`, `full` | cpu | 142 s for 240 screened rows; about 22 min for the full 2,200 | $0.05; about $0.45 | screening runs one task at a time; at full size one `put_relative` seed that cannot be built stops the script (reported to its owners) |
| `reset-states`, `full`, seeds 0-5 | cpu | 141 s for 30 scenes, 603 states; about 20 min for seeds 0-49 | $0.05; about $0.40 | with `processes = 8` the script hangs after 32 scenes (a CPython 3.12 process-pool issue, reported to its owner); `bottle_placement` takes 50-140 s per scene |
| `teacher-data`, `full` | cpu | 25 min | $0.51 | generate 1,200 episodes 14 min, check 2.8 min, rows 8.1 min; 644 episodes kept, 3,193 SFT rows, 4,481 images, 4.3 GB |
| `judged-eval` inside `halo:hopper-1.3.0`, stub model | cpu | 2 min 12 s | $0.05 | all downloads (wheels 2 s, OSMesa 4 s, ABC + assets about 40 s), 2 screenings, 12 episodes |
| `sky launch` of `gpu.sky.yaml` through `smoke-gpu` | L4 | 18 min 24 s | $0.35 | provisioning with zone failover, `host_setup.sh gpu` (stock vLLM install, `setup` 58 s), Qwen3.5-2B served, then the chain: data 46 s (screened), reset-states 13 s, teacher-data 139 s, sft and grpo checks 32 s, eval 274 s (8 real episodes, 0 invalid) |
| `host_setup.sh halo` on top | L4 | 10 min 52 s + 58 s | $0.22 | Docker, whitehalo, `whitehalo setup --with-vllm` (pulls the Blackwell image on an L4, 45.7 GB, plus vLLM 33.7 GB), then `halo_container.sh` (our runtime in the image, ABC on scratch, OSMesa renders) |
| `sky launch` of `judged-eval.sky.yaml` to a ready host | H100 | about 10 min | $0.55 | spot, $3.22/h; Docker, whitehalo, `whitehalo setup --with-vllm` (hopper + vLLM images) |
| `judged-eval`, Qwen3.5-9B base, seed 2 | H100 | 15 min 54 s | $0.85 | vLLM image start and model download, then 13 min 39 s in the command: downloads 2 s, items 165 s (100 + 50 + 50 screened), 200 episodes in 635 s over 8 processes x 6 episodes; 0 invalid. Without sharding (seed 1): 40 min |

## Pipeline

| Target | Runs | Reads | Writes under `<out>/<target>/` | Owner of the script |
| --- | --- | --- | --- | --- |
| `setup` | `uv sync --frozen`; with `--halo-cpu` the CPU Halo venv `.venv-halo` (CPU torch, `pipeline/requirements-halo-cpu.txt`, Halo and our packages editable); `pipeline/fetch_abc.py` (source always, assets with `--assets`); a 8x8 MuJoCo render | network | `status.json` (GL backend, renders, ABC root and commit, interpreters, Halo importable) | repro |
| `data` | `scripts/make_dataset.py` | `[data]`: generator seed, row counts, rung mix, profile mix, screen | `rows/{train,eval,heldout}.jsonl`, dataset card, manifest | lead, signal |
| `reset-states` | `scripts/make_reset_states.py` | `[reset_states]`: seeds, types, per-type, processes | `states/{states,rows}.jsonl`, `yield.json` | resets |
| `teacher-data` | `scripts/make_teacher_dataset.py` `generate`, `report`, `check`, `rows` | `[teacher_data]`; rows built through the `[grpo]` config | `teacher/{episodes.jsonl,episodes/,checks.json,sft/}` | teacher |
| `sft` | config check (`infra/sft/check_sft_config.py`); with `mode = "train"` Halo's `scripts/training/sft.py` | `[sft]`: config, dataset (relative to `<out>`) | `config-*.yaml` (the config with its dataset), `checkpoints/` | teacher |
| `grpo` | config check (`scripts/check_config.py`); with `mode = "train"` `train_abc_grpo.py`, trainer on GPU 0 with the NCCL settings of the weight sync | `[grpo]`; a server on GPU 1 (`infra/sky/serve_halo.sh`) | `config-*.yaml`, `checkpoints/` | signal, lead |
| `eval` | per item seed `make_dataset.py --splits eval heldout`, then `eval_abc.py` per model and split; `server = "stub"` starts `pipeline/stub_server.py` | `[eval]`; `ABC_EVAL_BASE_URL` (default `http://localhost:8000/v1`) | `items-g<seed>/`, `results/<model>/g<seed>/<split>/{results.json,trajectories.jsonl}`, `metrics.json` | repro |
| `report` | `pipeline/report.py` | every `run.json`, `eval/metrics.json` | `report.{md,json}` | repro |
| `all`, `smoke`, `smoke-gpu` | the stages above in order, stopping at the first failure, then `report` | a profile | as above | repro |
| `judged-eval` | `pipeline/judged_eval.py` (next section) | model, adapter, seed | `<scratch>/abc-judged/<model>-s<seed>/` | repro |

Profiles (`pipeline/profiles/*.toml`) hold every parameter; `--set
section.key=value` overrides one for a run (`--set eval.seeds=[0]`) and the
record keeps the resolved values.

| Profile | What it is |
| --- | --- |
| `smoke` | CPU, minutes: tiny row counts, the eval on the fake backend against the stub server, training stages as config parses. reset-states and teacher-data run only when ABC assets are present and are recorded as skipped otherwise |
| `smoke-gpu` | one small GPU: screened items, the real simulator, Qwen3.5-2B served by stock vLLM, base model only |
| `full` | the submission's recipe: Qwen/Qwen3.5-9B at a pinned revision, rung rows with an aided/unaided profile mix for training, `minimal_v2_unaided` for every eval and held-out row |

A stage whose recipe is not decided is `mode = "undefined"` and exits 3 with
`not defined yet: see <config> (owner: ...)`; today that is `sft` (owner:
teacher). Stages run their scripts through two interpreters: the simulator
one (`ABC_PY`, default `abc-halo/.venv/bin/python`) and the Halo one
(`HALO_PY`, default `abc-halo/.venv-halo/bin/python`); inside the Halo image
both are `python`. `ABC_ROOT` picks the ABC checkout (default
`~/.cache/abc-halo/abc-<commit>`, or `abc-halo/.abc` when that exists). Halo
reads `dataset` only from the YAML, so `sft` and `grpo` train from a copy of
their config whose `dataset` points at the pipeline's rows; the copy is kept
beside the outputs. `eval` skips a model/seed/split whose `results.json`
exists, so a rerun resumes. `python abc-halo/scripts/check_repo_limits.py`
checks the competition's repository limits (no file over 10 MB, the change
since `base_commit` under 100 MB, no symlink, submodule or nested `.git`
under `abc-halo/`, no secret-looking string); `tests/test_pipeline.py` runs
the CPU smoke and checks the records.

### Cloud machines

`infra/sky/` holds one SkyPilot task per machine shape. Each `setup` reaches a
ready state unattended (`host_setup.sh <shape>`), each `run` calls one
`run.py` target (`run_target.sh`), each autostops and tears down after 30 idle
minutes, and everything per run is an `--env`: `TARGET`, `PROFILE`, `ARGS`
(extra `run.py` flags), `RUN_NAME`, `OUTPUT_URI`, and on GPU shapes `MODEL`,
`REVISION`, `QUANT`, `LORA` (`name=<hf-repo>`), `TEMPLATE`.

| Task | Shape | Setup | Use |
| --- | --- | --- | --- |
| `cpu.sky.yaml` | 32+ vCPU, 64+ GB | GL libraries, uv, `run.py setup --assets --halo-cpu` | data, reset states, teacher demonstrations, smoke |
| `gpu.sky.yaml` | one L4, A100 or H100 | as cpu, plus NVIDIA's EGL library and stock vLLM 0.34.0 in `~/vllm-env` | `serve_vllm.sh $MODEL`, then rollouts, eval, smoke-gpu |
| `judged-eval.sky.yaml` | a3-highgpu-1g, DLVM R580 | what a judge has: Docker + NVIDIA runtime, `whitehalo==1.3.0`, `whitehalo setup --with-vllm`, nothing of ours installed (`host_setup.sh judge`) | `run.py judged-eval` with `MODEL`, `REVISION`, `ADAPTER`, `SEED` |
| `train-h100x2.sky.yaml` | a3-highgpu-2g, DLVM image with driver R580 | Docker + NVIDIA runtime, `whitehalo==1.3.0`, `whitehalo setup --with-vllm`, container `abc-halo` (`halo_container.sh`: whitehalo shell's flags, our runtime, ABC on scratch) | `serve_halo.sh` (Halo's vLLM on GPU 1), then a target inside the container |

The scratch volume (`scratch.sh`) is `$HALO_SCRATCH`, else the largest
non-root local volume with more than 20 GB free, else `~/scratch`. A
SkyPilot workdir sync leaves out tracked symlinks and tracked files that
`.gitignore` matches, so records made on a synced VM list them as
`repo.dirty_files` (`.env.example`, `skills/...`); nothing the stages use.

## The judged eval and installs nothing

```bash
python abc-halo/run.py judged-eval --model Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --seed 1
python abc-halo/run.py judged-eval --model Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
    --adapter <hf-repo> --seed 1                                                          # trained adapter
```

From the checkout root on a GPU host with Docker and Halo's images
(`whitehalo setup --with-vllm`). The command serves the model with Halo's
vLLM image (`docker-compose.vllm.yml`, `qwen3.5-native.jinja`, the adapter as
a LoRA module), runs the episodes in a throwaway Halo training container
(`halo:hopper-1.3.0`, or `halo:blackwell-1.3.0` where whitehalo pulled that)
and stops the server. `ABC_DOCKER="sudo -E docker"` where the user is not in
the docker group. Inside a Halo container it runs the episodes
against `--base-url` instead. Items: the fixed eval set (generator seed 0,
eval split, 100 reach_above/reach rows, the team's before/after rows) and
fresh eval and held-out rows drawn the same way from generator seed
`--seed`, `--rows` of each (default 50), screened, `mild`, in the unaided
deployment profile, under rollout contract v3 with a silent 20-turn cap
(`configs/signal-v3-cap20.yaml`, the default since Dec 7: every image kept,
served with `--max-images 24 --max-model-len 65536`). `--pilot-contract`
selects the GRPO pilot's contract (`configs/grpo-pilot-9b-reach.yaml`,
`--max-images 6 --max-model-len 32768`), which every judged number before
Dec 7 used; explicit `--max-images` / `--max-model-len` still win.
It writes `<scratch>/abc-judged/<model>-s<seed>/judged.json` and `run.json`
and prints one line, `result metric=success_rate value=... mean_reward=...
episodes=... invalid=...`. It exits 2 when more than 5 % of episodes were lost
to infrastructure. It needs no token and uploads nothing.

The rule is that the rerun installs nothing. `halo:hopper-1.3.0` (Python
3.12.3) has numpy, scipy, pillow, absl-py and tyro, but not mujoco,
gymnasium, pyopengl, glfw, etils, cloudpickle or farama-notifications. It has
no GL library at all (no libEGL, libGL or libOSMesa), runs with
`NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` and has empty apt lists. So
the command downloads what it needs onto scratch and puts it on a search path
for its own processes. Nothing goes into the image:

| Need | Download | Size, time | Used through |
| --- | --- | --- | --- |
| Python packages (`--deps download`) | `pip download --no-deps --only-binary=:all:` of 7 wheels pinned to `uv.lock`, unpacked (MuJoCo's extensions cannot load from a zip) | 11.4 MB, 43 MB unpacked, 2-3 s | `PYTHONPATH` |
| a renderer (`--gl-libs download`) | 4 Ubuntu 24.04 packages pinned in `pipeline/gl_debs.json` (libosmesa6, libllvm20, libdrm2, libdrm-common), SHA-512 checked, `dpkg -x` | 33 MB, 153 MB unpacked, 4-9 s | `LD_LIBRARY_PATH`; OSMesa renders 480x640 on the CPU |
| ABC and its assets | `pipeline/fetch_abc.py`: GitHub tarball of the pinned fork, ABC's own sha256-checked asset tarballs | 0.5 GB, about 40 s | `ABC_ROOT` |
| our packages | none: `packages/*/src` of the checkout | | `PYTHONPATH` |

Measured on `judged-eval.sky.yaml` (one H100, the R580 DLVM image, Halo's
images and nothing of ours installed), base Qwen3.5-9B at revision
`c2022362`: the EGL attempt fails there (the image's driver is compute-only),
OSMesa from the download renders, and the command exits 0 with 200 episodes and
0 invalid in 13 min 39 s. The fixed eval set reproduces the team's rows byte
for byte (sha256 `c125e421...`).

| Seed | Fixed eval set (100) | Fresh eval (50) | Fresh held-out (50) | All (200) |
| --- | --- | --- | --- | --- |
| 1 | 0/100, mean reward 0.017 | 1/50, 0.037 | 0/50, 0.004 | success 0.005, mean reward 0.018 |
| 2 | 3/100, 0.055 | 1/50, 0.047 | 0/50, 0.019 | success 0.020, mean reward 0.044 |

The fixed set is the same 100 rows both times; the difference is sampling
(T = 0.7, one sample per row; the server is not seeded), which is why the
judges' three seeds matter. Halo's `eval_env.py` runs all episodes as threads
of one process, and with CPU rendering that process sets the pace, so the
command splits each item file over `--processes` (default 8) `eval_abc.py`
processes and merges their `results.json` by row id: 100 episodes took 305 s
instead of 1,087 s. On a host whose driver ships NVIDIA's EGL library, the
first attempt (glvnd's loader from `gl_debs.json`, with the `graphics`
capability the host half passes) would render on the GPU instead; no host we
used had one. Serving a trained adapter (`--adapter`, a vLLM LoRA module) has
not been run yet: no adapter is published.

Those two seeds ran on the pilot contract. Gemma-4-26B-A4B, merged weights,
seed 1, one H100 (`experiments/gemma-v6c/`): step 2678 (w1) scores **0.550**
(mean reward 0.700) on the cap-20 default, in **17.7 min** (1,061 s) for the
200 episodes, plus about 13 min to merge and 3.5 min to start the server. The
earlier judged numbers 0.545 (w1), 0.545 (v6) and 0.490 (v6c) were on the
pilot contract; w1 on both contracts, paired over the 200 items: +0.005
[−0.075, +0.075].

What does not work without a download: importing MuJoCo, and any rendering,
so neither image observations nor `robot.look`. Committing the dependencies
instead is ruled out by the repository limits: the change since
`base_commit` is already 78 MB of the 100 MB, MuJoCo is 23 MB unpacked and
OSMesa 153 MB. `--deps present --gl-libs present` refuses to download and
fails with the reason. Whether scratch downloads count as installing, and
whether the command may start Halo's vLLM image itself, are open questions
to the organisers. If downloads are refused, the fallback is a documented
`pip install --target <scratch>` plus the four packages above, or a
container started with the `graphics` capability on a host whose driver
ships EGL.

## Layout

| Path | What it holds |
| --- | --- |
| `packages/abc-harness/` | model-facing SDK, per-episode sandboxed interpreter, backend contract, SDK profiles |
| `packages/abc-rl/` | episode environment `AbcCodeEnv`, ABC-Sim backend, task catalogue, perturbations, diagnostics, scripted and VLM policies |
| `packages/abc-halo-env/` | `abc_halo`: the Halo environment (`environment.py`), prompts, GL backend selection |
| `train_abc_grpo.py` | registers `abc_code`, runs Halo's `scripts/training/grpo/environmental.py` |
| `eval_abc.py` | registers `abc_code`, runs Halo's `scripts/environments/inference/eval_env.py` |
| `run.py`, `pipeline/` | the task runner, stage profiles, run records, report, judged eval, ABC fetch, stub model server |
| `infra/sky/` | SkyPilot tasks per machine shape and the host, container and server scripts they call |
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
| dataset row | `prompt` + `task`, `seed`, `perturbation`, `sdk_profile`, `depth_source`, `max_physics_steps` (`context_fields`) |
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
`image_history_turns` (2), `enable_depth`, `depth_source` (`estimated`),
`backend` (`fake` for CPU tests). A row's `sdk_profile`, `perturbation` and
`depth_source` override the defaults.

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
| `minimal_depth` | as `minimal` | as `minimal`, plus `.depth` with `look(camera, depth=True)`: estimated metres, no calibration (next section) |

The parent process enforces the profile: `info` and depth are refused and no
calibration crosses into the cell. The `minimal` SDK description states that
the cameras are uncalibrated and may differ between episodes and suggests
measuring the pixel-to-workspace mapping by moving a gripper. It also leaves
out the workspace bounds and backend notes. Training uses `minimal`; scripted
controllers and the `full` description (pinned byte for byte by a test) are
unchanged.

## Estimated depth

On a real robot a monocular depth model can give depth from the RGB image, so the
`minimal_depth` profile adds that to `minimal`: `robot.look(camera, depth=True).depth`
is an H x W float32 map in metres along the viewing axis. Camera intrinsics and pose
stay hidden. The SDK text is the same whatever the source: the map is an estimate,
noisy, smoothed at edges, may miss thin parts, and its scale and offset can be wrong
and change from image to image.

The source is a per-row setting (`depth_source`, or `EnvConfig.depth_source`):

| Source | What `depth` is | Cost per look | Ground truth reachable |
| --- | --- | --- | --- |
| `sim` | the simulator's depth buffer | one depth render | yes (it is the buffer) |
| `sim_noisy` | that buffer degraded by `abc_rl.depth.sources.NoiseModel`, fitted to the estimator, seeded per episode | one depth render and the degradation | degraded only |
| `estimated` | Depth Anything V2 Metric-Indoor Small on the RGB frame | the model; no depth render | no: the server never asks the backend for depth, and the provider sees only the RGB array |

`scene_config["depth_source"]` records the source in every episode (`none` for
profiles without provider depth; for `estimated` the Hub repo, revision and image
processor; for `sim_noisy` the seed and noise parameters).

The estimator (`abc_rl/depth/estimator.py`) is
`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` at `8078d68a`: 24.8M
parameters, 99 MB, ungated, Apache-2.0, image processor pinned to the torchvision
backend. It needs torch, torchvision and transformers, which the Halo image has; on
the CPU uv environment, `uv sync --extra depth` (abc-rl's `depth` extra) adds them.
It loads once per process and is shared by the episodes of that actor
(`ABC_DEPTH_DEVICE`, `ABC_DEPTH_THREADS`).

In our scenes its raw output is far off scale (the top view about 2.8 times too far,
wrist views 5 to 7 times), after a per-frame scale and shift the top camera is within
5-6 % on the table and 8-10 % on objects, the frame as a whole is flatter than the
scene (arms and walls most) while objects stand out of the table more than they
should, and its scale changes by a median factor of 1.28 between frames of one
episode on the top camera. Perturbations do not change these numbers. One look costs
0.35 s on 8 CPU threads (1.7 s on 1) and the model 0.6-0.9 GB of RSS per actor
process; a GPU has not been measured.

The scripted `minimal` reach reference with depth added (objects and their heights
from the depth map mapped onto the fitted table plane) solves, over 88 episodes per
source (`reach_above` and `reach`, `mild` and `strong`, the same seeds): 21 without
depth, 31 with `sim`, 9 with `sim_noisy`, 7 with `estimated`. Exact depth helps;
the estimate, read as heights, makes things worse; `sim_noisy` predicts the estimated
outcome where `sim` overstates it. Train on `sim_noisy` (never on `sim` alone) and
evaluate on `estimated`. Measurements, images, the fitted `sim_noisy` model and the
rung test are in `baseline-sample/depth/README.md`.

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

## Rungs

The core tasks score about 0 for small base models, so GRPO groups carry no
gradient. Rung tasks are easier prerequisites with verifiable rewards on the
same scenes: `abc_rl/rungs.py` (objectives on plain snapshots, every threshold
in `RungThresholds`), `abc_rl/rung_scene.py` (simulator snapshots, seeded
targets, instruction, `install_rung`) and the `<scene>.<rung>` entries of
`abc_rl/tasks.py` (`RUNG_LADDERS`, `RUNG_TASKS`, `rung_tasks()`).

```bash
uv run pytest packages/abc-rl/tests/test_rungs.py packages/abc-rl/tests/test_rungs_dataset.py   # 38 passed, < 2 s
uv run python scripts/measure_rungs.py blind --scene handover --seeds 0-19 --out runs/rungs/blind.jsonl
uv run python scripts/measure_rungs.py summarize --out runs/rungs/blind.jsonl
```

The chain per scene, each rung a prerequisite of the next:

    reach_above -> reach -> touch -> grasp_lift -> carry_to -> catalogue task

`reach_both` (each arm to its own target) sits beside `reach` on scenes with
several objects. Spell has no `carry_to` (its row has no fixed place); the
handover scene has one object, so no `reach_both`.

| Scene | Rung tasks | Family |
| --- | --- | --- |
| handover | `handover.{reach_above,reach,touch,grasp_lift,carry_to}` | handover |
| bottle_placement, bottle_throw | `<scene>.{reach_above,reach,reach_both,touch,grasp_lift,carry_to}` | bottles |
| grab_from_clutter | same six | clutter |
| put_relative | same six | relative |
| spell (all words share one scene) | `spell.{reach_above,reach,reach_both,touch,grasp_lift}` | spell |
| sort_lego (held out) | `sort_lego.{reach_above,reach,touch,grasp_lift,carry_to}` | lego_sorting |

Scoring is on the settled final state, through the env's usual paths:
`install_rung` replaces the backend's `evaluate` and `instruction`, so
`reward` is the rung objective, success at a cell boundary ends the episode,
and the reset-normalised improvement applies unchanged (every rung scores 0 at
reset). The scorer output (`info["native"]`) adds `rung`, `family`,
`rung_targets` and `rung_metrics`. Rung tasks need
`EnvConfig(backend_factory=abc_rl.rung_scene.rung_backend_factory)` until
`env.abc_backend_factory` installs rungs itself (requested on the Board);
through the default factory a rung task raises at reset rather than scoring
the native task.

| Rung | Success (final state) | Objective |
| --- | --- | --- |
| `reach_above` | a grasp point within 3 cm of the vertical segment 5-10 cm above the target's top centre; no object moved > 3 cm | 1 inside 3 cm, then the square of a linear ramp to 0 at min(10 cm, reset distance); x displacement factor |
| `reach` | as above, segment from the target's mid height to 2 cm above its top (pre-grasp) | as above |
| `reach_both` | left grasp point over the left-half target and right over the right-half target, each within 3 cm | mean of the two terms; x displacement factor |
| `touch` | a finger pad of either arm touches the target; no object moved > 3 cm | 1 if touching, else half the `reach` term; x displacement factor |
| `grasp_lift` | target held (both pads of one arm, or touching an arm with no other support) and its lowest point 5 cm above its reset height, airborne | 0 unless held, else 0.5 + 0.5 x lift fraction |
| `carry_to` | `grasp_lift` plus the target centre inside the region (bin or box footprint less 1 cm, the middle band, the put_relative goal beside the reference) | 0 unless held, else 0.25 + 0.25 x lift fraction + 0.5 x region term (0 at 25 cm) |

Displacement factor: 1 while every task object stays within 3 cm (horizontal)
of its reset position, linear to 0 at 8 cm. Targets: within top-down reach
(W x 0.10-0.45, |y| <= 0.50), at least 8 cm from both home grasp points, named
by what the top view shows (an extreme position with a 4 cm margin over the
runner-up, a unique label, a colour for lego), chosen by
`SeedSequence((seed, crc32(task)))`. A scene with no such target, or with
objects still moving after the reset settle (bottle_throw 2/20 seeds, handover
1/17), raises `RungUnavailable`; dataset screening drops the seed. Limits: 8
turns and 20k physics steps (40 s) for `reach_above`, `reach`, `touch`; 8 /
24k for `reach_both`; 10 / 24k `grasp_lift`; 12 / 30k `carry_to`.

### Gaming checks (Q17)

| Rung | Cheap way to the score | Closed by |
| --- | --- | --- |
| reach, reach_above | sweep the arm through the objects and stop anywhere | final state only; 3 cm tolerance; partial credit only inside 10 cm, squared; displacement factor |
| reach, reach_above | a fixed pose near typical spawn spots | targets spread by extreme-position and label designators; none under a home grasp point; blind baselines below |
| reach | push the target under the gripper | displacement factor on every task object |
| reach_both | one arm only, or arms swapped | each arm is scored on its own half's target (one arm: 0.5, swapped: 0) |
| touch | knock the object away, or touch with the palm or a link | displacement factor; finger pads only; contact must hold in the settled state |
| grasp_lift | lift by pushing the object onto another object | must be held by an arm and touch nothing else |
| carry_to | push the object into the bin | must be held and 5 cm up at the end; release is the full task's job |

Blind baselines (`scripts/measure_rungs.py blind`, 5 fixed-cell policies that
never look: no-op, hover over the table centre, grasp at the centre, grasp
straight below the home pose, a low sweep through both halves; seeds 0-19 of
each scene that are at rest after reset, 3,300 rung scores, raw rows
`runs/rungs/blind.jsonl`). Worst mean objective over the five policies:

| Scene | seeds | reach_above | reach | reach_both | touch | grasp_lift | carry_to |
| --- | --- | --- | --- | --- | --- | --- | --- |
| handover | 11 | 0.004 | 0.002 | - | 0.001 | 0.000 | 0.000 |
| bottle_placement | 14 | 0.009 | 0.033 | 0.034 | 0.071 | 0.000 | 0.061 |
| bottle_throw | 15 | 0.062 | 0.040 | 0.065 | 0.020 | 0.000 | 0.000 |
| grab_from_clutter | 20 | 0.031 | 0.016 | 0.062 | 0.010 | 0.000 | 0.000 |
| put_relative | 20 | 0.011 | 0.005 | 0.009 | 0.002 | 0.000 | 0.000 |
| spell | 20 | 0.124 | 0.021 | 0.141 | 0.005 | 0.050 | - |
| sort_lego | 20 | 0.050 | 0.009 | - | 0.002 | 0.000 | 0.000 |

The no-op scores 0 everywhere. 6 of 3,300 blind scores were successes, all
chance placements (spell and lego `reach_above`, one spell `grasp_lift`, one
bottle `touch`). A first version with a 15 cm linear falloff let the centre
hover reach 0.32 on spell `reach_both`; the 10 cm squared ramp replaced it.
Spell is the weakest family: 26 blocks fill the reachable band, so any hover
over the centre is near some block.

### Reference solutions

`abc_rl/rung_policies.ReferencePolicy` drives the rungs through the public
SDK, reading only the instruction, images and tool poses; its cells are in
`abc_rl/rung_cells/`. It grounds positional designators and the label of a
lone object (handover); a label among several objects ("the yogurt", "the
block with the letter Q") needs recognition and is left out, so the counts
below are over the seeds a script can ground. Seeds 0-11 per scene, after
dropping unavailable seeds (raw rows `runs/rungs/reference.jsonl`, 300
episodes):

```bash
uv run python scripts/measure_rungs.py reference --policy minimal --rung reach --scene put_relative \
    --seeds 0-11 --perturbation mild --out runs/rungs/reference.jsonl
```

`full` (depth and calibration; the scripted perception cell, then an approach
along the object, tilted when top-down is out of reach), perturbation `none`:

| Rung | bottle_throw | handover | grab_from_clutter | put_relative | spell | all |
| --- | --- | --- | --- | --- | --- | --- |
| `reach` | 7/10 | 4/4 | 2/3 | 4/5 | 1/1 | 18/23 |
| `grasp_lift` | 8/10 | 2/4 | 1/2 | 1/4 | 0/0 | 12/20 |

Each success takes 4 turns (three helper cells, one act cell) and about 5.3k
(`reach`) or 6.9k (`grasp_lift`) physics steps. The handover ladder keeps 4
of 12 seeds: the others have the object beyond top-down reach, under a home
grasp point, launched at reset or still moving.

`minimal` (RGB and tool poses only). It parks both arms, photographs the empty
table, probes the fingertips at ten known tool poses 13 cm up (close and open
one gripper; the pixels that turn dark are the closed fingers), fits a pinhole
camera (rotation, position, focal length) with an outlier-tolerant
Levenberg-Marquardt fit, segments objects by their difference from the table
colour, takes a blob's centre as its centroid ray at 4 cm height, hovers over
the goal, measures the fingertips once more and corrects, then moves:

| Rung | Preset | bottle_throw | handover | grab_from_clutter | put_relative | spell | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `reach` | mild | 3/10 | 0/4 | 1/3 | 3/5 | 0/1 | 7/23 |
| `reach` | strong | 0/10 | 0/4 | 1/3 | 3/5 | 0/1 | 4/23 |
| `reach_above` | mild | 5/10 | 0/4 | 0/2 | 1/4 | 1/1 | 7/21 |
| `reach_above` | strong | 4/10 | 1/4 | 0/2 | 2/4 | 1/1 | 8/21 |

Every success takes 3 turns (two helper cells, one act cell) and about 17.5k
physics steps (35 s), 14k of them probing. On bottle_throw the fitted camera
agrees with the true one to about 0.5 cm on the table under `none` and
`mild`; most failures are near misses of 4-9 cm. What limits it:

- The fingertip feature is the near lower edge of the closed fingers, 2.8 cm
  in front of and 1.2 cm below the grasp point. No probe can measure that
  offset (a constant offset of every point equals a moved camera), so it is a
  fixed constant of the gripper, measured once against the full profile's
  calibration; without it every estimate was 3.5 cm too far.
- Under `strong`, image noise and JPEG put several fingertip detections 9-16
  px off (2 cm on the table after the fit), and colour segmentation misses
  objects whose colour is close to the perturbed table (bottle_throw seed 4
  lost both right-hand bottles, so "farthest to the right" named another).
- No object height is measured; goals assume a 5.5 cm object, which fits
  lying bottles and most clutter but not tall or thin tools (handover 1/16).
- Probing costs 14k of the 20k steps; probes beyond x = 0.25 pushed bins into
  bottles, and probes below 13 cm hit objects near the table edge.

So the reach rungs are solvable the intended way within the turn budget (3
turns), but a scripted solution is brittle under `strong`. A model has the
same information; better segmentation and a height estimate (look again after
moving the gripper next to the object) are the obvious gains, and the minimal
profile would not need to change for them.

### Rung datasets

```bash
uv run python scripts/make_dataset.py --out data/abc-rungs --rung-mix reach_above=0.4,reach=0.3,touch=0.2,full=0.1
```

`--rung-mix` makes every row a rung task (or a catalogue task for `full`),
split per family by the weights; rows carry `rung`. train and eval use the
core families on their usual seed ranges; heldout holds the lego rungs and
catalogue tasks, the dish rack, the held-out spell words and the core rungs
under the `heldout` band (seeds 20,000-29,999). `--screen` installs each
rung and drops seeds without a valid target. Without `--rung-mix` the output
is unchanged.

What a rung cannot measure: whether the policy looked at the scene (the blind
baselines bound it, nothing proves it); grasp quality beyond the settled
state (a precarious hold that survives 0.5 s counts); an object's orientation
(upright is never checked); contacts with bins and boxes (they are not task
objects, so pushing a bin is charged only through the objects it moves); and
anything that happens and is undone between cell boundaries.

## Diverse resets

After OmniReset ("Emergent Dexterity via Diverse Resets and Large-Scale
Reinforcement Learning", arXiv 2603.15789): instead of shaped rewards or a
curriculum, episodes start from a spread of mid-task states built from the
task's goal, under the task's one native reward. Here, with GRPO (episode
returns, no critic) and a budget of thousands of episodes, the states act as
sub-problems of graded difficulty, and the question is whether some of them put
the base model inside the 20-80 % pass band. Results and the answer:
`baseline-sample/resets/README.md`. In short, base Qwen3.5-9B passes `near_goal`
starts at 0.21-0.39 unaided (0.10-0.62 aided) and every start that needs a grasp
at ~0 (near_object 0/528, stable_grasp 1/240): resets give GRPO the last step of
a task, not the grasp, so the supervised warm start stays first.

| Path | What it holds |
| --- | --- |
| `abc_rl/backend/snapshot.py` | `capture_state` / `restore_state`: MuJoCo integration state, commanded targets, hold integrator, budget, evaluator latches; bound to (task, seed, physics hash after perturbation, settled reset) |
| `abc_rl/resets/` | `scene.py` privileged edits (IK teleport, objects placed between open fingers and gripped with gravity off), `goals.py` per-family targets and release areas, `generate.py` builders and validation, `episode.py` the row record and its restore |
| `scripts/make_reset_states.py` | states, dataset rows and yields for train scenes |
| `baseline-sample/resets/` | study rows, contract, audit, analysis |

```bash
uv run pytest -m slow packages/abc-rl/tests/test_snapshot.py packages/abc-rl/tests/test_resets_sim.py   # 10 passed, ~7 s
uv run pytest tests/test_reset_rows.py                                                                 # train-scene guard
ABC_ROOT=... uv run python scripts/make_reset_states.py --out runs/resets/v1 --seeds 0-9 --per-type 3
```

Types (core families handover, bottles, clutter, relative; spell has none, its
evaluator needs a whole word in a row):

| Type | Start state | Difficulty |
| --- | --- | --- |
| `reaching` | objects as reset; both grippers at random reachable poses, open or closed | one bin |
| `near_object` | the gripper on the target's side at its grasp point plus an offset, open (70 %) or closed | offset 1-5, 5-10, 10-25 cm |
| `stable_grasp` | the target held and lifted at a random workspace pose (handover: by the giver, on its own side) | one bin (`carry`) |
| `near_goal` | the target held above its release area, offset outward from 2 cm inside the area's edge (handover: the receiver holds it short of the far band); bottles: the other bottles already in the bin | offset 0-2, 2-8, 8-15 cm |

Validation per state (each attempt starts from the scene's snapshot, at most 12
attempts, deterministic from `SeedSequence((seed, crc32(task), crc32(type),
index))`): no arm touches anything but the object it holds; every object and
both tools stay within 1 cm through a 0.3 s settle; a held object is still held;
nothing is lost or moving; the native evaluator does not report success; a
no-op (0.5 s settle) does not succeed; outside `near_goal`, opening the gripper
does not succeed either. The record keeps the native score at the state, the
release outcome, the parameters and a ~2 KB snapshot. A row carries the record
as `reset`; `AbcCodeEnv.reset` builds the scene as usual (backend, then the
perturbation), restores it, and appends the record's one sentence
(`Start: The right gripper is already holding a bottle in the air, near the
bin.`) to the task instruction. The grade is the native evaluator's improvement
over the restored state; rung scorers are not used. A state restored onto
another seed, task or perturbation preset raises. States come only from train
seeds (0-9,999), never from held-out tasks or the `heldout` band
(`tests/test_reset_rows.py`).

Yield, train seeds 0-9, `mild`, 3 states per type per scene (kept / tried;
`baseline-sample/resets/yield-seeds0-9.json`):

| Task | reaching | near_object | stable_grasp | near_goal |
| --- | --- | --- | --- | --- |
| handover | 18/21 | 18/21 | 18/21 | 18/21 |
| bottle_placement | 29/30 | 30/30 | 30/30 | 5/30 |
| bottle_throw | 29/30 | 30/30 | 30/30 | 22/30 |
| grab_from_clutter | 30/30 | 28/30 | 24/30 | 16/30 |
| put_relative | 30/30 | 30/30 | 15/30 | 15/30 |

Handover loses the seeds whose object is still moving after reset. Bottle
placement's near_goal fails filling the bin with the other 1-5 bottles;
put_relative's in-air grasp fails on half its scenes; clutter keeps no 0-2 cm
near_goal state (the box's acceptance volume already counts the held object).
About 15-25 s per scene for all four types on one CPU core.

Audit through the episode path (`baseline-sample/resets/audit/`, all 193
near_goal and stable_grasp states): `done()` at once succeeds 0/193. Opening both
grippers then `done()` succeeds on near_goal 0-2 cm (handover 5/6, bottle_throw
3/3, put_relative 5/5, bottle_placement 0/1), on put_relative's wider bins (4/5,
2/5: its acceptance cone is 24 cm long) and 1/8 clutter 2-8 cm; never from
stable_grasp (0/117). A release-solvable state is a legitimate last step of the
task but teaches nothing beyond opening the gripper; it is flagged in the record
(`release_success`) and its share of a training mix should be capped. The
native handover reward also pays partial credit for travel toward the far side,
so a release that drops the object short of the band still earns improvement
(mean 0.20 on the 2-8 cm bin).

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

## Warm start

The base model earns about nothing on any rung (`baseline-sample/README.md`), so
GRPO starts from a supervised warm start: demonstrations by a privileged teacher
(`abc_rl/teacher/`), turned into SFT rows in the exact prompts the `abc_code`
environment sends at rollout time.

**Teacher.** It reads simulator state to decide (which object the instruction
names, its height, the true camera, whether a probe pose is reachable) and writes
each turn as a student could: a short plan stating what it reads off the image,
then one cell. Per episode: one or two probe cells move the gripper by known
steps and log the exact tool pose at every image; the cell fits a 2x3
image-to-workspace map (height included) from four gripper sightings; it goes
above the target, corrects high, lowers to 2.5-4 cm above the object's top and
corrects there (parallax is small that low), then does the rung's action (rise
and `done()`, descend, descend and close, lift after reading the finger gap).
Recoveries arise from the noise: a misread target corrected on the next look, an
unreachable goal approached by a half step, a missed grasp re-opened and
re-checked. When corrections or turns run out it calls
`done("Not completed: ...")`. The teacher reads each check cell's printed branch
("close enough" / "correcting") back from the feedback, as a student would.
Plans, names, helper style (functions or inline, `**{ARM: ...}` or literal
keywords), map estimator (differences or affine least squares), refits, probe
order and sizes, heights, tolerances and gains vary per episode.

| Profile | Gripper position | Target and height |
| --- | --- | --- |
| `minimal` | read by eye, measured gripper noise | read by eye |
| `minimal_v2` (aided, training only) | `marker_position(robot.look("top"), ARM)` in the cell | read by eye |
| `minimal_v2_unaided` (deployment) | read by eye, measured gripper noise | read by eye |

**Readings.** True projection plus noise drawn from Qwen3.5-9B's pointing probe
(`teacher/measured/`, 288 object and 394 gripper answers at 640x480: median
10.9 and 19.7 px). Assumed, not measured: error direction uniform, 85 % of the
variance a per-object bias, misreads of another object 8 % per episode, heights
off by 20 % (log-normal), and, unaided, a by-eye reading of the target's offset
from the gripper when both are within 80 px (2 px + 12 %; `--no-offset-readings`
turns it off).

```bash
# local smoke (one simulator): 12 episodes, checks, rows
uv run python scripts/make_teacher_dataset.py generate --out data/teacher-try --episodes 12 --interface minimal_v2 --max-turns 7   # half unaided
uv run python scripts/make_teacher_dataset.py check --out data/teacher-try --causal-sample 4
.venv-halo/bin/python scripts/make_teacher_dataset.py rows --out data/teacher-try \
    --grpo-config baseline-sample/signal/configs/signal-v2-frozen.yaml
# at scale: one H100 spot VM (26 vCPU), from the Halo checkout root
sky launch -c abc-teacher abc-halo/infra/sft/abc-teacher.sky.yaml --use-spot -i 30 --down -y
bash abc-halo/infra/sft/container.sh                           # on the VM: container + install_runtime
sudo docker exec -e N=1200 -e INTERFACE=minimal_v2 -e UNAIDED=0.5 -e MAX_TURNS=7 \
    -e GRPO_CONFIG=abc-halo/baseline-sample/signal/configs/signal-v2-frozen.yaml \
    -e OUT=abc-halo/data/teacher-v2 abc-teacher bash abc-halo/infra/sft/pipeline.sh
```

Expect `episodes.jsonl` (one line per episode), `episodes/<id>/` traces,
`report.md` (success per rung, family and perturbation), `checks.json`, and
`sft/{train.jsonl, images/, manifest.json, README.md}`. `generate` resumes: rerun
skips finished episodes. Only training material is used: core families, seeds
0-9,999, presets none/mild/strong (`tests/test_teacher_dataset.py` checks that no
(task, seed) pair meets the eval or held-out suites).

**Checks.** `leak_scan`: no non-reading number in a cell or plan within 1 mm of
a privileged value (target, object tops, camera pose and focal length).
`causal_check`: each reading-bearing turn is replayed with its readings swapped for
other plausible ones; every such turn must change the motion.

**Rows.** `adapters/sft_abc_code.py` replays each kept episode through
`AbcCodeEnvironment` itself, with the GRPO config's `environment_kwargs` and
`max_turns`, so system prompt, feedback, budgets and the image-history view equal
the rollout requests. One row per assistant turn, image parts as file paths
(`infra/sft/relocate_rows.py` moves them). Halo's VLM SFT trains every assistant
turn of a row (`train_on_last_assistant_only` is refused there), so earlier turns
repeat across rows.

**Measured, `teacher-v2`** (`minimal_v2` aided and `minimal_v2_unaided`, half
each, `max_turns` 7, rows through `signal-v2-frozen.yaml`; 1,400 episodes on one
H100 spot VM, 26 vCPU, 21 workers, OSMesa rendering, ~55 min of generation plus
~10 min of checks and rows, about $3.5 at $3.22/h):

| Rung | aided successes | unaided successes |
| --- | --- | --- |
| reach_above | 106/206 | 168/216 |
| reach | 132/216 | 126/203 |
| touch | 38/100 | 27/90 |
| grasp_lift | 16/97 | 21/84 |

By perturbation, aided / unaided: none 58/118 and 71/122, mild 136/253 and
134/235, strong 98/248 and 137/236 (per family: `report.md`). Unaided uses the
offset reading near the target; without it (`--no-offset-readings`) 1 of 8 local
unaided episodes succeeded against 5 of 8 with it. Aided cells inherit
`marker_position`'s offset from the grasp point (about 2 cm by its docstring).
Kept 677 episodes (609 successes reached by a goal-directed cell, 68 honest
failures; 361 unaided), 3,052 rows, 4,406 images, ~5.2k estimated tokens per row,
1.4 GB. Leak scan: 0 of 677. Causal replay of 60 episodes: 59 pass, 233/234
reading turns move the arm (the other moved it exactly 5.0 mm, the threshold);
aided 95/96 turns, unaided 138/138; replays bit-identical. Distinct
number-normalised skeletons: probe 669/677, go 670/677, check 1,043/1,567; mean
5-gram Jaccard between episodes 0.42 (the earlier scripted handover data: 0.976).

The first run, on `minimal` (`max_turns` 8, 1,500 episodes, two probe cells):
reach_above 260/439, reach 221/471, touch 69/189, grasp_lift 15/182; 592 kept,
3,358 rows; causal 40/40 episodes, 218/218 turns.

**`teacher-v3`: true readings and perception rows.** After SFT on `teacher-v2` the
model's check-turn offset readings carried no image information (warmstart:
estimated vs true error, rank correlation -0.001). One hypothesis is that the loss
on noised numbers rewards plausible numbers, not correct ones. `teacher-v3` makes the
reading tokens a perception label so that hypothesis can be tested:

- `reading_source: true` episodes state the exact privileged value of every by-eye
  number (target, gripper, offset, height, long-axis angle; convention in
  `teacher/truth.py`), computed at data-generation time only. The cell still
  computes motion from what it states, so the map and moves are more accurate and
  episodes shorter. Remaining error comes from the linear map over a perspective
  camera, crude probes (`probe_scale` 0.4-1.0), first moves that stop short on
  purpose (`first_gain` 0.6-1.0), the aided marker's offset from the grasp point,
  and unreachable poses. Correction turns still happen and are driven by a re-read
  that is now correct.
- A tagged `reading_source: noised` share (`--noised-share`, default 0.25) keeps
  the v2 noise, so training can mix noised-only (= v2), true-only or both.
- Perception rows (`perception.jsonl`, `row_kind: perception`): single-turn
  questions appended to a real observation of a teacher episode or of a restored
  reset state (`states`), answered with the truth: target position, both grasp
  points, target-minus-gripper offset, half of the table, long-axis angle, held
  or not, how a gripper moved between two images, and absent-object negatives.
  `blind_baseline` in the manifest gives what a prior-only answer scores.
- Cells use only one-arm `move`, one-arm `gripper`, `look`/`show`, `state`, `done`.

```bash
# CPU VM (n4-standard-48 via repro's cpu.sky.yaml), from the checkout root
sky launch -c abc-teacher abc-halo/infra/sky/cpu.sky.yaml --infra gcp --cpus 48+ --memory 180+ -i 30 --down -y --env TARGET=setup
sky exec abc-teacher --name teacher-v3 --env N=1600 --env W=44 'cd ~/sky_workdir && bash abc-halo/infra/sft/teacher_v3.sh'
```

Measured (1,600 episodes, `max_turns` 7, half unaided, 25 % noised; 2,128 reset states
on train seeds 0-199; n4-standard-48, 1 h 24 min of VM, about $3.1):

| successes / valid | aided | unaided |
| --- | --- | --- |
| true readings | 334/538 | 500/528 |
| noised readings | 82/162 | 84/157 |

True-reading unaided by rung: reach_above 179/186, reach 179/181, touch 79/84,
grasp_lift 63/77. Aided stays lower because `marker_position` is not a fixed point on
the gripper, so maps fitted from marker sightings are distorted. Corrections remain:
of the 500 successful true unaided episodes, 216 corrected at least once; 233 of their
762 check turns took the correcting branch after a true offset reading. Kept 1,088
episodes (979 successes, 109 honest failures): 4,571 episode rows (true 3,616, noised
955), 6,747 images; leak scan 0/1,088; causal replay 60/60 episodes, 213/213 turns;
5-gram Jaccard between episodes 0.40.

Perception rows: 17,034 from 1,385 teacher episodes and 2,128 reset states (9,174
aided, 7,860 unaided images; none 2,486, mild 7,112, strong 7,436). Blind
baselines (what the dataset-mean or majority answer scores): target position mean
error 188 units (1.4 % within 30), other objects 182 (1.9 %), grasp points 92 (1.1 %),
offset 276 (16.8 %), motion between images 65 (1.3 %), long-axis angle 46.5 degrees
(15.9 % within 15), half of the table 51.6 %, held 69.3 %, presence of a named object
74.5 %. No (task, seed) pair is shared with 4,000 eval and held-out pairs.

**`teacher-v4`: teacher labels on the student's own states (DAgger round 1).** The
student fails where its first move leaves it, states the clean demonstrations rarely
visit. `teacher_v4.sh` serves the student (a LoRA on vLLM) and rolls it out on train
rows through `AbcCodeEnvironment` and the frozen contract (`student`). The simulator is
snapshotted after every student turn, with runner-side metrics: distance and direction
to the target, height above it, moved away, unreachable, object nudged. `select`
stratifies the snapshots by gripper-to-target distance (0.5-2, 2-5, 5-10, 10-20,
20-40 cm), all eight directions and the failure flags first. `generate --starts`
restores each state as a new episode and lets the teacher finish the rung. True
readings, atomic calls, unaided.

The taught correction pattern is self-contained, with no numbers carried over from earlier turns:

1. Describe what the camera shows ("the left gripper about 6 cm short of the mug, 3 cm
   to its right, 9 cm above its top").
2. Read the target and the gripper, and log that pair.
3. Go straight to just above the object's top (the rung's own height for `reach_above`),
   then make two small known steps (3-5 cm), logging each with an image.
4. Fit the local map by least squares from the logged pairs, then move.
5. Every check turn re-reads both positions from the current image, computes the offset
   by subtraction, refits the map from all pairs so far, and corrects or finishes.
   No offset is read directly (`offset_mode: subtract`).

`rows --history-redaction p` replaces the image coordinates of earlier turns with `(…)`
in a share p of rows (default 0.2 here; tags `history_redaction`, `redacted`). Halo's
VLM SFT trains those history turns too. `--check-view top|wrist|crop` adds a view to
correction looks (tag `check_view`). Readings stay in top-image coordinates, so a
non-top view needs its own truth convention before it carries readings.

```bash
sky launch -c abc-teacher abc-halo/infra/sky/gpu.sky.yaml --infra gcp --gpus H100:1 --cpus 24+ --use-spot -i 20 --down -y --env TARGET=setup
rsync -a abc-halo/runs/warmstart/warmstart-v3-true/train/checkpoint-726/ abc-teacher:student-adapter/
sky exec abc-teacher --name teacher-v4 --env ADAPTER=/home/gcpuser/student-adapter \
    --env STUDENT_ID=warmstart-v3-true/checkpoint-726 'cd ~/sky_workdir && bash abc-halo/infra/sft/teacher_v4.sh'
```

Measured, round 1:
- **Setup:** student warmstart-v3-true checkpoint-726, unaided, frozen contract at T 0.7.
  600 train rows x 2 samples, one H100 spot VM: about 2 h, about $6.5 at $3.22/h.
- **Student rollouts:** 1,200 episodes, 1,036 valid, 293 successes; 4,598 snapshots
  between 0.5 and 40 cm of the target.
- **Selected starts:** 3,666, of which 191 at 0.5-2 cm, 900 each at 2-5, 5-10 and
  10-20 cm, 775 at 20-40 cm. Flags: moved away 715, too high 575, unreachable 332,
  nudged 313.

Teacher successes from those states, 3,195 of 3,664:

| start | successes |
| --- | --- |
| 0.5-2 cm | 161/191 |
| 2-5 cm | 797/900 |
| 5-10 cm | 770/900 |
| 10-20 cm | 809/900 |
| 20-40 cm | 658/773 |
| reach | 1,061/1,157 |
| reach_above | 663/735 |
| touch | 709/824 |
| grasp_lift | 762/948 |
| nudged starts | 151/313 |

- **First move after the local probe:** median error at the first check 0.6-2.1 cm for
  starts within 20 cm, 4.2 cm for 20-40 cm; at most 1 % over 15 cm.
- **Kept:** 3,231 episodes (2,908 successes reached by a goal-directed cell, 323 honest
  failures), 11,073 rows (1,603 redacted), 17,535 images, about 4.9k tokens per row.
- **Checks:** leak scan 0/3,231; causal replay 59/60 episodes, 194/195 turns.
- **Contamination:** no (task, seed) pair, of the teacher episodes or of the student's
  rows, meets 4,000 eval and held-out pairs.

percept's probe found no view that makes the offset question readable (higher
resolution, crops, wrist camera), so round 1 uses `check_view: top`.

**Rollout contract v3 and the `-c3` row sets.** Halo's VLM SFT trains every assistant
turn of a row, and rows under `signal-v2-frozen.yaml` drop the images of older turns. So
a trained reply can state image coordinates for an image the row does not contain:
3,810 such turns in teacher-v3's subtraction rows, measured by `unseen_image_readings`.
`baseline-sample/signal/configs/signal-v3.yaml` changes two things:
- every user turn keeps all its images (`image_history_turns: all`, `max_prompt_images: 24`);
- no turn count or turn cap reaches the model (`show_turn_budget: false`), though the
  environment still enforces the cap.

v2 stays selectable. Rules for rows under v3:
- `rows --full-episode-rows --require-seen-images` writes one row per episode and refuses
  any row with an unseen-image reading;
- a recorded teacher stop that relies on the turn count ("This is the last turn …") is
  dropped;
- `generate --hidden-turns` makes the teacher keep working until the cap instead.

Two ways to re-render older sets:
- `recontract` rebuilds full-history rows from per-turn v2 rows with no simulator. Row t
  holds user turn t with its images. On a 12-episode slice the rebuild equals a direct v3
  render message for message.
- `infra/sft/render_c3.sh` re-renders a run whose traces exist.

`infra/sft/teacher_v3sub_c3.sh` regenerates percept's subtraction draw at its commit, and
`infra/sft/match_rows.py` keeps the episodes identical to a reference row set.

**`teacher-v5`** (`infra/sft/teacher_v5.sh`, rows under v3 only) adds:
- **Ladder.** `carry_to`, plus full `put_relative` and `grab_from_clutter` as carry and
  release. The carry rungs close and lift in one cell so the episode fits 7 turns.
- **Check variants**, tagged so they can be ablated:
  - `target_mode: carried` keeps a static target's reading from the earlier clear view and
    re-reads only the gripper; the target is re-read if it moved more than 1 cm.
  - `first_move: big_miss` stops the first move at 30-50 % of the way, so the first check
    follows a large miss.
- **Occlusion rule.** Within 5 cm the target hidden under the gripper keeps its earlier
  reading.
- **More student-state starts**, weighted to close range and nudged objects.
- **Perception rows** without offset questions, weighted to check states.
- **A `contamination` stage** against the eval and held-out suites.

```bash
sky launch -c abc-teacher abc-halo/infra/sky/cpu.sky.yaml --infra gcp --cpus 96+ --memory 180+ --use-spot -i 20 --down -y --env TARGET=setup
sky exec abc-teacher --name v5-scratch --env STAGE=scratch --env CARRIED=0.5 --env BIG_MISS=0.25 'cd ~/sky_workdir && bash abc-halo/infra/sft/teacher_v5.sh'
sky launch -c abc-teacher-gpu abc-halo/infra/sky/gpu.sky.yaml --infra gcp --gpus H100:1 --cpus 24+ --use-spot -i 20 --down -y --env TARGET=setup
sky exec abc-teacher-gpu --name v5-student --env STAGE=student --env MODEL=Qwen/Qwen3.5-9B --env ADAPTER=/home/gcpuser/student-adapter \
    --env STUDENT_ID=warmstart-v3-true/checkpoint-726 'cd ~/sky_workdir && bash abc-halo/infra/sft/teacher_v5.sh'
sky exec abc-teacher --name v5-carried --env STAGE=starts --env STARTS=/home/gcpuser/starts-v5.jsonl --env CARRIED=1 \
    'cd ~/sky_workdir && bash abc-halo/infra/sft/teacher_v5.sh'
```

The student stage serves any `MODEL`, with optional `REVISION` and `ADAPTER`; with no
adapter it rolls out the base model itself. Measured numbers are in
`docs/COORDINATION.md` (teacher-v5 notes) and in each run's `report.md`,
`checks.json`, `contamination.json` and `sft-c3/manifest.json`.

**`teacher-v6`: the stop is learnt from evidence.** In deployment no success detector ends
an episode and no turn count is shown, so v6 generates the same way:
`generate --verify-stop` runs with `end_on_success: false` and a silent cap of 20 turns.

How each kind of episode stops:
- **Reach rungs:** after the final motion, a verify turn re-reads the gripper and the target
  in the new image. Its cell calls done() stating the measured error, or corrects.
- **touch and grasp_lift:** decided in a cell from the finger gap.
- **Full tasks:** read the object against the goal after the release; the cell calls done()
  with the success line or "Not completed: … N cm from the goal".

No stop comes from a count of turns or corrections, or from the episode still running.

`outcome()` classes each episode by the teacher's own claim against the settled state
(`success`, `honest_failure`, `wrong_claim`, `no_stop`). Only the first two become rows.

`infra/sft/teacher_v6.sh` stages:
- **`scratch`:** from-scratch episodes on every rung and the full put_relative /
  grab_from_clutter tasks.
- **`goal`:** reach starts within 1 cm of the goal (`hold`: verify and done, no move) or
  3.5-7 cm off it (`near`), from `goal_starts.py`.
- **`bottle`:** full bottle tasks from mid-task starts with every bottle but one in the bin.
- **`student`:** the teacher from student states.
- **`traj`:** traj-v2's full-task episodes replayed with the detector off, a release if the
  object is still held, then a verify turn.
- **`rerender`:** rows again from the traces in the bucket.
- **`tokens`:** exact lengths via `count_tokens.py`.

Further details:
- **Execution offset:** `EnvConfig.execution_offset_m` is a training-only aid, off in
  evaluation. Each arm move lands off its command by a seeded horizontal N(0, sigma).
- **Mixes:** `infra/sft/mix_rows.py` builds a mix from row files with filters and seeded
  counts.
- **Replay length:** rows replay every recorded turn. The replay environment used to stop at
  the contract's `max_turns`, which cut longer episodes.

**`teacher-v7` / `teacher-v7w` / `teacher-v7w2`: wrist views, regenerated by one command.** These stages add
the acting arm's wrist view before closing, after closing or lifting, and around a release (`--wrist-moments`).
In v7w and v7w2, an off-centre pre-close wrist view sends the gripper up for a fresh top-view target reading
(`--wrist-correction top`), with a stale first reading in 40 % of episodes. Each script runs the code of the
commit that published its stages: in place when this checkout's generation code matches, otherwise from a git
worktree of that commit (`infra/sft/pinned_code.sh`).

```bash
bash abc-halo/infra/sft/teacher_v7w2.sh               # gs://abc-teacher-v6-0/teacher-v7w2/scratch/ (8093accc, seed 727)
STAGE=v7w bash abc-halo/infra/sft/teacher_v7w2.sh     # gs://abc-teacher-v6-0/teacher-v7w/scratch/ (6518d906, seed 717)
bash abc-halo/infra/sft/teacher_v7_repro.sh           # teacher-v7 inputs/scratch/student/bottle and v7mix (57d0ad21)
DRY_RUN=1 bash abc-halo/infra/sft/teacher_v7w2.sh     # the exact commands
N=20 W=1 VERIFY=1 ROOT=/tmp/check bash abc-halo/infra/sft/teacher_v7w2.sh   # first 20 episodes vs the published records
```

Not in the repo: teacher-v7's student starts and bottle starts, and the v6c mix it builds on. Their bucket paths
and origins are listed in `teacher_v7_repro.sh`'s header.

Checked on 20 episodes each, on an AMD Ryzen host against the published Intel n4 VM runs
(`infra/sft/compare_records.py`):
- **v7w2:** 16/20 records identical apart from wall time and the run directory.
- **v7:** 17/20 identical on the same terms.
- **The rest:** floating-point rounding, for example a target centre off by 1e-15 m, a reward off by 2e-7, one
  motion 17 physics steps longer, and a printed finger gap of 1.2 against 1.3 mm.
- **Unchanged:** every turn, phase, event and settled outcome. The v7w2 rows present in both are message-for-message
  identical.
- **One extra local row:** an honest stop. The rows step samples honest stops over the whole stage, so 20 episodes
  keep a different subset.

**SFT** (`configs/sft-teacher-qwen3.5-9b.yaml`, stock Halo SFT-VLM path, LoRA
r 32 on the language model's q/k/v/o/gate/up/down, matching
`docs/halo_gpu/abc-9b-image.yaml`; nothing from the abc-halo GRPO patch):

```bash
abc-halo/.venv-halo/bin/python abc-halo/infra/sft/check_sft_config.py abc-halo/configs/sft-teacher-qwen3.5-9b.yaml  # config_ok
abc-halo/.venv-halo/bin/python abc-halo/infra/sft/inspect_labels.py abc-halo/data/teacher-v2/sft/train.jsonl 0     # labels_ok
sudo docker exec abc-teacher bash abc-halo/infra/sft/smoke.sh                  # a few steps on the VM
python scripts/training/sft.py abc-halo/configs/sft-teacher-qwen3.5-9b.yaml    # the warm start (not run)
modal run abc-halo/infra/modal/sft_teacher_modal.py --max-steps 6              # Modal, one H100 (not run)
```

Smoke on one H100 (`smoke.sh`): on the `minimal` rows 12 steps of 2 rows, loss
1.248 to 0.57, 2.5 s per step after warm-up; on `teacher-v2` 20 steps, loss 0.97
to 0.35, 41.6 s, peak 37.8 GB (nvidia-smi, cache included). Projected from that rate (not run), one epoch
of `teacher-v2` (2,899 training rows) is about 1 h on one H100. Trained tokens are the assistant replies and
their `<|im_end|>` (and the `<|im_start|>assistant\n` marker, Halo's padded span
policy); no image or user token (`inspect_labels.py`).

What the data cannot teach: recognising which object the instruction names (the
teacher knows it); reading positions better than the assumed noise; anything about
grasps beyond top-down closing on the object's narrow side; recovering from a
gripper hidden by the arm (occlusion is not modelled). Keeping only successes
selects episodes whose reading errors were small.

## Demonstrations from ABC trajectories

ABC publishes expert simulation episodes for the training families (sim_224 release,
Apache-2.0). `abc_rl/traj2code/` turns each successful recording into a short program a
student could write: from the recording it keeps only the plan (which arm, the grasp
relative to the object's long axis and top centre, heights, the hand-over meeting point and
receiver grasp kind, the release point relative to the goal), quantised and stated in task
terms; every target is computed in the cell from what the images show and the robot state.
The executed motion differs from the recording; a demonstration is kept only if it succeeds
when executed through `AbcCodeEnv`. Current version `traj-v2`; study, failure causes and a
full example in `baseline-sample/traj2code/README.md`.

| Path | What it holds |
| --- | --- |
| `traj2code/source.py` | sim_224 manifest, SHA-256-checked fetch, episode reader; training families only (held-out families and words raise) |
| `traj2code/expert.py` | scene rebuild from the recorded randomizer seed (record compared field by field), tool poses by our FK, source checks |
| `traj2code/starts.py` | the recorded objects posed into the rebuilt scene, our arms at home, settled and snapshotted as a reset record |
| `traj2code/chunk.py`, `script.py` | grips, named phases, per-object scripts (the recording's plan in raw form) |
| `traj2code/demo2.py` | traj-v2: `decide` (the quantised plan), `scene_geometry` (readings in teacher-v3's convention), the demonstrator |
| `traj2code/offpath.py` | perturbed starts (object relocated on a grid, arm displaced) and the planner that re-plans the arguments |
| `traj2code/checks.py`, `stages.py` | five-call check, leak scan, causal replay from a recorded start; per-episode stage work |
| `traj2code/demo.py`, `oracle.py` | traj-v1 (the expert's path in the cells) |
| `scripts/make_traj_dataset.py` | the stages: fetch, chunk, verify, perturb, check, rows, report |
| `baseline-sample/traj2code/` | VM task (`traj.sky.yaml`), stage runner, study notes and summaries |

**Cells.** They act only through `robot.look` + `show`, `robot.state()`, a one-arm
`robot.move` (position, or a `Pose` where orientation matters; a duration for a slow
carry), a one-arm `robot.gripper` and `done`; everything else is Python the demonstration
writes (an image map from its own looks, arithmetic, branches, small functions composed from
those calls, named differently per episode). The check stage rejects any other call. A
hand-over: lift, move the giver to the meeting point, compute the receiver's grasp from
where the giver holds the object now, close the receiver, read its finger gap, only then
open the giver; next turn the receiver puts it down on the far side.

**Readings.** Every number a turn states as read from the image is the simulator's true
value at generation time, in teacher-v3's convention (`abc_rl.teacher.truth`: 0-1000 grid,
object box-top centre, gripper grasp point, offset target minus gripper, footprint
long-axis angle counter-clockwise in [0, 180), tops on a 5 mm grid). Rows carry
`reading_source: true` and `noise_scale: 0`.

**Perturbed starts** follow SimScale's planner-style pseudo-expert (arXiv 2511.23369):
the object relocated on a 5 cm grid with plausibility checks, or the arm displaced, under
`none`/`mild`/`strong` camera and physics presets; a privileged planner re-plans the meeting
point, far-side spot or release point from sparse grids, and the same program runs. These
labels must pass a stricter filter (no unreachable target or orientation fallback, no cell
error, success after settling, causal replay). Rows say `origin: recording-derived` or
`perturbed-start`.

```bash
# one CPU VM, from the checkout root (48 vCPU / 192 GB n4-standard-48 measured)
sky launch -c abc-traj abc-halo/baseline-sample/traj2code/traj.sky.yaml --infra gcp -i 30 --down -y \
    --env OUT=traj-v2 --env TASKS=handover,relative,clutter,bottles_place \
    --env STAGES="fetch chunk verify perturb check rows report" --env ARGS="--limit bottles_place=500" \
    --env VERIFY_ARGS="--attempts handover=4,relative=6,clutter=6,bottles_place=3" \
    --env PERTURB_ARGS="--per-script handover=3,relative=3,clutter=3,bottles_place=1" \
    --env CHECK_ARGS="--causal-sample 150 --workers 44"
rsync -a abc-traj:abc-runs/traj-v2/rows/ abc-halo/runs/traj2code/traj-v2/rows/
sky down abc-traj -y
# or stage by stage on any host with `run.py setup --assets --halo-cpu` done:
python abc-halo/scripts/make_traj_dataset.py fetch   --out <out>
python abc-halo/scripts/make_traj_dataset.py chunk   --out <out> --workers 44 --limit bottles_place=500
python abc-halo/scripts/make_traj_dataset.py verify  --out <out> --workers 44 --attempts handover=4,relative=6,clutter=6,bottles_place=3
python abc-halo/scripts/make_traj_dataset.py perturb --out <out> --workers 44 --per-script handover=3,relative=3,clutter=3,bottles_place=1
python abc-halo/scripts/make_traj_dataset.py check   --out <out> --causal-sample 150
abc-halo/.venv-halo/bin/python abc-halo/scripts/make_traj_dataset.py rows --out <out> \
    --grpo-config abc-halo/baseline-sample/signal/configs/signal-v2-frozen.yaml
python abc-halo/scripts/make_traj_dataset.py report  --out <out>
```

Stages resume: a rerun skips every finished episode. `<out>/<stage>/stage.jsonl` records
each invocation (arguments, repository and ABC commits, host, wall time, summary); the
dataset card (source, Apache-2.0 licence, pinned simulator commit, attribution) and the
manifest (per task: decision ranges, cells, tokens, robot calls) are written next to the rows.

Measured (run `traj-v2`, GCP n4-standard-48, the job 4 h 4 min; verified yield with true
readings, recorded starts and perturbed starts; traj-v1's recorded-start yield for comparison):

| task | recorded starts | traj-v1 | perturbed starts | kept episodes | rows |
| --- | --- | --- | --- | --- | --- |
| handover | 870 / 3,636 (23.9 %) | 19.9 % | 430 / 2,653 (16.2 %) | 713 | 3,742 |
| put_relative | 1,093 / 2,010 (54.4 %) | 45.6 % | 444 / 964 (46.1 %) | 697 | 3,576 |
| grab_from_clutter | 683 / 3,510 (19.5 %) | 12.2 % | 304 / 1,644 (18.5 %) | 581 | 2,759 |
| bottle_placement | 625 / 4,152 (15.1 %) | 13.7 % | 169 / 1,225 (13.8 %) | 770 | 4,609 |

Kept 2,761 episodes from 1,260 recordings (train 2,603 / 13,865 rows / 19,067 images, val
158 / 821 / 1,135; ~5.6k tokens per row), 471 from perturbed starts, 328 honest failures;
leak scan 0, calls outside the five 0, causal replay 1,053/1,072 episodes. The rows stay out
of git (`abc-halo/runs/traj2code/traj-v2/`).

traj-v1 (run `traj-v1`, expert path in the cells, noised readings; 3,531 episodes / 19,055 rows):

| task | recordings rebuilt / chunked | successful at the source | stage A (exact segments) | stage B (demonstrations) | off-path | kept episodes | rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| handover | 1,060 / 1,061 | 996 (990 completed) | 549 / 985 | 1,086 / 5,454 | 258 / 2,695 | 1,250 | 6,812 |
| grab_from_clutter | 1,384 / 2,318 | 1,357 | 426 / 1,314 | 428 / 3,510 | 92 / 1,674 | 472 | 2,370 |
| put_relative | 487 / 3,062 | 460 | 316 / 443 | 916 / 2,010 | 253 / 1,001 | 820 | 4,428 |
| bottle_placement | 499 / 500 | 491 | 148 / 491 | 568 / 4,152 | 107 / 1,349 | 708 | 3,907 |
| bottle_throw | 488 / 500 | 487 | 18 / 248 | 200 / 1,622 | 60 / 759 | 281 | 1,538 |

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

The judges' rerun installs nothing: what the judged eval downloads instead,
and what does not work without it, is in "The judged eval and installs
nothing" above.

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
