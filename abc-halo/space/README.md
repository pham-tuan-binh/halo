---
title: ABC code-as-policy
emoji: 🦾
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Teacher data and live episodes of a code-writing robot agent
---

# ABC code-as-policy demo Space

A Gradio app around the `abc_code` environment, made for the White Circle Halo Competition. A model
drives the two arms of ABC-Sim (MuJoCo) by writing one Python cell per turn. The app has two tabs:

- **Teacher dataset**: browse a teacher SFT set episode by episode and turn by turn. Each turn shows
  the observation the reply answers, the images, which images were in the model's request at that
  turn (green chips) and which the image-history limit dropped (struck chips), the plan, the cell,
  the cell's result and the episode outcome. Filters cover the set's tag columns (rung, family,
  task, phase, perturbation, origin, state bin, offset mode, SDK profile, reading source, contract).
- **Live episode**: pick a task (rung), seed, perturbation preset and rollout contract and watch an
  episode as it runs: each turn's images, the reply's plan and code, the cell result, then the
  score, the handover diagnostics verdict where the task has one, the third-person video and a
  self-contained replay page. Three modes:
  1. **Fine-tuned model**: an OpenAI-compatible endpoint (base URL, model id and key from Space
     secrets).
  2. **Teacher controller (no GPU)**: the privileged teacher that generated the teacher sets (true
     readings), writing its turns through the same environment.
  3. **Saved model episode (no GPU)**: a model's recorded replies from an eval, re-executed cell by
     cell in the simulator. The simulator is deterministic, so this reproduces the recorded episode
     and its score (16 of 16 checked, below).

The folder lives at `abc-halo/space/` in the monorepo; this README is also the Space card.

## How it runs an episode

Nothing about the episode is re-implemented here. `abc_space/live.py` loads a training-contract YAML
with Halo's `TrainingContract` (the eval's own reader), builds `AbcCodeEnvironment` from its
`environment_kwargs` and plays the episode with Halo's `play_episode`, the loop the eval and the
GRPO actors use. The model request is Halo's eval request (`_request_turn`: the contract's
temperature, token cap, thinking off; token-id capture is switched off because a generic endpoint
may refuse that vLLM field). Every live episode uses the deployment profile `minimal_v2_unaided`.
The contract is a parameter: `contracts/signal-v3.yaml` (contract c3: every image kept, no turn
count shown), `signal-v2-frozen.yaml` and `grpo-pilot-9b-reach.yaml` (what arm (b)'s 9B adapter was
evaluated under) ship with the Space, and `ABC_SPACE_CONTRACTS` replaces the list, so the app
follows whatever contract is current without code changes. Nothing assumes the 9B: the model is
whatever the endpoint serves.

`LiveEnvironment` subclasses `AbcCodeEnvironment` only to observe: it reports the system prompt,
each user turn exactly as the model receives it and each result, and records the episode with
`abc_rl.trace.TraceRecorder` (video on), so `abc_rl.replay.write_replay` produces the usual replay
page.

## Run it locally

From the checkout root, with the uv workspace and ABC fetched (`abc-halo/README.md`, Quickstart):

```bash
# 1. Docker, exactly as the Space builds it (CPU, OSMesa):
python abc-halo/space/build.py --out ~/abc-space-build
docker build -t abc-space ~/abc-space-build
docker run --rm -p 7860:7860 \
  -e ABC_SPACE_DATASETS="teacher-v4=/data/teacher-v4" -v "$PWD/abc-halo/data:/data:ro" \
  abc-space                                    # http://localhost:7860

# 2. Or without Docker, from a venv with requirements.txt installed:
H=$PWD; P=$H/abc-halo/packages
PYTHONPATH=$H:$P/abc-harness/src:$P/abc-rl/src:$P/abc-halo-env/src \
ABC_ROOT=<ABC checkout> MUJOCO_GL=egl \
ABC_SPACE_DATASETS="teacher-v4=$H/abc-halo/data/teacher-v4" \
python abc-halo/space/app.py
```

A re-rendered set that reuses another set's images takes options:
`ABC_SPACE_DATASETS="teacher-v4-c3=<dir>/teacher-v4-c3|images=<dir>/teacher-v4/sft|episodes=<dir>/teacher-v4"`.
All settings are environment variables, listed in `abc_space/config.py`.

Saved model episodes come from an eval run's outputs:

```bash
python -m abc_space.saved build --eval-dir <run>/eval/step726/main --label "arm (b) 9B" --out saved.jsonl --n 8
python -m abc_space.saved verify saved.jsonl --limit 16      # re-executes each, compares the score
python -m abc_space.stub_server saved.jsonl --id <record id> --port 8011   # fake model endpoint
```

Tests (non-UI logic: dataset index, episode runner on the fake backend, model requests through the
stub server, wall-clock cap, build checks):

```bash
cd abc-halo && .venv-halo/bin/python -m pytest space/tests     # all; the live tests need Halo
.venv/bin/python -m pytest space/tests                          # without Halo: live tests skip
```

## Publishing (only on the participant's word)

Nothing has been published. A Space is its own git repo with no access to this monorepo, so
`build.py` stages a self-contained folder: the app, `vendor/` copies of this checkout's `halo/`
(Apache-2.0, licence files included), `abc_harness`, `abc_rl`, `abc_halo` and `fetch_abc.py`, the
contracts, and `BUILD.json` (source commit, dirty flag, file hash). It refuses a folder with a
symlink, a nested `.git`, a file over 200 KB, a data or image file, or anything that looks like a
credential. The Docker build fetches ABC (the public fork `pham-tuan-binh/abc` at its pinned commit)
and its sha256-checked assets into the image. Once the public Halo fork holds this code, the
vendored copy can be replaced by `pip install git+https://github.com/<owner>/halo@<commit>` plus
`--no-deps` installs of the three packages from the same commit; until then the vendored copy is
the only way the packages get in.

What must be public first: the teacher dataset repo(s) the dataset tab reads (layout as on disk:
`episodes.jsonl`, `sft/train.jsonl`, `sft/images/...`), the saved-episodes JSONL (same dataset repo,
e.g. `demo/saved_episodes.jsonl`), and for the model mode the model on an endpoint.

The one command, after `hf auth login` with a write token (Space name is a placeholder):

```bash
python abc-halo/space/build.py --out ~/abc-space-build && \
  hf repos create <owner>/abc-code-as-policy --type space --sdk docker --exist-ok && \
  hf upload <owner>/abc-code-as-policy ~/abc-space-build . --type space
```

Then set variables and secrets on the Space (`hf spaces variables add` / `hf spaces secrets add`):
`ABC_SPACE_DATASETS=teacher-v4=hf://<owner>/<dataset>` and `ABC_SPACE_SAVED=hf://<owner>/<dataset>/demo/saved_episodes.jsonl`
as variables; `ABC_SPACE_BASE_URL`, `ABC_SPACE_MODEL`, `ABC_SPACE_API_KEY` as secrets (never in
files). `HF_TOKEN` is needed only while a dataset repo is private.

## Hardware

Measured on 5 Dec 2026 on this team's host (16 cores, 29 GB): the Space image run with
`docker run --cpus=2 --memory=16g`, the shape of a free CPU basic Space (2 vCPU, 16 GB), rendering
with OSMesa in software. Hugging Face's own build and scheduling times were not measured (nothing
was published).

| What | Measured |
| --- | --- |
| `docker build` of the staged folder, cold (wheels, then ABC and its 0.5 GB of assets) | 245 s; rebuild after an app change 1.7 s |
| image size | 4.97 GB (torch CPU, Halo's import-time dependencies, ABC assets) |
| container start to HTTP 200, image present | 2.9-3.3 s |
| memory idle / peak over the episodes below | 163-165 MiB / 2.0 GiB without video, 3.2 GiB with video at 10 fps |
| dataset tab: index teacher-v4 (11,073 rows, 207 MB) on first use | 0.62 s; the script that indexed teacher-v4 and teacher-v4-c3 and opened two episodes peaked at 46 MB RSS on the host |
| dataset tab: open an episode (5 turns, 7 images) | 0.21 s |
| first episode in a fresh process: imports and scene reset | 8.4-9.1 s; later resets 1.3-1.7 s |
| simulator seconds per turn, no video (teacher, 3 tasks; 12 turns) | 0.8-2.9 s (first turn of an episode the slowest) |
| same with video at 4 fps / 10 fps (`spell.reach_above` seed 10001) | 12.4 and 6.2 s / 28.0 and 13.2 s for its two turns |
| whole episodes through the UI, no video | teacher 2 turns 6.7 s, 6 turns 8.7 s; saved model episode 4 turns 8.3 s; model via the stub endpoint 7 turns 10.8 s |
| a saved model episode with video (4 fps, 4 turns) | 28.4 s |
| on this host's own CPUs with EGL (venv, no limits) | teacher 2 turns 4.9 s, 6 turns 4.7 s; 16 saved episodes (83 turns) re-executed in 100 s |

Where the model runs, which the Space does not do itself: the only GPU numbers we have are from
arm (b)'s eval of the 9B adapter (`runs/warmstart/warmstart-v3-true/eval/step726/main`): the merged
model on Halo's vLLM image on one H100, with 6 x 8 episodes in flight, answered 3,020 turns in a
median 8.9 s (p90 11.5 s) with median prompts of 6,780 tokens and replies of 416. A single viewer
should be faster than that loaded server; that was not measured.

Recommendation for the demo: the Space on **CPU basic** (viewer, simulator, teacher and saved
episodes all fit, with video off by default or at 4 fps), and the model on **our own vLLM server**
(Halo's vLLM image with the merged model, as the warm-start evals serve it) on one GPU VM for the
duration of the demo, reached through `ABC_SPACE_BASE_URL` with an API key (`vllm --api-key`).
That is the path every number above came through. A Hugging Face Inference Endpoint running the
vLLM engine on the published merged model is the hosted alternative (same OpenAI API; the app
needs no change), not tried. ZeroGPU is not recommended: it requires the Gradio SDK rather than this
Docker image (OSMesa and the ABC assets would move to start-up), generation would run through
transformers in the Space process instead of vLLM, and a 27B model needs most of a ZeroGPU slice;
none of it was tried. Without any endpoint the Space still shows the teacher and the saved model
episodes, which reproduce the model's recorded scores.

## Safety

Model-written code runs only inside the harness's per-episode sandboxed interpreter
(`sandbox: subprocess`, from the contract; `packages/abc-harness/README.md`, "Isolation"): a
separate `python -I` process with a scrubbed environment (no Space secret reaches it), a cell guard,
an audit hook, `RLIMIT_AS`, `RLIMIT_FSIZE=0`, `RLIMIT_NPROC=0`, `PR_SET_NO_NEW_PRIVS`, a sealed
descriptor table and parent-enforced timeouts. Landlock is used where the kernel and the container
runtime allow it; every live episode shows the Landlock ABI in force ("Cell isolation" line).

What holds in a container, measured in the image above under Docker 29 on Linux 7.0 (the
"Cell isolation" line of each live episode): the subprocess sandbox, the rlimits and
`PR_SET_NO_NEW_PRIVS` need no privilege and work; Landlock reported ABI 8 (Docker's default seccomp
profile allows the Landlock calls on this kernel). On a Hugging Face Space the kernel and runtime
are theirs: if Landlock is unavailable there the harness runs without that layer and the line shows
ABI 0 (not observed, since nothing was published). `RLIMIT_NPROC=0` counts every process of the
uid, which is why the cell process cannot fork even though the app shares uid 1000 with it. Not
present in either place: seccomp filtering of the cell process, a separate uid, a cgroup around the
cell. The harness README names these as the next layers for untrusted models.

The app itself: one episode at a time for the whole Space (`concurrency_limit=1` on the run event,
queue of 16, the Run button disabled while an episode runs), a wall-clock cap per episode
(`ABC_SPACE_MAX_EPISODE_S`, default 600 s; checked before every model request, and the whole episode
is cancelled 180 s past it), model output escaped before display, the endpoint key never shown,
logged or written (a test checks the controller's repr; a run with a marker key left no trace in
the logs, the work directory or Gradio's cache), Gradio analytics off, old episode outputs pruned.

## Known limits

- Not published or run on Hugging Face hardware: Space build time, scheduling, Landlock there and
  the Hub dataset source (`hf://...`, tested only with a stubbed file listing) are unverified.
- The model path was verified against a stub server that replays a recorded model episode over
  the OpenAI API (7 turns, the recorded score reproduced); no live adapter endpoint was used.
- Video is the slow part on a CPU Space (software rendering of every frame); it is off unless the
  viewer ticks it, at 4 fps (`ABC_SPACE_VIDEO_FPS`).
- One simulator at a time for the whole Space: with a model at ~9 s per turn, a 7-turn episode
  holds the queue for about a minute and a half.
- Some seeds of some scenes are rejected at reset (an object still moving after the settle); the
  episode then ends with "Reset failed" and the viewer picks another seed.
- The image is 5 GB because importing `halo.environments` imports torch, transformers, ray, mcp,
  ddgs, trl and triton. A lighter image needs Halo's environment package importable without them.
- The live runner calls two private helpers of Halo's eval runner (`_request_turn`,
  `_bind_eval_effort`) so the request is the eval's own; a rename in Halo breaks it loudly.
- The dataset tab reads the row format of `make_teacher_dataset.py rows` (v2 per-turn rows and c3
  one-row-per-episode both tested); perception rows are not shown.
