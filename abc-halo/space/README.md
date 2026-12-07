---
title: ABC code-as-policy
emoji: 🦾
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Watch and drive a VLM that controls two robot arms by writing Python
---

# ABC code-as-policy: episode viewer and live simulator

A vision-language model (Gemma 4 26B-A4B with a LoRA, post-trained with Halo for the White Circle Halo
Competition) drives the two arms of ABC-Sim (MuJoCo) by writing one Python cell per turn against a small SDK.
This Space shows recorded episodes and lets a visitor play the model's role in the real simulator.

- **Recordings** scrub in the browser. MuJoCo's own WebAssembly build (3.8.1, the simulator's release) sets each
  recorded state and three.js draws it. The default view is the 3D stage, one column (the goal, the frame the model
  saw, its plan, its code with the running line marked, the result behind a disclosure) and one timeline row; the
  "⋯" menu holds stepping, speed, the expanded timeline, plots from the state, details and the **advanced view**
  (`advanced.html`: every stream as its own view, side panels, a multi-row timeline). No server work per frame.
- **Take the controls** runs a cell, the teacher's turn or the served model's turn in the real harness on the
  server: the same `AbcCodeEnvironment`, sandbox, tools and budgets as the model, under contract v3 (silent cap of
  20 turns, `minimal_v2_unaided`). The result and the state timeline come back and play in the same views.
- **About the project** (`/writeup.html`) renders `WRITEUP.md`.

## Run it locally

```bash
bash abc-halo/space/run_local.sh <recordings>     # http://localhost:7860, 2 CPUs, 16 GB, CPU only
```

It stages the Space (`build.py`), builds the image as the Space builds it and runs it with the recordings
mounted read-only. `ABC_SPACE_ENV_FILE=<file>` passes settings (a model endpoint, limits).

The recordings are a build product, not part of the repository:

```bash
cd abc-halo
uv run python -m abc_space.curate space/curated.yaml --out <recordings>   # with abc-halo/.venv-halo and ABC_ROOT
```

`curated.yaml` lists the episodes. `curate` fetches each source (a teacher episode folder, `gs://` at build time; a
judged-eval or `rollouts.py` eval record), re-executes every recorded reply through the harness, and writes
`index.json`, `episodes/<id>/{episode.json,timeline.bin.gz,images/}`, `scenes/<key>/{twin.mjb,scene.json}` and
content-addressed `assets/`. Each turn keeps the recorded result next to the re-executed one with a verdict
(`same`; `rounding`, each number moved by one unit of its last printed digit; `differs`).

A static copy of the viewer needs no server at all: serve `web/` (after `python web_vendor.py web`) with the
recordings under `web/data/`; *Take the controls* is then disabled.

## How it is built

| Module | Owns |
| --- | --- |
| `abc_space/episodes.py` | the one reader of recorded episodes (teacher traces, judged-eval and `rollouts.py` records) |
| `abc_space/replay.py` | re-executing a recording through `AbcCodeEnvironment` and writing its bundle |
| `abc_space/timeline.py` | qpos at every control step, the moves and looks, the plotted series |
| `abc_space/scene.py` | the browser's kinematic twin (`twin.mjb`) and visual assets of a live scene |
| `abc_space/session.py` | live sessions and their limits |
| `abc_space/model.py` | the served model behind an OpenAI-compatible endpoint |
| `abc_space/server.py` | static files and the API (`/api/config`, `/api/tasks`, `/api/sessions/...`) |
| `abc_space/config.py` | every setting, from the environment (table in the module docstring) |
| `web/` | the viewer: `engine.js` (MuJoCo WASM + three.js) and `data.js` (recordings, lookups, the live-session client) shared by the default view (`index.html`, `minimal.js`, `strip.js`) and the advanced view (`advanced.html`, `app.js`, `live.js`, `layout.js`); `timepanel.js` and `plots.js` serve both |

The twin is built from the live, post-perturbation compiled model with `MjSpec`: the same bodies, joints, qpos
layout, geom frames and cameras, without meshes, textures or collision data (8-12 KB gzipped). Its geom and camera
poses match the simulator's kinematics; `tests/test_replay.py` checks every drawn geom against the simulator at
sampled frames of a live episode. The browser draws meshes and textures from content-addressed files that scenes
share. It is a WebGL drawing, not the simulator's renderer, so the frames the model saw are always the recorded
ones and the 3D view says so.

Packages enter the image as a copy of the monorepo's sources pinned by the commit in `BUILD.json` (`vendor/`):
`halo/` (Apache-2.0, licence included), `abc_harness`, `abc_rl`, `abc_halo`. ABC is fetched at its pinned commit
with sha256-checked assets, and the viewer's libraries (MuJoCo 3.8.1 WASM, three.js 0.170.0, marked 15.0.12) by
npm sha512 at build time.

## Limits and safety

- Cells run in the harness's sandbox: a separate `python -I` process with a scrubbed environment (no Space secret
  reaches it), an import allowlist, no `open`/`eval`/`exec`/`__import__`, an audit hook, rlimits, no new processes,
  a sealed descriptor table (no sockets), Landlock where the kernel allows it, and the harness's 20 s compute cap
  per cell. Tests: `tests/test_session.py` (refusals of `socket`, `open`, `eval`, `__import__`).
- Sessions (`session.py`): 2 simulators at once, a 12 GB budget counted from each task's measured peak, one session
  per browser, 5 minutes idle and 30 minutes in total, 90 s wall clock per step (the session is ended), 2 s
  between cells. The model endpoint's key is a secret, never logged, shown or sent to the browser.

## Measured

On this team's laptop (Ryzen, Radeon 680M integrated), 7-8 Dec 2026. The container ran with `--cpus=2
--memory=16g` (the free CPU Space shape) and OSMesa.

| What | Measured |
| --- | --- |
| image: cold build / rebuild after an app change / size | 239 s / 3 s / 4.72 GB |
| container start to HTTP 200; idle memory | 1.1 s; 74-130 MiB |
| OSMesa render of one 640x480 frame, 2 CPUs (put_relative, clutter, bottles) | top 598-610 ms, wrist 401-424 ms |
| live session start: first after boot / later | 8.7 s / 2.8-3.9 s; from a recording, plus the replayed turns |
| one teacher turn, cell executed (put_relative, clutter, bottles) | 0.8-3.0 s (the first, multi-look probe, slowest) |
| container memory with one live session (3 families) / after it closes | 1.7-2.7 GB / 1.0-2.2 GB |
| 12 curated recordings re-executed in the image | 102 of 103 turns identical, 1 rounding; state timelines byte-identical to the host's |
| browser: one scene (twin + meshes + textures) | 2.4-4.5 MB, assets shared between scenes |
| browser: cold load of a recording, Chromium, localhost / 25 Mbit/s | 0.4-0.5 s / 4.8-5.4 s (18.5-20.2 MB incl. the 8.9 MB WASM and the PNG frames) |
| browser: scrub, a new state every frame, 4 views + shadows | 44-47 fps, one seek 0.8-2.1 ms |

Hardware: **CPU basic** (2 vCPU, 16 GB) runs the viewer and two live sessions; HuggingFace lists it as free.
CPU upgrade (8 vCPU, 32 GB) would allow more simultaneous sessions; not measured. A static Space (the viewer and
recordings only, no live cells) needs no server and serves any number of visitors. The model runs elsewhere, behind
an OpenAI-compatible endpoint (`ABC_SPACE_BASE_URL`, `ABC_SPACE_MODEL`, `ABC_SPACE_API_KEY` as Space secrets);
without one the model button says so and the saved model episodes remain.

## Publishing (only on the participant's word)

```bash
hf auth login
python abc-halo/space/deploy.py --space <owner>/<space> --dataset <owner>/<dataset> --recordings <recordings> [--public]
```

It uploads the recordings to a dataset repo, stages and uploads the Space, and sets `ABC_SPACE_DATA_REPO` to the
uploaded revision: the Space downloads the recordings at start, and visitors' browsers load the recorded frames from
the Hub. A private dataset needs the Space secret `HF_TOKEN`, and the Space then serves the frames itself. Nothing
has been published.

## Tests

```bash
docker run --rm abc-space bash -c "pip install -q --user pytest && python -m pytest -q tests"   # 25, in the image
```

`test_scene.py` (twin kinematics), `test_replay_compare.py` (verdicts), `test_session.py` (limits, sandbox refusals,
wall-clock cap), `test_replay.py` (determinism, scrubbed geometry), `test_server.py` (API, one session per browser,
the model through a stub endpoint).

## Known limits

- Not run on HuggingFace hardware: build time, scheduling, Landlock there and the Hub data path are unverified.
- Browsers tested: Chromium (GPU), Firefox under Xvfb (software GL), WebKit, a 390 px wide viewport. Not tested:
  Safari on macOS, real phones. Without WebGL the 3D and live views say so and the rest works.
- The teacher plays a session only from its start (it keeps every image it has seen), and not full
  `bottle_placement` or `bottle_throw` from a fresh scene.
- `rollouts.py` evals keep no images: those recordings show the frames the re-execution rendered, marked as such.
- The model path was tested against the stub endpoint (`abc_space/stub_server.py`), not a live adapter.
