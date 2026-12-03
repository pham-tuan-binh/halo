# baseline-sample

What untrained candidate models do in the `abc_code` environment before any
GRPO step: can they see (a single-turn pointing probe), and do GRPO-shaped
groups of closed-loop episodes produce reward variance under the training run's
own rollout contract. The study answers Q1-Q6, Q14 and the first part of Q15 of
`docs/EXPERIMENTS.md` and picks the base model, observation mode, group size,
concurrency and eval size for the real run. No training happened here.

Contents: Reproduce · Setup · Q14 perception probe · Rollout method ·
Q1 signal · Q2 model choice · Q3 pixels · Q4 economics · Q5 perturbations ·
Q6 eval noise · Q15 pass band · What the trajectories show · Trainability ·
Cost · Limitations · Layout

## Reproduce

One model's row of `scores.md` (probe, text and image rollouts on 6 groups of 8,
score table), on a host with the simulator and Halo importable (see Setup):

```bash
cd abc-halo
bash baseline-sample/reproduce.sh Qwen/Qwen3.5-2B                 # model served by vLLM on :8000
OPENROUTER=1 bash baseline-sample/reproduce.sh qwen/qwen3.5-9b     # OpenRouter; OPENROUTER_API_KEY in the env
python3 baseline-sample/scores.py                                  # scores.json + scores.md from all results
```

Expect `probe/results/<model>/{answers.jsonl,summary.json}`,
`rollouts/results/core3-{text,image}-<model>/episodes.jsonl` and a regenerated
`scores.md`. The probe takes about 7 minutes per model on one L4 and about
10 minutes through OpenRouter; 48 closed-loop episodes of Qwen3.5-2B take about
15 minutes on one L4, of Qwen3.5-4B 40 minutes.

## Setup

- **Hardware.** SkyPilot cluster `abc-pilot`, `infra/sky_pilot.yaml`. First
  a GCP `g2-standard-32` (1x L4 24 GB, 32 vCPU, 128 GB, $1.73/h): Qwen3.5-2B/4B
  probe and core rollouts. Then an `a2-highgpu-2g` (2x A100 40 GB, 24 vCPU,
  170 GB, $8.03/h): Hub-checkpoint probes and all rung runs, one model per
  GPU, simulators rendering with EGL on the other GPU under
  `ABC_RL_PROFILE=render_lite`. vLLM 0.34.0 serves bf16 Hub checkpoints
  (`infra/serve.sh`). It installs only with `--override numpy==2.4.6`: it
  needs mistral-common >= 1.13, which caps numpy below 2.4 while vLLM pins
  2.4.6. vLLM 0.32.0, the Halo serving image's version, has the same
  conflict.
- **OpenRouter** (`openrouter/`) serves the models too large for the L4. Every
  request carries reasoning off, usage accounting, and a provider restriction
  from `openrouter/models.json`: one pinned provider for the probe, and for
  rollouts a fallback list limited to one quantisation. The provider that
  served each turn is recorded. All 13 models answered a coloured-square check
  4/4 on their pinned provider (`openrouter/image_check.jsonl`), so images
  reach the model. Muse-Glimmer-30B and Inkling-2-Small refuse reasoning off
  and run with `reasoning: low`.
- **Simulator.** ABC fork `pham-tuan-binh/abc` at `64a6350` (`2ed89fe` is not on
  the fork's remote). The scripted handover on seed 5 succeeds on the VM in
  11 s. Rendering is on the CPU (Mesa llvmpipe through EGL, about 1.2 s per
  640x480 frame under load), not the L4: see Q4.
- **Halo.** Halo's own eval episode loop (`eval_runner.run_episode`) on CPU
  torch, environment and rollout contract built from
  `configs/grpo-abc-text.yaml` exactly as `eval_abc.py --training_config`
  does: `max_turns` 12, `max_tokens` 2048 per turn, `max_episode_tokens`
  20000, temperature 1.0, thinking off, `max_length_cutoff_recoveries` 2,
  `minimal` SDK profile, `subprocess` sandbox. The only override is
  `request_timeout` (900-1200 s instead of 120 s) for the L4 runs: at 32
  concurrent 2,048-token turns the L4 answers slower than 120 s, and Halo then
  ends the episode early and grades it (first Qwen3.5-2B batch discarded for
  that reason).

## Q14 perception probe

`probe/probe_scenes.py` resets 197 scenes through `AbcCodeEnv` (handover 40,
bottle_placement 25, grab_from_clutter 45, put_relative 10, five spell words
16 each, seeds 40,000+, `mild` perturbation, the training render path at
640x480) and renders the same top camera once more as a MuJoCo segmentation
image with multisampling off (16x MSAA blends segmentation colours at edges
into wrong ids). Ground truth per target: the visible pixels of the object's
bodies and their centroid; for a gripper, the projection of the tool point
from `RobotState` and the visible finger pixels.

`probe/probe_query.py` asks one single-turn question per (scene, target,
image size, format), temperature 0, thinking off: point at the object named
in the instruction (the handover object, a plastic bottle, the bin, the
clutter target, a letter block) or at a gripper, either as `x,y` pixels or in
Qwen's grounding format (`point_2d` on a 0-1000 grid); a left/right half
question; and which of two things is farther from the arm bases. Each answer
is scored under every reading the models use: pixels, 0-1000 `[x, y]` (Qwen),
0-1000 `[y, x]` (Gemma) and 0-1 (Inkling); the table reports the reading
with the lower object error per model.

| Model | Served by | Reading | Image tokens 640x480 | Object median px | Object p90 px | Object within 20 px | On object | Gripper median px | Gripper within 20 px | Left/right | Farther | Object within 20 px at 320x240 | Probe cost USD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| google/gemma-4-26B-A4B-it | Parasail bf16 | `[y, x]` 0-1000 | 268 | 4.1 | 104.9 | 0.771 | 0.75 | 25.1 | 0.155 | 0.883 | 0.746 | 0.368 | 0.17 |
| Qwen/Qwen3.6-35B-A3B | CoreWeave fp8 | `[x, y]` 0-1000 | 302 | 4.9 | 156.2 | 0.691 | 0.684 | 21.7 | 0.393 | 0.818 | 0.900 | 0.177 | 0.16 |
| Qwen/Qwen3.5-35B-A3B | DeepInfra fp8 | `[x, y]` 0-1000 | 302 | 5.1 | 138.4 | 0.712 | 0.698 | 20.1 | 0.492 | 0.874 | 0.907 | 0.184 | 0.20 |
| Qwen/Qwen3.8-Flash-Next | Alibaba (quantisation not stated) | `[x, y]` 0-1000 | 302 | 5.7 | 136.7 | 0.604 | 0.604 | 25.2 | 0.251 | 0.810 | 0.854 | 0.066 | 0.13 |
| Qwen/Qwen3.6-27B | DeepInfra fp8 | `[x, y]` 0-1000 | 302 | 5.8 | 138.2 | 0.684 | 0.688 | 22.1 | 0.371 | 0.818 | 0.946 | 0.146 | 0.51 |
| Qwen/Qwen3.8-27B | DeepInfra fp8 | `[x, y]` 0-1000 | 302 | 7.8 | 182.7 | 0.618 | 0.625 | 24.6 | 0.234 | 0.781 | 0.900 | 0.323 | 0.27 |
| Qwen/Qwen3-VL-8B-Instruct | Parasail bf16 | `[x, y]` 0-1000 | 302 | 9.0 | 123.3 | 0.635 | 0.615 | 22.5 | 0.434 | 0.846 | 0.875 | 0.236 | 0.22 |
| **Qwen/Qwen3.5-9B** | Parasail bf16 | `[x, y]` 0-1000 | 302 | 10.9 | 151.0 | 0.649 | 0.611 | 20.1 | 0.497 | 0.862 | 0.896 | 0.135 | 0.11 |
| thinkingmachines/Inkling-2-Mini | DeepInfra fp4 | `[x, y]` 0-1 | 195 | 44.2 | 181.0 | 0.250 | 0.26 | 29.2 | 0.287 | 0.765 | 0.914 | 0.069 | 0.08 |
| Qwen/Qwen3.5-4B | vLLM on L4 bf16 | `[x, y]` 0-1000 | 302 | 45.2 | 169.9 | 0.184 | 0.201 | 28.6 | 0.317 | 0.802 | 0.282 | 0.042 | - |
| Qwen/Qwen3.5-2B | vLLM on L4 bf16 | `[x, y]` 0-1000 | 302 | 45.7 | 194.2 | 0.205 | 0.201 | 82.4 | 0.013 | 0.733 | 0.150 | 0.073 | - |
| meta-models/Muse-Glimmer-30B | DeepInfra bf16, reasoning low | `[x, y]` 0-1000 | 393 | 48.7 | 191.2 | 0.073 | 0.132 | 29.7 | 0.302 | 0.785 | 0.900 | 0.017 | 1.26 |
| mistralai/Ministral-3-8B-Instruct-2512 | Mistral | pixels | 432 | 105.1 | 178.2 | 0.035 | 0.056 | 203.9 | 0.000 | 0.676 | 0.911 | 0.010 | 0.18 |
| mistralai/Ministral-3-3B-Instruct-2512 | Mistral | pixels | 432 | 117.1 | 218.2 | 0.045 | 0.069 | 191.8 | 0.000 | 0.668 | 0.475 | 0.035 | 0.10 |

n = 288 object and 394 gripper questions per model and size; "on object"
counts answers on the target's visible pixels dilated by 5 px. Qwen3.5-2B and
4B also ran at 448x336 (142 image tokens): 0.108 and 0.18 within 20 px.
Inkling-2-Small was stopped after ~$2 of forced-reasoning answers without a
summary; it does not fit our budget anyway (Trainability).

How to read it:

- **The jump is between 4B and 9B.** Qwen3.5-2B and 4B put a fifth of their
  answers within 20 px of the named object; Qwen3.5-9B and every larger Qwen
  put two thirds there, with a median of 5-11 px. The long p90 tail (100-180
  px) is the wrong object picked, not a noisy point on the right one.
- **Keep 640x480.** At 320x240 (82 Qwen image tokens) every Qwen model loses
  most of its localisation (0.07-0.32 within 20 px). Gemma's processor uses
  268 tokens at any size, so a smaller frame saves nothing there.
- **Grippers are harder than objects** for every model (best: 0.50 within
  20 px for Qwen3.5-9B and 35B-A3B), and the 2B cannot find them at all.
- **Answer formats differ by family, and a pixel prompt does not override
  them.** Asked for "pixel coordinates ... x from 0 to 639", Qwen models answer
  on their 0-1000 grid (`850,580` on a 640x480 image). Gemma answers `[y, x]`,
  Inkling `point_2d` on a 0-1 grid, and Inkling-2-Mini through DeepInfra
  returns every answer twice (`BB`, `leftleft`). Any SDK text or prompt that
  asks a model for pixel positions has to state the grid it will be read on,
  or convert from the family's native one.
- Left/right is easy for every model (0.67-0.88); "farther from the arm
  bases" separates the small models (0.15-0.28) from the rest (0.75-0.95).

## Rollout method

`rollouts/rollouts.py` runs GRPO-shaped groups: every row of a rows file is one
group, `--samples 8` episodes on the same task, seed and perturbation, spread
over spawn processes as a group spreads over Halo's Ray actors. Every episode
is `eval_runner.run_episode` on the `abc_code` environment; the driver adds
per-turn token usage, latency, provider and cost from the server's replies,
per-episode simulator wall and thread-CPU seconds (reset and cells), per-process
RSS and CPU, and the server's token counters. `rollouts/make_rows.py --screen`
resets each candidate seed and skips scenes that cannot be a group: about half
of the `handover` rung seeds raise `RungUnavailable: No reachable, unambiguous
target among 1 objects` (10 of 24 in 50,000-50,023), and seeds that lose an
object at reset. `rollouts/analyze.py` summarises runs; definitions:

- **objective**: the episode's grade, `clip((settled - reset) / (1 - reset), 0, 1)`
  of the native or rung evaluator. **success**: the evaluator's own flag.
- **signal**: share of groups whose valid episodes do not all have the same
  objective; the share GRPO learns from with `drop_degenerate_groups: true`.
- **valid-cell rate**: cells with status `ok` over all executed cells.
- Episodes Halo would drop (simulator or sandbox crash, object lost at reset,
  a generation the server never returned) are counted apart, never as 0.

Conditions, all `minimal` profile, `mild` perturbation unless stated: `core`
(24 groups: `handover.reach_above`, `handover.reach`, `handover.grasp_lift`,
`grab_from_clutter.reach`, full `handover`, full `bottle_placement`, 4 seeds
each) and `core3` (6 groups: `handover.reach_above`, `grab_from_clutter.reach`,
full `handover`, 2 seeds each, the first two seeds of `core`). The spell tasks
are excluded: through our backend the full spell tasks still score 0 at reset
(`spell_cat` seed 0: `{'reward': 0.0, 'success': False}`).

## Q1 signal and Q15 pass band

**Qwen3.5-9B (Hub checkpoint, bf16), image observations, `minimal`, `mild`:**
four rungs on five families (`handover`, `bottle_placement`,
`grab_from_clutter`, `put_relative`, `spell`), two screened seeds each, groups
of 8 (`rollouts/results/rungs-image-qwen3.5-9b`, 320 episodes, 2 invalid).

| Rung | Valid | Passes | Mean objective | Non-zero episodes | Groups with variance | Valid-cell rate | Turns cut at 2048 tokens |
|---|---|---|---|---|---|---|---|
| reach_above | 80 | 0 | 0.003 | 3 | 3/10 | 0.694 | 0.075 |
| reach | 79 | 0 | 0.003 | 2 | 2/10 | 0.675 | 0.121 |
| touch | 79 | 1 | 0.016 | 3 | 3/10 | 0.707 | 0.067 |
| grasp_lift | 80 | 0 | 0.000 | 0 | 0/10 | 0.667 | 0.103 |

Full tasks (`core` run through OpenRouter, same model): 0 passes in 64
episodes of `handover` and `bottle_placement`; `handover` paid 0.40 once for
an object pushed toward the centre line.

**No rung is in the 20-80 % pass band; every rung is at or near 0 %.** Every
group with reward variance holds exactly one non-zero episode, so with groups
of 8 GRPO gets a gradient on 0-30 % of groups and each comes from one lucky
sample. `grasp_lift` gives nothing. A warm start (Q7) or an easier first rung
is needed before GRPO on these rungs; see "What the trajectories show" for
what that rung should teach.

**Model comparison on `reach_above` and `reach`** (20 groups x 8, image,
`minimal`; rows `reach2`, the reach rows of the 9B run above):

| Model | Valid | Passes | Non-zero | Groups with variance | Mean objective | Valid-cell rate | Unreachable cells | Tokens per turn | Probe objects within 20 px |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | 159 | 0 | 5 | 5/20 | 0.003 | 0.685 | 0.022 | 995 | 0.663 |
| Qwen3-VL-8B-Instruct | 160 | 0 | 1 | 1/20 | 0.001 | 0.469 | 0.268 | 816 | 0.628 |
| Qwen3.5-4B | 158 | 1 | 4 | 2/20 | 0.007 | 0.676 | 0.017 | 972 | 0.201 |

The 4B's pass and the extra non-zero episodes in one `bottle_placement` group
came from a guessed far-left target (below), not from localisation.

## Q3 pixels, and depth

Qwen3.5-9B on the same 20 groups (one seed per family and rung) x 8:

| Observation | Valid | Passes | Non-zero | Groups with variance | Mean objective | Valid-cell rate | Cells with an error | Turns cut at 2048 tokens | Tokens per turn |
|---|---|---|---|---|---|---|---|---|---|
| text, `minimal` | 160 | 0 | 2 | 2/20 | 0.005 | 0.549 | 0.385 | 0.319 | 1,456 |
| image, `minimal` | 159 | 0 | 2 | 2/20 | 0.002 | 0.676 | 0.278 | 0.088 | 938 |
| image, `minimal_depth`, depth `sim` (exact) | 160 | 2 | 5 | 5/20 | 0.018 | 0.653 | 0.310 | 0.110 | 1,003 |
| image, `minimal_depth`, depth `sim_noisy` | 160 | 1 | 2 | 2/20 | 0.007 | 0.658 | 0.309 | 0.104 | 999 |

- **Images make the code better, not the reward.** With the top view in the
  observation the model writes shorter cells (938 vs 1,456 tokens per turn),
  is cut at the token cap a third as often (9 % vs 32 % of turns) and more of
  its cells run (0.68 vs 0.55). Passes and signal are the same, near zero.
- **Its cells show it uses what it saw**: "Looking at the image, the red box
  is at the far right ... the closest object appears to be the small blue/red
  box"; "the left arm's gripper is directly above it" (it was not). It names
  the right objects and their image positions; it does not turn them into
  workspace coordinates.
- **Exact depth adds a little signal (5/20 groups, 5 non-zero episodes, 2 passes)**, both passes on
  `touch`, both from moving to a guessed point and descending until contact;
  the depth image itself was thresholded at the median and the "object"
  centroid included the arms. Simulator depth is the optimistic case (the
  depth study: a scripted reach scores 31/88 with `sim`, 9/88 with
  `sim_noisy`, 7/88 with the estimator). **With `sim_noisy` depth the gain
  disappears**: 1 pass, 2 non-zero, 2/20 groups, the same as image without
  depth. The base model does not use depth well enough for it to matter
  unless the depth is exact.


## What the trajectories show

At least five full trajectories per condition were read (`results/*/trajectories.jsonl`
keeps two groups per task and every rewarded episode). What the models do:

- **They find objects in the image and stop there.** Qwen3.5-9B (image)
  segments by colour with numpy, prints centroids in pixels, then guesses a
  workspace point: "From the image, the whisk is located near the left arm's
  base, slightly to the left ... Left arm base is at x~0.2"; "I'll assume the
  image center corresponds to the workspace origin (0,0)". Qwen3.5-4B (text)
  maps the whisk to `(0.09, -1.27, 0.08)`, out of reach. The `minimal` SDK
  suggests measuring the pixel-to-workspace mapping by moving a gripper; only
  Gemma-4-26B tries it regularly (3 of 4 read trajectories: "I will move the
  right arm to a few known positions to establish a pixel-to-meter mapping"),
  gets usable pairs ("(0.3, 0.0) -> pixel [203.4, 311.2]") and then breaks on
  the fit (swapped axes, `y = 2.5 m`) or on reachability.
- **Rewards so far are luck, not perception.** Qwen3.5-4B earned 0.48 on
  `grab_from_clutter.reach`: "since camera calibration is unknown ... let's
  assume the object is roughly in the center of the workspace", and the lemon
  happened to be near `(0.15, -0.05, 0.07)`. Its `bottle_placement.reach_above`
  pass followed a segmentation that returned the image centre and a
  hand-picked far-left target. On reach rungs the scorer pays for proximity,
  so GRPO's first easy gradient is "go to the middle of the table" or "go to
  the far left"; Q17 should watch for it.
- **One behaviour worth amplifying exists.** Qwen3.5-9B (text) servoed on
  numbers it computed from the image: "The error decreased from 77 to 41
  pixels after moving Y by -0.05m, suggesting progress ... I need to continue
  adjusting the Y position" (objective 0.64 on `handover.reach_above`). The
  only image-mode pass used the wrist camera the same way: "from the left
  wrist camera ... I'm very close to the leftmost bottle".
- **They claim success they did not check.** "The gripper does appear to be
  directly above the cutter ... Let me call done()" (Qwen3.5-9B; the gripper
  was 8 cm above the table, not over the cutter). Qwen3-VL-8B "verifies" with
  the distance to its own commanded target: "Distance from hover target:
  0.001 m. Gripper is within 3 cm of hover target!". 50-98 % of episodes end
  in `done()`.
- **Most turns are lost to the API, not to the task.** The commonest errors in
  every model: `.offset()` on a position tuple instead of a `Pose`
  (`'tuple' object has no attribute 'offset'`, repeated four times in one
  Gemma episode), blocked imports (`scipy.ndimage`, `cv2`, `skimage`,
  `from robot import ...`, `traceback`), poses unreachable "with the requested
  orientation" (`joint4 at their limit`), pure-Python pixel loops hitting the
  20 s cell compute limit, and with the small models 2,048-token cut-offs
  inside long comment blocks (Qwen3.5-2B had one episode end after three
  cut-offs and no executed cell).
- **Two harness issues seen:** after the cut-off recoveries run out the
  episode is recorded as `terminal_reason=agent_done` without a `done()` call;
  and 2 of 160 Qwen3.5-4B episodes ended with
  `SandboxCrashed: sandbox interpreter crashed (connection lost: EOFError; exit code 120)`.

## Q2 model choice

**Recommendation: Qwen/Qwen3.5-9B, image observations at 640x480, LoRA**
(ft-hf track). It is the smallest model that can see (probe: objects 11 px
median, 0.66 within 20 px, grippers 0.51; Qwen3.5-2B/4B 0.18-0.21 and the
grippers barely), it has the best valid-cell rate among the trainable models
that see (0.68), it fits 2x H100 with LoRA, and it is a dense Qwen3.5 composite
that Halo's sync gate admits (environmental GRPO on it is unvalidated: one
smoke test). Qwen3-VL-8B sees as well but runs a quarter of its cells into
unreachable poses (0.27 vs 0.02) and earned less (1/20 groups). Gemma-4-26B-A4B
sees best (0.77) and writes the cleanest code (valid-cell rate 0.84) and is
the one environmental-GRPO-validated VLM that may fit; it costs a LoRA run of a
26B MoE on one 80 GB trainer card (~48 GiB of bf16 weights) and is the
fallback if 9B proves too weak after a warm start. Qwen3.5-4B, the draft
config's model, earned about as much as 9B on the reach rungs, but only by
luck: it cannot localise, so it has nothing for GRPO to sharpen.

## Q4 economics

Measured per episode (median), minimal profile, 12 turns at most:

| Run | Served by, concurrency | Wall s | Model latency s | Simulator wall s | Simulator thread CPU s | Turns | Completion tokens | Row tokens (last prompt + last turn) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B image, core | OpenRouter bf16, 48 | 172 | 94 | 66 | 8.8 | 12 | 7,671 | 17,412 |
| Gemma-4-26B image, core | OpenRouter bf16, 48 | 162 | 79 | 77 | 10.5 | 8 | 6,908 | 15,279 |
| Qwen3.5-4B text, core3 | L4 bf16, 16 | 651 | 645 | 7.6 | 4.0 | 6 | 8,866 | 14,851 |
| Qwen3.5-2B text, core3 | L4 bf16, 32 | 327 | 318 | 4.7 | 1.7 | 6 | 8,985 | 13,502 |

- **Prompt growth.** The first prompt is 3.0-3.4k tokens (system prompt with
  the minimal SDK reference, instruction, state). Each turn adds 1.3-1.6k in
  image mode (two 302-token frames plus feedback and the reply): 3,289 /
  4,776 / 6,171 / 7,465 / 8,802 / 10,076 / 11,548 / 13,136 / 14,529 / 16,050 /
  17,740 / 19,193 tokens over turns 1-12 for Qwen3.5-9B. A full 12-turn
  episode ends just under the 20,000-token `rollout_max_episode_tokens`.
  Completions run 850-1,400 tokens per turn; 8-37 % of turns hit the
  2,048-token cap (the small models most).
- **Model time dominates.** With a served 9B model the simulator is a third of
  the wall time when it renders on the CPU (66 s of 172 s, Mesa llvmpipe
  ~1.2 s per frame) and a few seconds when it renders on a GPU (1.8-3.5 ms
  per frame). Simulator thread CPU is 2-11 s per episode; the rest of a
  worker's CPU is the sandbox running the model's own numpy code (cells time
  out at 20 s of compute) and Python overhead: 12-34 CPU-seconds per episode
  per worker process in total.
- **Memory.** About 0.9-1.1 GB of host RAM per concurrent episode (simulator,
  sandbox, Mesa context), 1.3-1.6 GB peak. With EGL on a GPU, a simulator's
  canvas holds 423 MiB of VRAM with the default profile (8192 px shadow map,
  16x MSAA, 1920x1080 buffer) and 80 MiB with `ABC_RL_PROFILE=render_lite`
  (2048 px, 4x). On the L4 beside vLLM, 60 default canvases filled the card
  and renders stalled; on the A100s the runs use `render_lite` on the GPU
  that is not serving the model. The training node has the same problem:
  both H100s are full, so render on CPU or with `render_lite`.
- **Throughput measured.** Qwen3.5-9B bf16 on one A100 40 GB (vLLM 0.34,
  `--gpu-memory-utilization 0.88`): ~800 generated tokens/s at 29 running
  sequences with the KV cache at 71 %, 2.6 image-mode episodes per minute
  (~160 per hour) at 32 concurrent episodes. Qwen3.5-4B on the L4: ~250
  tokens/s, 1.2 episodes per minute; Qwen3.5-2B on the L4: ~450 tokens/s.
  Prefix caching hits 61-81 % of prompt tokens (multi-turn history).
- **Projection for the training node** (one H100 80 GB serving Qwen3.5-9B,
  one training). Assumptions: decode is memory-bandwidth bound, so per-sequence
  speed scales with HBM bandwidth (H100 3.35 TB/s vs A100 1.55 TB/s, x2.2);
  the KV budget grows from ~9 GB to ~48 GB at 0.85 utilisation, so ~4x the
  concurrent sequences fit; the training config's 16 episodes per optimizer
  step (2 groups of 8); rollouts overlap training. Then 350-700 episodes per
  hour and **20-45 optimizer steps per hour** while the server stays the
  bottleneck, with 32-64 concurrent episodes needing 32-70 GB of host RAM and
  8-16 cores for simulators and sandboxes. The draft config's
  `max_concurrent_rollouts: 32` is about right; `rollout_actor_budget: 16`
  with 2 episodes each matches the GIL observation below. 200 steps at that
  rate take 4.5-10 hours.
- **GIL.** A worker process with 6 concurrent episodes sat at 100-170 % CPU:
  physics, rendering and the sandbox IPC of all its episodes share one
  interpreter, so episodes in one process slow each other. Halo's actors run
  many episodes on one event loop; keep 2-4 episodes per actor.

## Q5 perturbations

Qwen3.5-9B, image, `handover.reach_above` and `grab_from_clutter.reach`, 3
seeds per preset (60,000+), groups of 8; stopped at 129 of 192 episodes when
the OpenRouter budget ran out, so groups have 4-8 valid episodes.

| Preset | Valid episodes | Groups | Signal | Mean objective | Non-zero | Valid-cell rate | Cells with an error | Turns without code per episode |
|---|---|---|---|---|---|---|---|---|
| none | 31 | 6 | 0.17 | 0.013 | 0.03 | 0.578 | 0.384 | 0.06 |
| mild | 32 | 6 | 0.17 | 0.008 | 0.03 | 0.631 | 0.325 | 0.13 |
| strong | 32 | 6 | 0.33 | 0.004 | 0.06 | 0.490 | 0.457 | 0.13 |
| heldout | 34 | 6 | 0.17 | 0.001 | 0.03 | 0.608 | 0.360 | 0.12 |

The base model earns almost nothing under any preset, so objective and signal
cannot separate them (1-2 non-zero episodes per preset). The one measurable
change is code quality under `strong`: the valid-cell rate drops from
0.58-0.63 to 0.49. Perturbations do not need to be dialled down for the base
model's sake; whether `strong` slows learning can only be measured once a
policy earns reward.

## Q6 eval noise

The held-out suite comes from `scripts/make_dataset.py --splits heldout
--heldout-rows 120 --generator-seed 0 --screen`: the held-out families
(`sort_lego`, `dish_rack`), held-out spell words, and the core tasks under the
`heldout` perturbation band, seeds 20,000-29,999. The 64 spell rows are
dropped because the full spell tasks score 0 at reset through our backend. That
leaves 56 rows, 8 per task (`rollouts/rows/heldout56.jsonl`). The generator
already has the held-out split, so no change was needed.

Qwen3.5-9B (Hub, bf16), image, one episode per row: **0/56 passes, mean
objective 0.00001** (two `handover` episodes at 1e-5, `never_grasped`), valid-cell
rate 0.56. The base model sits at the floor, so its bootstrap standard error is
0 at every size (`results/heldout-image-qwen3.5-9b/bootstrap.json`); the
in-distribution core run gives 0.0053 at 192 episodes, 0.0074 at 96. The noise
in a tuned-minus-base comparison is therefore the tuned model's own binomial
spread. Episodes per arm to detect a gain at 90 % power, two-sided alpha 0.05
(`rollouts/bootstrap.py`):

| Gain in success rate | Base 0 (measured) | Base 0.02 |
|---|---|---|
| +0.05 | 200 | 357 |
| +0.10 | 95 | 132 |

The same counts hold for the mean objective when rewards are mostly 0 or 1;
partial credit lowers the spread and the count. **Use 200 held-out episodes**
(25 per task family, fixed seeds). Cost: 56 episodes took 1,074 s on one A100
at 32 concurrent episodes, so 200 take ~65 A100-minutes, ~30 H100-minutes
by the bandwidth ratio. While the base model stays at 0/56, its arm needs no
re-run.


## Trainability

From Halo's docs (`candidates.json`, with the file and line each claim rests
on), for our budget of 2x H100 80 GB, one trainer GPU and one rollout-server
GPU on one node:

| Model | Track | Environmental GRPO in Halo | Verdict on 2x H100 |
|---|---|---|---|
| Qwen3.5-2B / 4B | ft-hf | admitted by code (dense family), no recipe | fits |
| **Qwen3.5-9B** | ft-hf | admitted by code, no recipe | fits with LoRA |
| Qwen3-VL-8B-Instruct | ft-hf | admitted by code, never run | plausible with LoRA; one smoke test |
| Qwen3.8-27B | ft-hf | admitted by code; no recipe, no GPU run | plausible with LoRA (~50 GiB bf16 on the trainer); one smoke test |
| Qwen3.6-27B | ft-hf | not in Halo's docs | unknown |
| gemma-4-26B-A4B-it | ft-gemma | validated (LoRA ep1 recipes on 4 train + 4 serve GPUs) | plausible with LoRA (~48 GiB bf16 unsharded on one card); one smoke test |
| Qwen3.5/3.6-35B-A3B | ft-hf | validated (reference GRPO model, 4 + 4 GPUs) | marginal: ~67 GiB of bf16 weights on one 80 GB trainer card |
| Ministral-3 3B / 8B | ft-mistral | admitted, full-weight sync only (adapter sync refused) | plausible; one smoke test |
| Muse-Glimmer-30B | ft-meta | not validated (2-step recipe scored every episode 0) | marginal (LoRA SFT peaks at 89.8 GiB on one B300) |
| Qwen3.8-Flash-Next | ft-hf | experimental, config-checked only (EP8 + a server node) | does not fit (~235 GiB per GPU at EP1, 95 GiB n-gram table in host memory) |
| Inkling-2-Mini | ft-inkling | refused: no adapter-sync backend, no engine serves it | does not fit (no environmental GRPO path; LoRA SFT runs on one 94 GiB H200) |
| Inkling-2-Small | ft-inkling | validated through adapter sync only (2 train at EP2 + 2 serve, B300) | does not fit (~182 GiB per trainer rank) |

Halo's GRPO trainers are text-only today (`human-docs/models.md`), so every
row trains on text until the image patch lands; the image observation mode
of this study is what that patch would train on.

## Cost

- **OpenRouter: $12.15 by the key's own usage counter at the stop, against a
  cap of $12 ($0.15 over; the lead's later reading was $12.41).** Probe on 12
  models about $4.7 (Muse-Glimmer-30B $1.26 and the unfinished Inkling-2-Small
  ~$2, both with forced reasoning); Qwen3.5-9B image rollouts $2.48 (192
  episodes, $0.013 each); Gemma image and Q5 partial runs and smoke tests the
  rest. The overshoot came from projecting image episodes at $0.003-0.005
  from short test episodes; full 12-turn episodes cost $0.013. Text-mode
  episodes of Qwen3.5-9B cost $0.017 (longer completions).
- **GCP: about $29.** `g2-standard-32` (1x L4) for ~1.9 h at $1.73 ($3.3),
  then `a2-highgpu-2g` (2x A100 40 GB, asia-southeast1) for 3 h 11 min at
  $8.03 ($25.62 by `sky cost-report`). Both clusters are down. A100 capacity
  took ~50 minutes of region hopping to find.

## Limitations

- One sample of seeds per condition: 6-40 groups. With 0-5 % non-zero
  episodes, a signal fraction of 0.125 on 24 groups is 3 groups; read
  differences between conditions under ~3 groups as noise.
- The L4 runs used `request_timeout` 900-1200 s and Mesa rendering; the A100
  runs render with `render_lite` (2048 px shadows, 4x MSAA) on a GPU, so their
  images differ slightly from the probe's default-profile frames.
- OpenRouter providers serve fp8 or unstated quantisations for several
  models; the two finalists were re-probed on their exact Hub checkpoints
  (bf16, vLLM) and matched within 0.02.
- The full spell tasks are excluded (native evaluator scores 0 through our
  backend); the spell rungs use the rung scorer and are included.
- vLLM 0.34.0 here, 0.32.0 in Halo's serving image.

## Layout

| Path | What it holds |
| --- | --- |
| `reproduce.sh` | one model's probe, rollouts and score row |
| `scores.py`, `scores.json`, `scores.md` | one score row per model |
| `candidates.json` | trainability on 2x H100 from Halo's docs, with sources |
| `probe/` | `probe_scenes.py` (scenes and ground truth), `probe_query.py` (questions, scoring, `--rescore`), `table.py`, `results/<model>/` (`answers.jsonl`, `summary.json`; `hub_*` = served by us) |
| `rollouts/` | `rollouts.py` (driver), `make_rows.py`, `analyze.py`, `bootstrap.py`, `rows/` (the exact rows), `results/<run>/` (`episodes.jsonl`, trimmed `trajectories.jsonl`, `run.json`, `workers.jsonl`) |
| `openrouter/` | `client.py` (options, provider pinning, image check, spend), `models.json`, `rollouts.sh`, `batch.sh`, `image_check.jsonl` |
| `infra/` | `sky_pilot.yaml`, `serve.sh`, `requirements-halo-cpu.txt` |
