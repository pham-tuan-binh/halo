# signal

Can the base Qwen3.5-9B earn reward on the easiest rungs (`reach_above`,
`reach`) when the interface, the observation and the prompt stop wasting its
turns? The baseline study (`../README.md`) measured 0/80 and 0/79 passes and
reward variance in 8 of 40 groups, all from lucky guesses. This study builds
the `minimal_v2` interface, measures every variant with real rollouts on
training seeds, and hands the frozen interface to the GRPO run. No training
happened here.

Contents: Result · Frozen interface · Variants · What the trajectories show ·
Pointing · Dense objective · Blind policies · Episode economics · What still
fails · Reproduce · Seeds and data hygiene · Cost · Layout

## Result

Qwen3.5-9B, image observations, the frozen contract (T = 0.7, 7 turns), 60
fresh training groups x 8 (`rows/val60.jsonl`: generator seed 202, six groups
per family and rung, the training perturbation mix none/mild/strong), the same
groups in both profiles:

| Profile | Rung | Passes | Non-zero objective | Groups with variance | Mean objective |
|---|---|---|---|---|---|
| `minimal_v2_unaided` (deployment, evaluation) | reach_above | 10/240 (4.2 %) | 28/240 (12 %) | 15/30 | 0.058 |
| `minimal_v2_unaided` | reach | 1/240 (0.4 %) | 14/240 (6 %) | 11/30 | 0.014 |
| `minimal_v2` (training aid: finger markers, `marker_position`) | reach_above | 11/240 (4.6 %) | 40/240 (17 %) | 16/30 | 0.065 |
| `minimal_v2` | reach | 4/240 (1.7 %) | 34/240 (14 %) | 18/30 | 0.042 |
| baseline `minimal` contract (iteration groups, `mild`, T = 1.0, 12 turns) | reach_above | 0/64 | 3/64 | 2/10 | 0.014 |
| baseline `minimal` contract | reach | 0/58 | 2/58 | 2/10 | 0.001 |

**Neither rung is in the 20-80 % pass band.** What changed is the signal GRPO
needs: half of the groups now hold reward variance (unaided 15/30 and 11/30,
aided 16/30 and 18/30) instead of a fifth, and non-zero objectives are 3-4x as
common as under the baseline contract. Most of that variance is partial
credit (inside 10 cm of the target), not passes.

The aid matters little on `reach_above` (10 vs 11 passes, 15 vs 16 groups) and
a lot on `reach` (1 vs 4 passes, 14 vs 34 non-zero, 11 vs 18 groups): reaching
an object's upper half needs the final alignment close to the object, where
the unaided model loses its own gripper. One cell is near the band: aided
`handover.reach_above` (a single object on the table), 7/48 passes, 19/48
non-zero, 6/6 groups with variance; unaided the same groups give 2/48, 8/48,
4/6.

Seeds: training split only (0-9,999). Numbers are base model, no training.

## Frozen interface

Two profiles, selected per dataset row (`sdk_profile`); `minimal`,
`minimal_depth` and `full` are unchanged:

- **`minimal_v2_unaided`**: the deployment and evaluation interface. Fingers in
  their natural colour, no `marker_position`; the model reads its own gripper
  by eye. SDK text `packages/abc-rl/tests/golden/sdk_description_minimal_v2_unaided.txt`,
  prompt `abc-halo-v2-unaided` (`tests/golden/system_prompt_minimal_v2_unaided.txt`).
  `make_dataset.py` writes eval and held-out rows with it by default and
  refuses an aided profile for the held-out split.
- **`minimal_v2`**: the same plus two training-only aids (painted fingers,
  `marker_position`), for a curriculum that anneals the aided share to zero
  (`make_dataset.py --sdk-profile-mix minimal_v2=0.5,minimal_v2_unaided=0.5`).
  SDK text `.../golden/sdk_description_minimal_v2.txt`, prompt `abc-halo-v2`.
  `SdkProfile.aided` marks it; no reported number may use it.

Everything else in the table applies to both.

| Part | What changed | Where |
|---|---|---|
| Position-only motion | `robot.move(left=(x, y, z))` gets the first orientation the backend can plan: straight down (yaw 0, 180, +-90), then tilted forward 30/45/60 degrees, then horizontal; the arm's current orientation is tried first when it is one of them. A `Pose` keeps its orientation. | `abc_harness/orientation.py`, `sandbox/server.py` |
| Reachability | `robot.reachable(arm, position, quat=None) -> bool` plans without moving or spending budget. Backends serving the profile implement `check(waypoints)` (`PlanningBackend`). | `sdk.py`, `contract.py` |
| Unreachable messages | One sentence: out of reach and the closest reachable point, below the table, or "no gripper orientation reaches ...". | `sandbox/server.py` |
| Robot facts | Arm bases, home poses, reach per arm, where straight down works, object heights: `AbcBackend.info().extra["operator_notes"]`, stated in the SDK text. Nothing about the cameras beyond their mounting. | `abc_rl/backend/core.py` |
| Finger markers | The finger meshes are painted magenta (left) and cyan (right) for the episode; undone at close. Appearance only. | `abc_harness/markers.py`, `AbcBackend.paint_fingers` |
| `marker_position(image, arm)` | Image coordinates of an arm's grasp point, found by hue in the cell's own RGB array. No calibration, no simulator state. | `abc_harness/markers.py` |
| Image coordinates | One convention for every number the model writes: (x, y) on 0-1000 of the image, x from the left edge, y from the top. No overlay is drawn (it cost pointing accuracy, below). | SDK text |
| Method | Single-image visual servoing: read the target by eye, the gripper with `marker_position`, measure the image scale with one 5 cm move, step, repeat; the camera mount gives the signs (forward is up, robot-left is left, left image half is the left arm's side); align a few cm above the object, then change only z. Two example cells with made-up numbers. | SDK text, `abc_halo/prompts.py` |
| Feedback | A successful motion's warnings (arm blocked by contact, object between the fingers) are repeated as `WARNING: ...`. | `abc_rl/env.py` |
| Imports | The SDK text lists what is not importable (cv2, scipy, skimage, PIL, matplotlib, torch, traceback). | SDK text |
| Rollout contract | Image observations, 7 turns, 1,536 tokens per turn, episodes capped at 15,000 tokens, 3 images per observation (two `show()` + the top view after the cell), images kept for 2 turns, at most 4 per prompt, **T = 0.7**. | `configs/signal-v2-frozen.yaml` |

The trainer scores at the sampling temperature
(`halo/trainers/grpo/environmental/environmental_rules.py`), so T = 0.7 is a
training setting, not only an evaluation one.

## Variants

All rows: Qwen/Qwen3.5-9B (Hub, bf16, vLLM 0.34.0 on one H100), image
observations, groups of 8, the 20 iteration groups (`rows/iter20.jsonl`: 10
per rung, two per family, train split, perturbation `mild`) unless stated.
"Groups with variance" counts groups whose 8 objectives are not all equal,
the share GRPO learns from. Final distance: median distance from the best
grasp point to the rung's target segment at the end of the episode.

| run | rung | valid | passes | non-zero | groups with variance | mean objective | valid-cell rate | row tokens median / max | completion tokens | turns | wall s | final distance cm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v0 | reach_above | 64 | 0/64 | 3 | 2/10 | 0.014 | 0.69 | 17552 / 30126 | 8464 | 9.4 | 212 | - |
| v0 | reach | 58 | 0/58 | 2 | 2/10 | 0.001 | 0.66 | 19052 / 29758 | 9722 | 9.2 | 232 | - |
| v2a | reach_above | 79 | 0/79 | 1 | 1/10 | 0.006 | 0.96 | 8723 / 11671 | 2183 | 5.8 | 63 | - |
| v2a | reach | 79 | 1/79 | 6 | 4/10 | 0.021 | 0.95 | 9049 / 12308 | 2063 | 5.9 | 67 | - |
| v2b | reach_above | 48 | 2/48 | 3 | 3/10 | 0.042 | 0.92 | 10660 / 15905 | 2867 | 7.2 | 91 | - |
| v2b | reach | 42 | 0/42 | 1 | 1/10 | 0.004 | 0.93 | 11634 / 15921 | 3878 | 7.5 | 113 | - |
| v2c | reach_above | 67 | 0/67 | 4 | 4/10 | 0.023 | 0.95 | 10687 / 14715 | 3014 | 7.2 | 83 | 22.8 |
| v2c | reach | 65 | 0/65 | 3 | 2/10 | 0.006 | 0.93 | 10806 / 14564 | 2920 | 7.6 | 78 | 31.3 |
| v2d | reach_above | 51 | 2/51 | 4 | 2/10 | 0.055 | 0.96 | 10679 / 14404 | 2615 | 7.1 | 58 | 22.8 |
| v2d | reach | 47 | 1/47 | 3 | 2/10 | 0.026 | 0.92 | 10628 / 15186 | 2912 | 7.6 | 65 | 23.4 |
| v2e | reach_above | 80 | 1/80 | 7 | 4/10 | 0.050 | 0.94 | 11230 / 15620 | 3608 | 7.5 | 88 | 27.7 |
| v2e | reach | 80 | 1/80 | 6 | 5/10 | 0.030 | 0.93 | 11668 / 16130 | 4095 | 7.7 | 98 | 27.6 |
| v2e7 | reach_above | 80 | 1/80 | 4 | 2/10 | 0.016 | 0.95 | 10186 / 14908 | 2667 | 7.6 | 73 | 24.9 |
| v2e7 | reach | 80 | 1/80 | 7 | 5/10 | 0.029 | 0.93 | 10538 / 14692 | 3116 | 7.7 | 83 | 23.1 |
| v2f | reach_above | 54 | 1/54 | 7 | 5/10 | 0.043 | 0.88 | 10809 / 15324 | 3398 | 7.1 | 94 | 22.8 |
| v2f | reach | 49 | 0/49 | 5 | 3/10 | 0.006 | 0.87 | 11327 / 17196 | 3252 | 7.5 | 94 | 23.4 |
| v2f7 | reach_above | 80 | 5/80 | 14 | 7/10 | 0.081 | 0.91 | 10096 / 18135 | 2780 | 7.0 | 74 | 21.2 |
| v2f7 | reach | 80 | 3/80 | 12 | 4/10 | 0.061 | 0.88 | 10749 / 16613 | 3124 | 7.5 | 79 | 20.4 |
| v2g7 | reach_above | 80 | 2/80 | 13 | 5/10 | 0.057 | 0.93 | 10255 / 15503 | 2816 | 7.4 | 67 | 22.8 |
| v2g7 | reach | 80 | 1/80 | 13 | 5/10 | 0.067 | 0.93 | 10162 / 16573 | 2730 | 7.3 | 67 | 16.9 |
| v2h7 | reach_above | 80 | 1/80 | 9 | 5/10 | 0.041 | 0.88 | 10338 / 14379 | 2776 | 7.3 | 61 | 22.8 |
| v2h7 | reach | 80 | 0/80 | 3 | 3/10 | 0.014 | 0.90 | 10522 / 15086 | 2838 | 7.6 | 65 | 24.3 |

Validation on `rows/val60.jsonl` (60 groups, training perturbation mix) with
the frozen contract; `fz7` aided, `fu7` unaided:

| run | rung | valid | passes | non-zero | groups with variance | mean objective | valid-cell rate | row tokens median / max | completion tokens | turns | wall s | final distance cm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fz7 | reach_above | 240 | 11/240 | 40 | 16/30 | 0.065 | 0.91 | 9369 / 16923 | 2382 | 6.4 | 61 | 24.5 |
| fz7 | reach | 240 | 4/240 | 34 | 18/30 | 0.042 | 0.90 | 9498 / 16058 | 2510 | 6.7 | 62 | 23.1 |
| fu7 | reach_above | 240 | 10/240 | 28 | 15/30 | 0.058 | 0.93 | 9962 / 15563 | 2796 | 6.6 | 56 | 26.3 |
| fu7 | reach | 240 | 1/240 | 14 | 11/30 | 0.014 | 0.93 | 10036 / 15485 | 2794 | 6.8 | 55 | 28.2 |

| Run | What it adds over the previous |
|---|---|
| v0 | Baseline contract: `minimal` profile, 12 turns x 2,048 tokens, 20k episode cap, T = 1.0, two images per observation. |
| v2a | `minimal_v2` draft: auto orientation, `reachable`, robot facts, probe-step-correct method with a three-image probe cell, 0-1000 grid drawn on images, 6 turns x 1,536 tokens, 3 images per observation. |
| v2b | 8 turns, `WARNING` lines, the probe cell spelled out with a worked example. |
| v2c | Grid removed (probe below). |
| v2d | Finger markers. |
| v2e / v2e7 | Method rewritten as single-image servoing with the mount signs; T = 1.0 / 0.7. |
| v2f / v2f7 | `marker_position` reads the gripper; T = 1.0 / 0.7. |
| v2g7 | Arm chosen by image half (x < 500: left arm). Frozen. |
| v2h7 | Every reply starts with a Qwen-native `{"point_2d": [x, y], "label": ...}` line for the target. Worse; dropped. |

v2a-v2e ran on a working copy that changed between runs; each run was stopped
before a sync that would have changed its code, so episodes within a run share
one interface. From v2g7 on, each run used its own snapshot of `packages/`
(`CODE=` in `infra/run_variant.sh`).

## What the trajectories show

At least six full trajectories were read for every variant (`results/<run>/`
keeps the records; the trajectories of v2f7, v2g7 and the validation runs are
in the git-ignored `abc-halo/runs/signal/` on the study host).

- **Orientation refusals are gone; reach errors remain.** In v0 the message
  "reachable but not with the requested orientation" appears 529 times in 84
  trajectories (mostly caught by the model's own `try`, so those cells still
  count as ok), and the model answers with quaternion algebra. In v2f7 and
  v2g7 it appears 0 and 1 times. What remains are targets no orientation
  reaches or that are out of reach (34-63 mentions per run), e.g. the left arm
  sent across to the right side; unreachable cells are 2 % of cells in v0 and
  3-8 % in the v2 runs, because the v2 model commits to more far targets.
- **Blocked imports and numpy vision almost disappeared** once the SDK text
  listed what is missing and told the model to read positions by eye: blocked
  imports in 105 places in the 84 v0 trajectories, 0-12 per v2 run.
  The valid-cell rate rose from 0.66-0.69 (v0) to 0.88-0.96.
- **The grid made it worse.** With the grid (v2a, v2b) the model read
  coordinates off the labels, confidently and wrongly: target readings in turn
  1 were off by a median 124 units (`results/v2a`, `pointing.py`).
- **Without a gripper detector it could not servo.** In v2b-v2e it performed
  the probe moves but re-stated the same gripper coordinates turn after turn
  ("the left gripper's grasp point is at approximately (480, 510)" for five
  consecutive cells of v2e7 while the arm moved 18 cm), then fell back to guessing
  workspace coordinates from the table size.
- **With `marker_position` it servoes as taught.** v2f7,
  `grab_from_clutter.reach_above` seed 2530, success in three cells:

  > cell 1: `g0=(755.0, 666.2), g1=(751.0, 617.6), s=975`
  >
  > "I'll estimate its position as approximately (720, 500) in the image.
  > Actually, looking more carefully at the image, the cyan object is near the
  > right edge and somewhat below the center. Let me estimate it at around
  > (730, 520)."
  >
  > cell 2: `Target: (730, 520), Grasp: (746.7, 614.6) Step: dx=0.097, dy=0.017`
  >
  > cell 3: `Target: (735, 515), Grasp: (716.5, 535.3) Step: dx=0.021, dy=-0.019`

- **What fails now is the target.** The model names the target and steers to
  where it believes it is, but that belief is off by a median 94 units in turn
  1, often a rounded "(500, 450)" or "(500, 500)". In v2f7 and v2g7 the moving
  arm is on the target's side in 76-80 of 80 `reach_above` episodes, height
  is right (within 3 cm of the segment) in about half, and the horizontal
  error is a median 16 cm.
- **Arm choice on `reach`** was wrong in 22/80 v2f7 episodes; the image-half
  rule cut that to 12/80 (v2g7).
- **Asking for Qwen's native point format each turn (v2h7) hurt**: the JSON
  line became a habit with a copied point; reach passes fell to 0/80.
- About a fifth of episodes end with neither arm closer to the target than at
  reset (16-25 % in v2c-v2g7): the model moved the arm on the other side, or
  moved the right arm and ended farther away than the left one started. The
  median final distance then lands on those groups' reset distances (the
  repeated 22.8 cm in the table).

## Pointing

The closed loop needed two readings the base model makes badly: the target
and its own gripper. Both were measured single-turn on training scenes, truth
from the episode's own (perturbed) camera, runner side.

**Target, 40 rung scenes** (`point_probe.py`; within 30 units is about 20 px
on the 640 px side). Asked with the rung instruction:

| Image | T = 0 within 30 | T = 0 median | T = 0.7 within 30 | T = 1.0 within 30 |
|---|---|---|---|---|
| plain | 0.35 (task wording), 0.42 (Qwen point format) | 37-38 | 0.25-0.26 | 0.17-0.22 |
| edge ruler (ticks on the border only) | 0.20 | 47-51 | 0.14 | - |
| 0-1000 grid every 100 units | 0.07-0.10 | 71-78 | - | 0.09 |

Any overlay hurts; the grid costs three quarters of the hits. Sampling
temperature matters about as much: T = 1.0 halves the T = 0 accuracy.

**Own gripper, 30 scenes, the left arm moved to a seeded point 10 cm up**
(`grip_probe.py`):

| Fingers | Question | T = 0 within 60 | T = 0 median | median offset (x, y) |
|---|---|---|---|---|
| unpainted | "the grasp point between the fingertips" | 0.43 | 65 | (-19, -39) |
| painted | "between the tips of the two magenta fingers" | 0.80 | 43 | (-12, -39) |
| painted | "midway between the lowest ends (the tips)" | 0.93 | 38 | (-20, -24) |

Painting helps, but the model points at the middle of the fingers, not their
tips: a consistent offset of about 40 units, 5 cm on the table. Hence the
code helper. `marker_position` (`marker_check.py`, 20 training scenes x 6
readings per preset, each arm at seeded points 6-18 cm up):

| Preset | found | median offset (x, y) | median error | p90 |
|---|---|---|---|---|
| mild | 120/120 | (0.5, 0.7) | 15.8 | 29.0 |
| strong | 120/120 | (-2.1, -0.2) | 18.4 | 38.8 |
| heldout | 120/120 | (6.0, 2.0) | 18.5 | 40.5 |

The mean of the lower half of the marker pixels was chosen on the same
scenes from four candidate shares (lowest 5 %, 20 %, 50 %, all): 50 % is the
one without a vertical offset.

**In the closed loop** the target reading is worse than single-turn: in v2f7
the first coordinates stated for the target were off by a median 94 units
(15 parsable turn-1 readings of 94 episodes; `pointing.py`), often rounded to
the image centre, e.g. (500, 500).

## Dense objective

Rewarding partial progress would give more groups variance, but every
partial credit is a function of the final grasp point, so a policy that never
looks can collect it by parking where targets usually are. `dense_study.py`
sampled 229 `reach_above` and 228 `reach` scenes (train seeds, the core
families, `mild`) and scored candidate objectives analytically for every fixed
pose pair on a 2.5 cm lattice (one point per arm), for the five `BLIND_CELLS`
poses, and for simulated perceiving policies (final point = target segment
midpoint + Gaussian error):

| Objective (reach_above) | best fixed pose pair | best `BLIND_CELLS` | perceiver sigma 3 / 5 / 8 / 12 cm |
|---|---|---|---|
| F0 current: linear to min(d0, 10 cm), squared | 0.133 at (0.40, +-0.30, 0.14) | 0.040 (sweep) | 0.74 / 0.41 / 0.18 / 0.07 |
| F1 linear to min(d0, 10 cm) | 0.179 | 0.070 | 0.83 / 0.54 / 0.25 / 0.11 |
| F2 linear to min(d0, 15 cm) | 0.268 | 0.177 | 0.91 / 0.71 / 0.44 / 0.22 |
| F3 linear to min(d0, 20 cm) | 0.381 | 0.301 | 0.93 / 0.79 / 0.57 / 0.34 |
| F4 fraction of the reset distance closed | 0.558 | 0.507 | 0.96 / 0.86 / 0.70 / 0.51 |
| F5 fraction closed against the best `BLIND_CELLS` pose | 0.275 | 0.020 | 0.85 / 0.61 / 0.36 / 0.19 |
| F6 F5 squared | 0.192 | 0.016 | 0.77 / 0.50 / 0.26 / 0.12 |

`reach` gives the same picture (F0: 0.144 best fixed pair, 0.034 `BLIND_CELLS`;
F5: 0.282 and 0.017). Measuring against the named blind policies (F5, the
formula the task suggested) pushes those to 0.02, but another fixed pair still
collects 0.28, because a finite set of blind references cannot cover every
fixed pose. The current objective is itself farmable to 0.13 by the best fixed
pair, three times what the README's five blind policies show. With the frozen
interface the policy's final grasp point is a median 16 cm from the target,
about where the best fixed pose already scores, so any dense credit would first
teach the parking spot. **Decision: keep the rung objective and `success`
unchanged; no dense term.** What to watch in GRPO (Q17): mean final distance of
episodes whose target is far from (0.40, +-0.30).

## Blind policies

The objective is unchanged, so the blind numbers of the rung README still
hold: five fixed-cell policies over seeds 0-19 of each scene (3,300 rung
scores, `../../README.md` "Rungs") average at most 0.004-0.124 on
`reach_above` and 0.002-0.040 on `reach` per scene, with 6 chance successes in
3,300. On this study's 229 `reach_above` and 228 `reach` training scenes,
scored analytically (`dense_study.py`, contacts ignored, which can only raise
a blind score):

| Blind pose | reach_above mean | reach mean |
|---|---|---|
| no-op (home) | 0 by construction (the falloff radius is the reset distance) | 0 |
| best of `BLIND_CELLS` | 0.040 (sweep end pose) | 0.034 (sweep) |
| best fixed pose pair on a 2.5 cm lattice | 0.133, at (0.40, +-0.30, 0.14) | 0.144, at (0.40, +-0.325, 0.04) |

The base policy under the frozen interface averages 0.058 (unaided) and 0.065
(aided) on the validation `reach_above` groups; a policy that learned only the best fixed pair would average 0.13-0.14
and pass about as often as by chance. GRPO's first gradient could therefore be
the parking spot; watch the final distance on targets far from (0.40, +-0.30).

## Episode economics

Frozen contract, validation runs (960 episodes), one H100 serving the model
(vLLM 0.34.0 at 0.85) and the simulators on the same VM (26 vCPU, EGL,
`render_lite`):

| | fz7 aided | fu7 unaided | baseline contract (v0) |
|---|---|---|---|
| row tokens (last prompt + last completion), median / p95 / max | 9.4k / 12.5k / 16.9k | 10.0k / 12.4k / 15.6k | 17.6k / - / 30.1k |
| rows above 15,000 tokens | 3 of 480 | 2 of 480 | - |
| completion tokens per episode, median | 2.4-2.5k | 2.8k | 8.5-9.7k |
| turns per episode, mean | 6.4-6.7 | 6.6-6.8 | 9.2-9.4 |
| episode wall time, median | 61 s | 55 s | 212-232 s |
| simulator CPU per episode, median | 3.5 s | 3.7 s | - |

`rollout_max_episode_tokens: 15000` did not bound every row: 5 of 960 rows
ended between 15.0k and 16.9k tokens, which Q11 puts at the trainer's limit
on one H100. Measured throughput: fu7 ran 480 episodes in 950 s alone on the
VM (32 concurrent, ~30 episodes per minute); fz7 took 1,767 s while sharing
the server with another run. Each episode carries 3-4 images of ~300 tokens.

## What still fails

- **Reading the target.** The final grasp point is a median 20-23 cm
  (horizontal) from the target in validation; 11-13 of 240 `reach_above`
  episodes end within 3 cm. In closed loop the model's first statement of the
  target is off by a median 94 units (v2f7), often a rounded guess near the
  image centre, against 37-38 single-turn at T = 0. This is the skill the GRPO
  stage has to teach; the interface no longer stands in its way.
- **Reading its own gripper, unaided.** Single-turn, the unpainted grasp point
  is within 60 units 43 % of the time (median 65-67, biased about 40 units up
  the fingers). In closed loop it is worse: the coordinates the unaided model
  writes for its grasp point are a median 154 units from the true projection
  (fu7, 723 readings) and 148 (v2e7, 637). This parse is heuristic: a sentence
  naming the gripper with an (x, y) pair, scored against the tool position the
  previous feedback reported, and it includes stale restatements; on the
  aided run v2g7 it gives 49 although `marker_position` itself is within 16-19,
  so read these as an upper bound. The aid closes this gap and is worth most
  on `reach` (1 vs 4 passes, 14 vs 34 non-zero).
- **Height on `reach`.** Median vertical miss is 6.5 cm (aided) and 8.3 cm
  (unaided) above the segment: the model hovers instead of descending to the
  object's upper half.
- **Arm choice.** The moving arm is on the target's side in 213-224 of 240
  episodes; about a fifth of episodes end with neither arm closer than at
  reset.
- **Families.** Non-zero episodes out of 96 per family (both rungs), aided /
  unaided: handover 27 / 13, put_relative 21 / 11, bottles 11 / 4,
  grab_from_clutter 10 / 9, spell 5 / 5. Single-object `handover` is easiest;
  `spell` (26 letter blocks) gives the least signal in both profiles.
- **Temperature.** At T = 1.0 the same groups give reach_above 3/69 and
  6/30 groups, reach 0/57 and 3/30 (fz1, stopped early): train at 0.7.

## For the GRPO stage

- Contract: `configs/signal-v2-frozen.yaml` (rollout keys) and
  `abc-halo/configs/grpo-abc-9b-rungs-v2.yaml` (the first-stage config;
  LoRA r 32, groups of 8, 2 groups per step, `drop_degenerate_groups`, 150
  steps, learning rate unvalidated).
- Rows: `scripts/make_dataset.py --rung-mix reach_above=0.6,reach=0.4
  --sdk-profile-mix minimal_v2=0.5,minimal_v2_unaided=0.5 --screen`; eval and
  held-out rows are unaided by default and the held-out split refuses an
  aided profile. Anneal the aided share to 0 in later stages; report only
  unaided numbers.
- `touch` and `grasp_lift` stay out of the first stage: the baseline measured
  1/79 and 0/80 and nothing here changes grasping.
- Expect about half the groups to carry gradient at first, mostly from partial
  credit. Watch the final distance on targets far from (0.40, +-0.30) for the
  parking-spot prior (Blind policies).

## Reproduce

The validation table, both profiles, one command on a one-GPU VM from the
pipeline's launch files (`abc-halo/infra/sky/gpu.sky.yaml`):

```bash
sky launch -c abc-gpu abc-halo/infra/sky/gpu.sky.yaml --infra gcp -y --gpus H100:1 --env TARGET=setup
ssh abc-gpu 'cd sky_workdir && REVISION=c202236235762e1c871ad0ccb60c8ee5ba337b9a \
    bash abc-halo/infra/sky/serve_vllm.sh Qwen/Qwen3.5-9B && \
    bash abc-halo/baseline-sample/signal/infra/validate.sh ~/signal-val'    # ~30-50 min, ~$3
sky down abc-gpu -y
```

Expect `~/signal-val/{rows.jsonl, aided/, unaided/, summary.md, pins.json}`;
`rows.jsonl` is byte-identical to `rows/val60.jsonl` with the defaults
(generator seed 202). A rerun skips finished profiles. The study's other
measurements, from `abc-halo/` on the same VM:

```bash
bash baseline-sample/signal/infra/run_variant.sh v2g7 baseline-sample/signal/configs/signal-v2-t07.yaml \
    baseline-sample/signal/rows/iter20.jsonl                                    # one variant, ~12 min
python baseline-sample/signal/summarize.py ~/runs/v2g7                          # its table rows
python baseline-sample/signal/dense_study.py sample --per-task 45 --out ~/runs/dense/scenes.jsonl   # ~5 min
python baseline-sample/signal/dense_study.py score --scenes ~/runs/dense/scenes.jsonl
python baseline-sample/signal/point_probe.py --rows baseline-sample/signal/rows/train-g101.jsonl --out ~/runs/probe.jsonl
python baseline-sample/signal/grip_probe.py --rows baseline-sample/signal/rows/train-g101.jsonl --out ~/runs/grip.jsonl
python baseline-sample/signal/marker_check.py --rows baseline-sample/signal/rows/train-g101.jsonl
python baseline-sample/signal/pointing.py ~/runs/v2g7 --out ~/runs/v2g7/pointing.json
python baseline-sample/signal/grip_pointing.py ~/signal-val/unaided --rows ~/signal-val/rows.jsonl --out ~/grip.json
```

The iteration variants v2a-v2f ran on intermediate states of the interface;
only v2f7 onwards (`CODE=` snapshots) and the validation runs use committed
code. They are kept as records, not as reproducible targets.

## Seeds and data hygiene

Every scene in this study comes from the dataset generator's train split
(seeds 0-9,999): `rows/train-g101.jsonl` (generator seed 101, `mild`) for
iteration and the probes, `rows/train-g202.jsonl` (generator seed 202, the
train perturbation mix none 0.2 / mild 0.4 / strong 0.4) for the final
validation, and seeds drawn with `random.Random(7)` from 0-9,999 for the
dense study. Nothing from the eval split (10,000-19,999), the held-out suite
(20,000+, held-out families, `rollouts/rows/heldout56.jsonl`) or the
`heldout` perturbation band was run or read, except `marker_check.py`'s
`heldout` preset row, which applies the band to training seeds to check the
detector under strong camera and lighting changes. No observation carries
simulator state or calibration: the tests in
`packages/abc-harness/tests/test_profile_v2.py` and
`packages/abc-rl/tests/test_env_v2.py` check the namespace, the `look`
payload, the observation metadata and the SDK text.

## Cost

One SkyPilot spot VM `abc-signal` on GCP (a3-highgpu-1g: 1x H100 80 GB,
26 vCPU, 234 GB RAM, europe-west2). SkyPilot's cost report (estimate at
$3.22/h): a first launch preempted after 6 min, $0.32; the second, 2 h 03 min,
$6.62; **$6.94 in all**. The VM is down. No paid model
APIs were used. The model, the simulators and every probe ran on that VM;
this host ran one simulator at a time for the reach map and the geometry
checks.

## Layout

| Path | What it holds |
|---|---|
| `configs/signal-v2-frozen.yaml` | the frozen rollout contract (T = 0.7); `-t1` the same at T = 1.0; `signal-v2.yaml`, `signal-v2-t07.yaml` the iteration contracts |
| `rows/` | `train-g101.jsonl`, `iter20.jsonl` (iteration), `train-g202.jsonl`, `val60.jsonl` (validation) |
| `results/<run>/` | `episodes.jsonl`, `contract.yaml`, `run.json` per variant (`fz7`, `fu7`: validation, `fz1` T = 1.0 reference; these three slimmed to what `summarize.py` reads, the full records are in `abc-halo/runs/signal/`); trajectories are not in git (repository size limit); the `fz7`, `fu7`, `v2f7`, `v2g7` ones are in the git-ignored `abc-halo/runs/signal/` on the study host |
| `results/probes/` | pointing probes, gripper probes, `marker_check.log`, dense-study scenes |
| `summarize.py` | the variants table |
| `point_probe.py`, `grip_probe.py`, `marker_check.py`, `pointing.py` | the pointing measurements |
| `dense_study.py` | the dense-objective study |
| `infra/` | `validate.sh` (the validation stage), `run_variant.sh` (one variant) |
| `pick_rows.py` | the balanced validation subset of a rows file |
| `grip_pointing.py` | closed-loop gripper readings versus truth |
