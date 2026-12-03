# Estimated depth: model choice, accuracy in our scenes, and the rung test

The `minimal_depth` SDK profile gives a cell `robot.look(camera, depth=True).depth`,
a depth map that stands for what a monocular depth model would give on a real robot:
metres, an estimate, no camera intrinsics or pose. Its source is one of `sim` (the
simulator's depth buffer), `sim_noisy` (that buffer degraded to look like the
estimator's output) or `estimated` (the model run on the RGB image). This folder holds
the measurements that chose the model, fitted `sim_noisy`, and tested whether depth
helps the scripted reach references.

Contents: Files · Model choice · Accuracy · What the estimates look like ·
The sim_noisy model · Cost · Rung references with and without depth · Runtime on
the Halo image · Limitations

## Files

| Path | What it holds |
| --- | --- |
| `capture.py` | renders the study set: RGB, simulator depth and a region label image (table, task objects, grippers, arms) per camera and frame |
| `evaluate.py` | runs estimators on the RGB frames and scores them against the simulator depth; one row per frame |
| `summarize.py` | aggregates frame rows into the tables below (`results/accuracy.json`) |
| `fit_noise.py` | fits the `sim_noisy` model (`results/noise_fit.json`) |
| `bench_latency.py` | latency and memory per device, threads and batch; torch and transformers only |
| `run_rungs.sh` | the reference rung policies under `minimal` and `minimal_depth:<source>`, same seeds |
| `results/` | `frames_<estimator>.jsonl` (621 rows each), `accuracy.json`, `noise_fit.json`, `rungs.jsonl` |
| `images/` | RGB, simulator depth, estimate (and error) panels at half size |

```bash
cd abc-halo
export MUJOCO_GL=egl ABC_ROOT=<abc checkout>
uv run python baseline-sample/depth/capture.py --out ~/depth-study/scenes --seeds 0-3        # 69 episodes, ~3 min, 0.7 GB
.venv-halo/bin/python baseline-sample/depth/evaluate.py --scenes ~/depth-study/scenes \
    --out ~/depth-study/results --threads 8 --save-pred                                    # ~6 min per estimator
uv run python baseline-sample/depth/summarize.py --frames ~/depth-study/results --out results/accuracy.json
uv run python baseline-sample/depth/fit_noise.py --scenes ~/depth-study/scenes --out results/noise_fit.json
```

The ground-truth depth is used here for measurement only; no profile hands it to a
policy as calibrated data.

## Model choice

Depth Anything V2 Metric-Indoor Small
(`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` at `8078d68a`): 24.8M
parameters, 99 MB, ungated, Apache-2.0 (the upstream README licenses the V2 Small
model and its fine-tunes under Apache-2.0; the Hub card names no licence), loads with
the image's transformers 5.24.1, metric output.

| Candidate | Licence | Weights | In the image's libraries | Outcome |
| --- | --- | --- | --- | --- |
| DA-V2 Metric-Indoor Small | Apache-2.0 | 99 MB | yes | chosen: metres, top camera AbsRel 0.13 after scale and shift |
| DA-V2 Small (relative) | Apache-2.0 | 99 MB | yes | measured: top camera 0.12 after its affine fit, but inverse depth with no scale, and the inverse-depth fit is ill-conditioned on the wrist cameras (AbsRel 3-27) |
| DA3-Small | Apache-2.0 | 137 MB | no: its package pins numpy<2 and needs xformers and open3d | not run |
| Depth Pro | Apple research licence | 1.9 GB | yes | not run: size, licence |
| ZoeDepth NYU-KITTI | MIT | 1.4 GB | yes | not run: size |
| UniDepth V2 ViT-S, Metric3D | non-commercial or none stated | 0.3-8 GB | no | not run |
| MoGe-2 ViT-S | MIT | 141 MB | no (own package) | not run |

## Accuracy

Study set: 6 core scenes (handover, bottle_placement, bottle_throw, grab_from_clutter,
put_relative, spell_cat) x `none`/`mild`/`strong` x seeds 0-3, 69 episodes (handover
seed 1 loses its object at reset), 3 frames each (reset, both arms hovering at 18 cm,
both at 9 cm) x 3 cameras = 621 frames at 640x480. Pixels with ground truth between
2 cm and 2 m count. AbsRel is mean |d - d*| / d*; delta1 the share within a factor
1.25. `raw` is the output as it is; `scale` and `scale+shift` after the per-frame
least-squares fit; region columns are AbsRel on that region's pixels under the
frame's scale+shift fit (shape error, not scale error). `scale` column: the fitted
factor that maps the estimate onto the truth.

| Camera / preset | raw AbsRel | raw d1 | scale AbsRel | scale+shift AbsRel | scale+shift d1 | table | objects | grippers | scale median [p10, p90] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top / none | 1.869 | 0.017 | 0.182 | 0.130 | 0.842 | 0.058 | 0.096 | 0.073 | 0.36 [0.25, 0.46] |
| top / mild | 1.822 | 0.021 | 0.152 | 0.125 | 0.838 | 0.048 | 0.079 | 0.132 | 0.36 [0.27, 0.47] |
| top / strong | 1.738 | 0.025 | 0.148 | 0.133 | 0.836 | 0.056 | 0.088 | 0.135 | 0.38 [0.28, 0.48] |
| left wrist / none | 6.629 | 0.001 | 0.255 | 0.267 | 0.660 | 0.142 | 0.361 | 0.593 | 0.14 [0.08, 0.30] |
| left wrist / mild | 5.602 | 0.001 | 0.305 | 0.284 | 0.615 | 0.157 | 0.355 | 0.634 | 0.18 [0.11, 0.29] |
| left wrist / strong | 5.501 | 0.001 | 0.319 | 0.278 | 0.632 | 0.151 | 0.263 | 0.679 | 0.21 [0.11, 0.27] |
| right wrist / none | 6.659 | 0.001 | 0.245 | 0.245 | 0.633 | 0.155 | 0.258 | 0.573 | 0.14 [0.07, 0.33] |
| right wrist / mild | 5.601 | 0.000 | 0.279 | 0.252 | 0.623 | 0.160 | 0.252 | 0.598 | 0.19 [0.09, 0.33] |
| right wrist / strong | 5.511 | 0.002 | 0.298 | 0.258 | 0.628 | 0.160 | 0.265 | 0.596 | 0.19 [0.11, 0.30] |

How to read it:

- The raw metric output is unusable as metres: the top view (truth 0.5-1.7 m) comes
  out about 2.8 times too far, the wrist views (0.05-1 m) 5 to 7 times. The model was
  fine-tuned on Hypersim rooms; nothing in our renders tells it the scale.
- After a per-frame scale and shift the top camera is usable for shape: the table
  plane is within 5-6 %, task objects within 8-10 %. At 1 m, 5 % is 5 cm, the height
  of a lying bottle, so heights still need a reference such as the table plane.
- The wrist cameras are poor even after alignment: grippers 0.57-0.68 (the fingers
  fill the near field and are smeared into the table), objects 0.26-0.36.
- Perturbations barely matter. Top-camera scale+shift AbsRel is 0.130 / 0.125 /
  0.133 under `none` / `mild` / `strong`; colour, lighting, image noise and JPEG do not
  move the estimate more than the scene does.
- The scale drifts within an episode. Over the three frames of one episode and
  camera, the max/min ratio of the fitted scale has median 1.28 (p90 1.49-1.55, max
  2.5) on the top camera and 2.05-2.42 (max 5.1) on the wrists. Moving the arms is
  enough: they fill more of the image and the model re-scales the whole frame. A
  scale fitted once per episode does not hold.

Per task, top camera, scale+shift AbsRel (objects): bottle_placement 0.141 (0.096),
bottle_throw 0.133 (0.145), grab_from_clutter 0.138 (0.085), handover 0.127 (0.063),
put_relative 0.120 (0.068), spell_cat 0.117 (0.059). bottle_throw's lying bottles
are the weakest objects.

## What the estimates look like

Panels are RGB, simulator depth, estimate (each scaled to its own 2-98 % range), and
for two of them the error after scale+shift (red: over 25 %).

- `images/grab_from_clutter_mild_s0_top.png`, `images/spell_cat_strong_s0_top.png`:
  every clutter object and letter block is a distinct blob at the right place; their
  outlines are good. The table has a non-linear front-to-back gradient that saturates
  toward the back wall, and the floor seen under the near table edge is put at table
  depth.
- `images/bottle_placement_strong_s0_top_error.png`: the arms are the largest error.
  The estimate is much flatter than the scene (on the top camera, over whole frames,
  depth differences around the image median come out at about a third of their true
  size), so after the global fit the arms are red. The bin's inside
  and the bottles keep their shape.
- `images/handover_none_s0_left_wrist_error.png`,
  `images/put_relative_none_s0_right_wrist.png`: on the untextured grey table the
  wrist view has no depth cue and the estimate is a nearly constant far plane; the
  arm's shadow on the table becomes a raised shape; the object in front of the
  fingers is segmented cleanly but stands out much more than it should.

## The sim_noisy model

`abc_rl.depth.sources.NoiseModel`, applied to the simulator depth `d` of one image:

1. thin structures: a grey closing over `thin_px` pixels replaces near structures
   narrower than that by what is behind them; an optional Gaussian blur of
   `edge_blur_px`;
2. local contrast: `d = low + local_gain * (d - low)`, `low` a 20 px Gaussian low-pass:
   objects stand out of the surface around them more than they should;
3. warp: `d *= 1 + w`, `w` bicubic from a 4 x 3 grid of normal draws (`warp_std`);
4. level and relief: with `m` the image median, `d = level * (m + relief * (d - m))`,
   `log level` = an episode term (drawn once per episode and camera) + an image term,
   `log relief` normal per image;
5. noise: multiplicative Gaussian noise blurred over 2 px.

Draws are seeded by `(task, seed)` and per camera, so the k-th depth image of a camera
in an episode is the same on replay, and the members of a GRPO group (one row, one
seed) see the same degradation.

`fit_noise.py` measures level on whole frames and relief and warp on the table and
object pixels (estimate against truth), taking medians and 5-95 % spreads per camera
kind. It then picks `thin_px`, `local_gain` and `noise_std` on a 24-point grid to
match (a) the estimator's region errors under scale+shift alignment and (b) two
numbers a height-reading policy depends on, measured on the top camera with its true
calibration: the median table residual after the affine fit onto the table plane,
and the bias of objects' 90th-percentile height after that fit. Fitted values
(`results/noise_fit.json`):

| Term | top camera | wrist cameras |
| --- | --- | --- |
| level (median) | 2.80 (too far) | 6.18 |
| log level spread, episode / image | 0.161 / 0.153 | 0.177 / 0.554 |
| relief on the table area (median) | 0.67 | 0.65 |
| log relief spread | 0.789 | 0.66 |
| local gain, warp std, thin structures, noise | 4.0, 0.054, off, 0.03 | same |

| Source | top table | top objects | top grippers | wrist table | wrist objects | wrist grippers | table residual after plane fit | object height bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| estimated | 0.054 | 0.088 | 0.113 | 0.154 | 0.293 | 0.612 | 2.5 cm | +7.5 cm |
| sim_noisy | 0.063 | 0.076 | 0.113 | 0.137 | 0.303 | 1.252 | 3.9 cm | +1.9 cm |
| sim | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 cm | 0.0 cm |

Region columns are AbsRel after scale+shift (all 621 frames); the last two are top
camera, 201 frames with a visible object. `sim_noisy` matches the estimator's region
errors on the top camera and on wrist tables and objects, is twice as bad on wrist
grippers, and leaves a 1.4 cm larger table residual. It does not reproduce the
estimator's height overshoot: after the plane fit the estimator puts object tops
6-11 cm too high on handover, clutter, put_relative and spell (bottles -1 cm), while
the median of an object's heights is right (+0.6 cm). No setting tried reached
more than +2 cm (local gain up to 4 with a 20 px low-pass, up to 5 with 40 and 80 px). The structured errors in the
panels (shadows turned into relief, far-wall saturation, the floor at table depth)
are not modelled either.

A first fit measured relief and warp over whole frames, where the arms and walls
dominate; it gave relief 0.33 and a 15 % warp, and its degraded depth showed objects
3.7 cm too low after the plane fit, the opposite of the estimator.

## Cost

`bench_latency.py` on the development host (AMD Ryzen 9 6900HX, 8 cores / 16
threads, CPU torch 2.11), 640x480 input, 518 px short side inside the model, median
of 6 timed calls:

| Threads | batch 1, s per frame | batch 4, s per frame |
| --- | --- | --- |
| 1 | 1.71 | 1.85 |
| 4 | 0.64 | 0.70 |
| 8 | 0.35 | 0.44 |
| 16 | 0.44 | 0.50 |

Memory: importing torch and transformers takes a Python process from 32 MB to
474 MB RSS, loading the model to 577 MB; peak RSS is 0.9 GB at batch 1 and 1.6-1.9
GB at batch 4. The first load from a warm cache takes 0.15-1.8 s. GPU latency has not
been measured (no GPU on this host; the command for the pilot VM is on the Board).

`sim` and `sim_noisy` cost one simulator depth render per look (RGB-D against RGB is
+25-60 ms per top frame on the CPU box, `docs/abc_perf.md`) and, for `sim_noisy`, the
degradation (scipy filters on one 480x640 array) and no extra memory. Inside the rung
episodes one `estimated` look on 4 threads added 0.6 s to a median episode of 10.6 s.

Deployment: on CPU, batching does not lower the cost per frame (it raises it), so a
shared estimator service for many actors would save memory (one 0.6-0.9 GB model
instead of one per actor) but not compute. The estimator therefore runs in process,
one model per actor process, shared by the episodes of that process
(`abc_rl.depth.estimator.load_estimator`). A shared service would pay off on a GPU
(batched requests from the actors of a node); it is not implemented.

## Rung references with and without depth

`ReferencePolicy(profile="minimal_depth")` is the `minimal` reference (fingertip
probes, a fitted pinhole camera, colour segmentation, one look-again correction) with
one change: it takes the empty-table photo with `depth=True`, fits an affine map from
the depth map to the distance the fitted camera predicts for the table plane (trimmed
least squares on table-area pixels), deprojects every pixel with the mapped depth, and
counts a pixel as object when it stands more than max(1.5 cm, 3 x the fit's median
table residual) above the plane or differs in colour. An object's centre is the median
of its upper-half points and its height the 90th percentile of its heights; the goal
uses that height instead of the 5.5 cm assumption. Same calibration, budget and
turns: 5 turns, 17.5k physics steps (median), against 4 turns for `minimal`.

`run_rungs.sh`, scenes and seeds 0-11 of the curriculum study, under `mild` and
`strong`, rendered with llvmpipe (`MESA_LOADER_DRIVER_OVERRIDE=llvmpipe`: this host's
GPU EGL driver gives slightly different pixels on repeated renders of one state,
which the probe difference images are sensitive to). Counts are over the seeds a
script can ground, the same in every condition (`results/rungs.jsonl`, 800 episodes):

`reach_above`

| Condition | Preset | bottle_throw | handover | grab_from_clutter | put_relative | spell_cat | all | mean objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| minimal | mild | 5/10 | 0/4 | 0/2 | 1/4 | 1/1 | 7/21 | 0.491 |
| minimal_depth, sim | mild | 5/10 | 0/4 | 1/2 | 3/4 | 1/1 | 10/21 | 0.548 |
| minimal_depth, sim_noisy | mild | 2/10 | 0/4 | 0/2 | 0/4 | 0/1 | 2/21 | 0.217 |
| minimal_depth, estimated | mild | 2/10 | 0/4 | 0/2 | 0/4 | 1/1 | 3/21 | 0.233 |
| minimal | strong | 3/10 | 0/4 | 0/2 | 1/4 | 1/1 | 5/21 | 0.425 |
| minimal_depth, sim | strong | 2/10 | 0/4 | 1/2 | 2/4 | 1/1 | 6/21 | 0.395 |
| minimal_depth, sim_noisy | strong | 2/10 | 0/4 | 0/2 | 0/4 | 0/1 | 2/21 | 0.180 |
| minimal_depth, estimated | strong | 0/10 | 0/4 | 0/2 | 0/4 | 0/1 | 0/21 | 0.072 |

`reach`

| Condition | Preset | bottle_throw | handover | grab_from_clutter | put_relative | spell_cat | all | mean objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| minimal | mild | 3/10 | 0/4 | 0/3 | 3/5 | 0/1 | 6/23 | 0.423 |
| minimal_depth, sim | mild | 4/10 | 1/4 | 2/3 | 2/5 | 0/1 | 9/23 | 0.588 |
| minimal_depth, sim_noisy | mild | 1/10 | 1/4 | 0/3 | 1/5 | 1/1 | 4/23 | 0.360 |
| minimal_depth, estimated | mild | 0/10 | 0/4 | 0/3 | 1/5 | 0/1 | 1/23 | 0.080 |
| minimal | strong | 0/10 | 0/4 | 1/3 | 2/5 | 0/1 | 3/23 | 0.217 |
| minimal_depth, sim | strong | 3/10 | 0/4 | 1/3 | 2/5 | 0/1 | 6/23 | 0.408 |
| minimal_depth, sim_noisy | strong | 1/10 | 0/4 | 0/3 | 0/5 | 0/1 | 1/23 | 0.180 |
| minimal_depth, estimated | strong | 2/10 | 0/4 | 0/3 | 1/5 | 0/1 | 3/23 | 0.168 |

Both rungs and presets together (88 episodes each): `minimal` 21/88, `sim` 31/88,
`sim_noisy` 9/88, `estimated` 7/88. Paired against `minimal` on the same seed, `sim`
solves 15 seeds `minimal` misses and misses 5 it solves; `sim_noisy` 6 and 18;
`estimated` 4 and 18. `grasp_lift` is not covered: the RGB-only reference has no grasp
(`full` only), so there is no without-depth baseline for it.

What the numbers support:

- Exact depth helps this policy: +10 of 88 (gains on bottle_throw 7, clutter 4,
  put_relative 3, handover 1; losses on bottle_throw 4, put_relative 1).
- Estimated depth makes it worse than no depth (7/88 against 21/88). The offline
  measurement with the true camera points at the cause: the estimate's table-plane
  residual is 2.5 cm (so the raised-pixel threshold rises to about 7.5 cm), and object
  tops come out 6-11 cm too high on four of the five scenes, which would put the goals
  above the 5-10 cm `reach_above` band and the pre-grasp segment of `reach`. The
  episodes' own height estimates were not recorded, so this is the likely cause, not
  a measured one.
- `sim_noisy` lands near `estimated` (9/88 against 7/88), `sim` does not (31/88): on
  this policy the degraded source predicts the estimator's outcome and the exact
  buffer overstates it by 24 successes. Per seed, `sim_noisy` and `estimated` agree on
  78 of 88 episodes (`sim` and `estimated` on 62, `minimal` and `estimated` on 66), but
  both succeed together on only 3: most of the agreement is shared failure, and their
  few successes fall on different seeds.
- So: train on `sim_noisy` (or mix it with `estimated`), never only on `sim`, and
  evaluate on `estimated`. This is one scripted policy on 88 episodes per condition;
  a trained model may learn to use relative depth (what stands out of the table, not
  how far) and fare differently, which only a model run can show.

## Runtime on the Halo image

The judged evaluation installs nothing. What `estimated` needs there:

- libraries: torch 2.11, torchvision 0.26 and transformers 5.24.1, all in the image
  (`halo-private/uv.lock`); no install;
- weights: `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` at revision
  `8078d68a9c75a972131914f6afd0c1723be0da7f`, 99 MB of safetensors plus configs, public
  and ungated, downloaded from the Hugging Face Hub on the first `estimated` episode of
  a process into the usual HF cache; `HF_HUB_OFFLINE=1` runs from a warm cache;
- nothing for `sim` and `sim_noisy` (numpy and scipy, already required).

Prefetching the weights before actors start avoids a burst of concurrent first
downloads; the command is on the Board for the owner of `install_runtime.sh`.

## Limitations

- One estimator family was measured on our scenes (two checkpoints); DA3 and MoGe
  were ruled out on dependencies, not on accuracy.
- The study set is 69 episodes at seeds 0-3, the rung test 88 episodes per condition;
  per-scene counts are small (1-10 seeds) and differences of 1-2 successes are noise.
- The `minimal_depth` reference was designed before its rung runs; one bug in its
  table fit (objects and arms pulled the fit) was found offline on the study frames and
  fixed before the reported runs, and the raised-pixel threshold was made relative to
  the fit's own residual at the same time. Nothing else was tuned to the results.
- `sim_noisy` matches the estimator's error statistics, not its structured errors
  (shadow relief, height overshoot, far-wall saturation); its seeds are per (task,
  seed) and camera, so it is not a per-pixel model of any image.
- Latency on a GPU and on the 32-vCPU training node is not measured here.
