# Close-range readings: why the correction loop is blind, and what makes it see

The question (Q20 in the project's experiment ledger): the warm-started policy (Qwen3.5-9B + LoRA, warmstart arm
(b), SFT on teacher-v3's true readings) reads absolute positions in the top image well at turn 1, but at check turns
its stated gripper-to-target offset carries no information about the true offset (warmstart: rank correlation 0.04
in cm). Why, and what is the cheapest change that makes close-range readings real? Four hypotheses were tested: H1
resolution floor, H2 stale context, H3 an ill-posed question (relative reading, occlusion), H4 a learned prior.

## Answer

**The check-turn offset is not read from the current image; it is a prior over the teacher's numbers.** Replace
the check image with the previous turn's or another scene's and arm (b)'s stated offset moves by a median 16 grid
units while the gripper itself moved 110; it points the right way as often (0.65) as with the right image (0.66),
and lands nearer the other scene's truth in 48 % of cases. Its magnitude is a constant (median 36-41 units at every
true distance from 0 to 500). Stated x copies the previous stated x (R² 0.79, coefficient on the truth 0.009).

**Resolution is not the limit (H1 refuted).** Four times the pixels, crops around the gripper (with real 2x
detail or zoom only), the wrist camera and top + wrist leave the offset's distance rank at or below 0.22 for every
adapter; stated crops and the wrist camera are worse than the plain 640x480 view.

**Two absolute readings subtracted are better than a stated offset, but only where the absolutes are good.** In
arm (b)'s own episodes, the offset implied by its turn-1 target reading and its turn-2 gripper reading ranks with
the true offset at 0.75 (direction 0.91, error 19 units, n = 652), against 0.09 / 0.67 / 40 for the stated check
offsets. At the probe's hover states its grasp-point reading misses by 54-71 units at any distance and height (it
marks the gripper body, not the point between the fingertips that a top-down gripper hides), and its target
reading degrades near the gripper (13-15 units more than 10 cm away, 65 within 2 cm); there a subtraction is no
better than the stated offset (same replies: direction 0.73 vs 0.72, error 74 vs 71). The teacher never trained
the gripper's absolute position at check states: in teacher-v3's true unaided rows all 782 check replies state an
offset and none a gripper position.

**Supervising the absolutes fixes them; supervising the offset does not.** Arm (c), which adds 3,616 of
teacher-v3's single-turn perception rows to arm (b)'s data, reads the grasp point at the probe states to 21-23
units (arm b: 54-59), and the target minus grasp-point answers then rank with the true offset at 0.75 (direction
0.83, error 25; arm b 0.21 / 0.62 / 74). Its stated check-cell offset is as blind as arm (b)'s (rank 0.01, moves
18 units on an image swap while its grasp-point answer moves 98), and its single-turn offset answer reaches only
0.25 although 661 of those perception rows asked exactly that question.

**The smallest change**: check turns that re-read both absolutes in the current image and subtract in code (the
teacher's `--explicit-check-readings`, teacher-v4's check format), with grasp-point and target perception rows (not
offset rows) beside the episodes. End to end, the check format alone, with arm (b)'s recipe, data draw and eval,
raises the unaided pass rate on the fixed reach rows from 0.316 to **0.381** (paired +0.065 [+0.010, +0.117]; reach
+0.080 [+0.015, +0.150], reach_above +0.050 [-0.033, +0.138]). Its check-turn readings improve (rank of the implied
offset 0.21 vs 0.09, error 33 vs 40 units) but are not solved: when the previous move missed by more than 100
units (21 % of checks) the target is read next to the gripper (error 213), as in every teacher check turn it was
trained on. Cost: no new image tokens; the check reply states two coordinate pairs instead of one.

No new primitive is needed: no crop or zoom argument on `look()`, no wrist view at check turns (both measured
useless without training), no inference-time history redaction (no effect).

## Hypotheses: what the data supports and refutes

| | prediction | measured | verdict |
|---|---|---|---|
| H1 resolution floor | offset accuracy rises with pixels on the target | 1280x960 (1,200 tokens): distance rank 0.12 vs 0.09, direction 0.71 vs 0.67, error 56 vs 62; crops 0.11-0.22; wrist 0.00 | refuted |
| H2 stale context | answers follow earlier numbers, not the image | swap test: answer moves 16 while the gripper moved 110; stated dx on previous stated dx R² 0.79; target answers in history copy the history's reading (error 1.0 vs 18-42 single turn); inference-time redaction: no change (0.64 vs 0.66) | supported (copying); redaction at inference refuted as a fix |
| H3 ill-posed / occlusion | subtracting two absolutes beats a stated offset; the gripper hides the target | turn 2 in episodes: subtraction 0.75 rank vs 0.09; same reply at probe states: equal; target silhouette under half visible within 5 cm in 60 % of states at 2.5 cm hover, 10 % at 10 cm | supported where absolutes are good; occlusion real below 5 cm hover |
| H4 prior | calibrated on average, uninformative per sample; perception rows with wide-range offsets fix it | estimate magnitude flat (32-41 units) at every true distance for (b), (c), (d); direction 0.65 with the wrong image; teacher-v3's marginal (-2, 22) as a constant scores 0.55 direction. Arm (c) (perception rows, 661 of them offset questions): stated check offset rank 0.01, single-turn offset 0.25, but subtracted absolutes 0.75 | prior supported; the proposed fix refuted (offset rows do not make the offset real; absolute rows do) |

## Method

### Check turns of logged rollouts, in image units (`checkturns.py`, CPU)

For every eval episode the scene is rebuilt from (task, seed, `mild`) and its top camera read runner side; the
rebuilt camera reproduces warmstart's probe truth exactly (spell.reach_above-13072: target (407.7, 529.5)). For
every assistant turn after the first, the image it read is the top view at the end of the previous user message,
taken at the acting arm's stated tool position. Truth on the 0-1000 grid as teacher-v3 defines it
(`abc_rl.teacher.truth`): target box-top centre and grasp point, offset = target minus gripper. Stated offsets are
the `rel = (dx, dy)` of the check cells; absolute readings are the sighting assignments (`pix[k] = (u, v)` and the
teacher's other names) and the target assignments. The eval rows are warmstart's fixed reach rows (eval split,
generator seed 1602, 100 rows x 8 samples, unaided); nothing here is tuned on them.

### The probe (`states.py`, `build_requests.py`, `ask.py`, `score.py`)

- **Scenes.** Core-family reach and reach_above rung tasks on train-split seeds that no teacher dataset used
  (`used_pairs.json`: 5,289 (task, seed) pairs of teacher-v1/v2/v3 and the perception reset states, base task
  names included), `mild` cameras, the deployment profile `minimal_v2_unaided`. 120 scenes drawn, 73 usable (30
  ended in success at the first move, so had no check turn; 17 could not be built); 864 states, 12 per scene.
- **States.** The teacher (exact readings) runs until it is about to write its first check cell; the simulator is
  snapshotted there (`capture_state`). Per state the acting arm moves up, across at 0.22 m and down to the target's
  top centre plus a horizontal offset (0.5-40 cm, log-uniform, any direction) at 2.5, 5 or 10 cm over the target's
  top or at 0.20 m (carry); a state whose arm misses its goal by > 1 cm or that moves any object by > 1 cm is
  dropped. Renders: top 640x480, top 1280x960, the acting wrist 640x480; truth in both views; the target
  silhouette's visible share from two segmentation renders (as is, and with every other geom moved out of view).
- **Requests.** The request the deployment environment sends before the teacher's check turn, rebuilt by replaying
  the trace through `AbcCodeEnvironment` (as teacher rows are built), with the last observation made to show the
  probe state (image, the acting arm's pose in the robot-state block, the last logged pose). Variants: single turn
  (system prompt + that observation + one appended question, the form of teacher-v3's perception rows) asking the
  offset, the target or the grasp points, on each view; and in the episode (the whole history; the model writes its
  check cell) with the current image, with earlier image coordinates redacted, with the image replaced by the
  previous turn's or by another scene's state in the same height band, and with an appended absolute question.
- **Models.** One vLLM server (Halo's image), base Qwen3.5-9B and each adapter as a LoRA module; the eval loop's
  body fields (`eval_runner._written_body_fields` on `grpo-pilot-9b-reach.yaml`: T 0.7, thinking off); one sample
  per state and variant. Replies are parsed for a stated offset (code variable, "i.e. (dx, dy)", a leading pair,
  "N units left of and M below"), else two absolutes in the reply subtracted; target and grasp-point answers by
  their clause. 46,656 replies for base, (a), (b).

## Results

### Check turns of the eval rollouts (image units)

| arm, fixed reach rows, unaided, 8 samples | stated check offsets: n / distance rank / dx, dy rank / right direction / error | implied by turn-1 target − turn-2 gripper: n / rank / direction / error | gripper reading error at turn 2 | stated dx on previous stated dx: R² (on true dx) |
|---|---|---|---|---|
| (a) noised, teacher-v2 | 1,774 / -0.01 / 0.24, 0.06 / 0.49 / 85 | 526 / 0.59 / 0.80 / 52 | 35 | 0.25 (0.06) |
| (b) true, teacher-v3 | 1,540 / 0.09 / 0.42, 0.29 / 0.67 / 40 | 652 / 0.75 / 0.91 / 19 | 14 | 0.79 (0.11) |
| (d) true + noised | 1,640 / 0.06 / 0.39, 0.20 / 0.63 / 47 | 635 / 0.76 / 0.88 / 23 | 17 | 0.76 (0.10) |
| (c) true + perception, step 726 | 1,609 / -0.04 / 0.25, 0.08 / 0.59 / 80 | 541 / 0.71 / 0.86 / 29 | 19 | 0.60 (0.07) |
| (c) true + perception, step 1452 | 1,613 / 0.07 / 0.32, 0.13 / 0.62 / 56 | 599 / 0.77 / 0.94 / 17 | 13 | 0.64 (0.09) |

The stated offset's error by true distance (arm b; 0-25 / 25-50 / 50-100 / 100-200 units): 27 / 27 / 46 / 131; the
subtraction's: 16 (n 6) / 19 / 21 / 20. The implied rows sit at larger distances than the stated ones (turn 2 vs
turns 3-7), so the matched comparison at close range is the probe's. A constant answer equal to teacher-v3's
median stated offset, (-2, 22), points the right way in 0.55 of arm (b)'s check turns.

### The probe

Cells: rank correlation of |offset| / share within 60 degrees of the true direction / median error (grid units of
the asked image). Image tokens per frame: 300 at 640x480 (20x15 tokens of 32x32 px), 1,200 at 1280x960.

| variant | tokens | base | (a) noised | (b) true |
|---|---|---|---|---|
| single turn, top 640x480 | 300 | 0.03 / 0.38 / 131 (707/864 parsed) | 0.15 / 0.52 / 77 | 0.09 / 0.67 / 62 |
| single turn, top 1280x960 | 1,200 | 0.01 / 0.41 / 109 | 0.14 / 0.57 / 76 | 0.12 / 0.71 / 56 |
| crop around the gripper from 1280x960, box stated | 300 | 0.14 / 0.56 / 140 (393) | 0.13 / 0.59 / 103 | 0.12 / 0.65 / 109 |
| the same crop, answer in crop coordinates | 300 | 0.20 / 0.60 / 63 (343) | 0.12 / 0.62 / 64 | 0.22 / 0.70 / 51 |
| crop from 640x480 (zoom only), box stated | 300 | 0.03 / 0.44 / 141 (370) | 0.02 / 0.57 / 91 | 0.11 / 0.62 / 105 |
| wrist camera, its own coordinates | 300 | 0.17 / 0.67 / 280 (327) | 0.02 / 0.48 / 249 | 0.00 / 0.43 / 246 |
| top + wrist | 600 | 0.10 / 0.36 / 141 | 0.03 / 0.45 / 81 | 0.11 / 0.65 / 58 |
| implied: target − grasp point answers, 640x480 | 2 x 300 | -0.04 / 0.43 / 209 | 0.00 / 0.60 / 121 | 0.17 / 0.70 / 101 |
| implied, 1280x960 | 2 x 1,200 | -0.03 / 0.42 / 186 | 0.08 / 0.67 / 97 | 0.15 / 0.72 / 79 |
| in episode, current image | 300 + history | 0.10 / 0.32 / 102 (606) | 0.05 / 0.52 / 66 | 0.02 / 0.66 / 47 |
| in episode, earlier coordinates redacted | same | 0.08 / 0.36 / 114 (445) | 0.03 / 0.49 / 70 | 0.02 / 0.64 / 46 |
| in episode, previous turn's image | same | -0.02 / 0.30 / 119 | 0.03 / 0.48 / 71 | 0.03 / 0.65 / 48 |
| in episode, another scene's image | same | -0.05 / 0.32 / 128 | 0.03 / 0.52 / 70 | -0.01 / 0.65 / 49 |
| in episode, implied by appended absolute questions | same | 0.07 / 0.38 / 131 | 0.26 / 0.65 / 97 (192) | 0.21 / 0.62 / 74 |

Arms (c) and (d) (checkpoint 726), on the same 864 states (regenerated after a spot loss: 864 of 864 identical in
truth and pose) and a subset of the variants:

| variant | (c) true + perception rows | (d) true + noised episodes |
|---|---|---|
| single turn, top 640x480 | 0.25 / 0.64 / 54 | 0.20 / 0.65 / 80 |
| single turn, top 1280x960 | 0.34 / 0.70 / 48 | 0.16 / 0.71 / 73 |
| implied: target − grasp point, 640x480 | 0.39 / 0.73 / 38 | 0.18 / 0.72 / 97 |
| implied, 1280x960 | **0.51 / 0.82 / 29** | 0.17 / 0.77 / 85 |
| in episode, current image | 0.01 / 0.63 / 47 | 0.01 / 0.66 / 48 |
| in episode, previous turn's image | 0.08 / 0.64 / 48 | -0.03 / 0.64 / 49 |
| in episode, another scene's image | 0.02 / 0.63 / 47 | 0.02 / 0.65 / 50 |
| in episode, implied by appended absolute questions | **0.75 / 0.83 / 25** (672) | 0.45 / 0.82 / 62 (126) |

Grasp-point error (640 / 1280 / in history): (c) 21 / 23 / 22, (d) 63 / 66 / 63; target: (c) 22 / 18 / 0.0, (d)
49 / 18 / 0.5. On a swap the stated offset moves 18 (c) and 19 (d) units, the grasp-point answer 98 (c) and 87 (d).

The end-to-end adapter (b') (below; subtraction check turns, no perception rows) on 7 variants: single-turn offset
0.07 / 0.66 / 78; implied single turn 0.17 / 0.69 / 90; in episode, current image 0.18 / 0.69 / 45, previous
turn's image 0.06 / 0.59 / 56 (answer moves 15 units); implied in history 0.30 / 0.71 / 44 (731). Grasp-point error
51 (single turn) and 45 (in history), between arm (b) (59, 71) and arm (c) (21, 22): the check format alone
supervises the grasp point at check states, but less than the perception rows do.

Parsed counts are 853-864 of 864 for the adapters unless shown. The crop answered in its own coordinates is scaled
back by the crop's size (1/3), which shrinks every estimate toward zero; its lower error near zero is that scaling,
not a better reading (rank 0.22). The base model's answers are long and often unparseable in the crop and wrist
variants; its numbers are on the parsed subset.

**Swap (arm b).** Previous turn's image vs current: answer change median 16 units (true gripper shift 110);
another scene's image: 16, nearer the donor's truth in 0.48. Arm (a)'s answers change by 61-64 on a swap with the
same direction accuracy, i.e. they are noisier, not image-driven. The grasp-point question in history moves 63
units on the swap (19 % identical answers): partly read.

**Absolute readings at the probe states** (median error, grid units; arm b / a / base): grasp point 59 / 74 / 127
(640x480), 54 / 74 / 118 (1280x960), 71 / 84 / 117 (in history); target 42 / 79 / 159 (640x480), 18 / 36 / 129
(1280x960), 1.0 / 18 / 59 (in history: copied from the history, whose teacher readings are exact). Arm (b)'s grasp-
point error does not depend on the distance to the target or the height (53-71 units at 640x480 and 49-68 at
1280x960 in every distance bin and every height); its target error is 13-15 units (640x480) and 10-12
(1280x960) with the gripper more than 10 cm away, 65 and 28 within 2 cm.

**Same reply, stated vs subtracted** (arm b, single turn 640x480, the 399 replies that state both absolutes and an
offset): stated direction 0.72, error 71; subtraction of the two absolutes 0.73, 74.

**Occlusion** (share of the target's silhouette visible from the top camera, target within 5 cm of the hover
point): under half visible in 60 % of states at 2.5 cm over the target's top, 36 % at 5 cm, 10 % at 10 cm, 3 % at
carry height; the target's top centre pixel is visible in 9 % of states at 2.5 cm within 2 cm.

## What the interface and the data need

1. **Check turns read both absolutes and subtract in code** (teacher-v4's format). It turns an unsupervised prior
   into two readings the model already makes well where it was trained, and it puts grasp-point supervision at
   hover states into the data, which teacher-v3 lacked.
2. **Carry the target, re-read the gripper.** Within 2 cm of the gripper the target is occluded (single-turn error
   65 units at 640x480) and, after a missed move, re-read next to the gripper (end-to-end error 213 when the true
   offset exceeds 100 units). A reach target does not move, and the turn-1 reading is good (19 units): the check
   cell can carry it, or re-read it only from the hover height (10 cm: 10 % of states under half visible), and
   descend only in z. Untested end to end.
3. **Absolute-reading data at off-target states**: grasp-point and target perception rows (arm c: grasp point
   21-23 units at hover states, arm b 54-59) and check turns from states where the arm missed (teacher-v4's
   student states).
4. **No new primitive, no crop, no wrist view at check turns** (measured above); no inference-time redaction.
5. **Training-time redaction** of earlier coordinates (CaPtain's p = 0.2) is untested here; teacher-v4 includes it.

## End to end: teacher-v3's draw with subtraction checks, arm (b)'s recipe

**Data.** `make_teacher_dataset.py generate --explicit-check-readings` on teacher-v3's exact draw (`--generator-seed 0
--episodes 1600 --interface minimal_v2 --unaided-share 0.5 --noised-share 0.25 --max-turns 7`, same spec ids), then
`check` (leaks 0; causal replay 29/30 episodes, 103/104 turns) and `rows` through `signal-v2-frozen.yaml`: 1,024 kept
episodes, 4,213 rows. Unaided check turns re-read the grasp point and the target in the current image, refit the map
by least squares over every logged (pose, reading) pair and compute `rel = np.subtract(target, gripper)` in code;
aided check turns are unchanged (marker path). Teacher success where the format applies: true unaided 497/627
(teacher-v3: 500/627); true aided 334/613 (334/613); noised unaided falls from 84/179 to 35/179 (noised absolutes
subtracted; not trained on). A control with the flag off reproduces teacher-v3's unaided episodes exactly (627/627
same phases, turns and reading counts, 500 successes); aided episodes differ in 44/613 (teacher code changes since
teacher-v3), so the aided rows of the two arms are not identical.

**Training and eval** as arm (b): the `reading_source == true` rows (3,443; 3,283 train after the by-episode split,
arm (b) 3,430), `sft-warmstart-qwen3.5-9b.yaml`, `--max_steps=728` (1 h 43 min on one H100), checkpoint 726
merged, grpo-pilot's fixed reach rows, unaided, 8 samples, 7 turns (1,007 s, 0 invalid).

| arm | reach_above | reach | pooled | objective | final dist cm | groups with variance | turn-1 target / gripper error |
|---|---|---|---|---|---|---|---|
| (b) offset check turns | 0.360 [0.285, 0.445] | 0.273 [0.210, 0.335] | 0.316 [0.263, 0.367] | 0.484 | 9.9 | 0.84 | 21 / 9 |
| (b') subtraction check turns | 0.410 [0.335, 0.485] | 0.352 [0.282, 0.427] | 0.381 [0.330, 0.435] | 0.562 | 9.2 | 0.86 | 19 / 8 |
| paired (b') − (b) | +0.050 [-0.033, +0.138] | +0.080 [+0.015, +0.150] | +0.065 [+0.010, +0.117] | | | | |

**Check turns of (b')'s rollouts** (image units, `checkturns.py`): all 1,575 check turns state both absolutes;
target error 11.7, grasp point 21.8 units. The difference against the true offset: rank 0.21 (arm b's stated offset
0.09), dx / dy 0.57 / 0.32 (0.42 / 0.29), direction 0.70 (0.67), error 33 (40); through the map in cm
(`warmstart/offsets.py`): rank 0.105 (0.041), direction 0.46 (0.39). By true offset: under 100 units (1,249 checks)
target error 8.5 and grasp point 21.3, offset error 22-34; over 100 units (326 checks) target 213 and grasp point
23.4. The remaining failure is the target re-read when the arm is far from where it meant to be, a state no teacher
check turn shows; the turn-1 target reading (19 units) would serve, since reach targets do not move.

## Reproduce

On one H100 (`percept.sky.yaml`; setup is repro's `host_setup.sh halo`; container `abc-halo`, Halo's vLLM image):

```bash
sky launch -c abc-percept abc-halo/baseline-sample/percept/percept.sky.yaml --use-spot -i 20 --down -y
sky exec abc-percept abc-halo/baseline-sample/percept/percept.sky.yaml -d --env STEP="states requests"   # 864 states
sky exec abc-percept abc-halo/baseline-sample/percept/percept.sky.yaml -d --env STEP="serve ask score"   # replies, probe.json
sky exec abc-percept --workdir . -d 'bash abc-halo/baseline-sample/percept/run.sh gen-sub'   # teacher-v3's draw, subtraction
sky exec abc-percept abc-halo/baseline-sample/percept/percept.sky.yaml -d --env STEP=subtrain  # SFT + reach eval
# check turns of any rollouts dir, on CPU (needs ABC_ROOT):
abc-halo/.venv/bin/python abc-halo/baseline-sample/percept/checkturns.py --run <rollouts out> --out <dir>
```

Every step appends a record (step, commit, start, seconds, exit code) to `<scratch>/abc-runs/percept/record.jsonl`.
Results not in git (size): replies, probe JSON, eval rollouts and the (b') adapter under `abc-halo/runs/percept/` on
the project host (`vm/`, `vm2/`, `e2e/`).

**Spend.** Two spot a3-highgpu-1g VMs (one H100, 26 vCPU). The first ran 14:46-~18:50 UTC and was lost to spot
during the end-to-end training (SkyPilot's estimate was $8.46 at 2 h 53 min, $3.22/h catalogue; about $13 over its
~4 h); the second 3 h 42 min, $14.80 by SkyPilot's estimate ($4.20/h catalogue). About $28 in all, both torn down.
Measured (record.jsonl): states 308 s (120 scenes, 22 simulator processes in the container), requests 127 s,
serving 230 s to ready, 46,656 replies 7,957 s (~350 per minute, concurrency 64, sharing the CPUs with the
teacher generation for the first 50 min); teacher generation 2,359 s (treatment) and 2,695 s (control) on 10-12
processes, check + rows 1,024 s.
