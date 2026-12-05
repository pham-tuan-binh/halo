# Warm start: does SFT on teacher demonstrations put the reach rungs in the pass band?

The question (Q7 and Q8 in the project's experiment ledger): does a supervised warm
start on the privileged teacher's demonstrations (`teacher-v2`) lift Qwen3.5-9B into
a learnable pass band (roughly 0.2-0.8) on the reach rungs, unaided, and is what it
learns skill or a memorised script?

## Answer

**Partly.** Two epochs of LoRA SFT (`step726`) raise the unaided pass rate on
grpo-pilot's fixed eval rows from 0.030 to **0.193** on `reach_above` (the lower
edge of the band) and from 0.022 to **0.043** on `reach` (still below it); 85 % of
groups of 8 now carry reward variance (base 45 %). With the gripper position given
(`minimal_v2`, aided) the same adapter reaches **0.365** and **0.290**: both reach
rungs are in the band.

What the warm start teaches: valid cells (1.00, base 0.93), the probe-and-map
procedure (one probe cell, a fitted 2x3 image map, a first move to the target),
**absolute readings of the target and the gripper from the image** at turn 1
(median error 30 grid units against the true projection, base 165; the readings
move when the image is swapped), and honest stops (`done("Not completed: ...")` in
303 of 347 stops; the base model claims success in 140 of 140 stops, 139 of them wrongly).

What it does not teach: **perception in the correction loop.** The offset readings
of the check turns ("the target sits 39 grid units right of and 50 below the
gripper tip") do not depend on the true offset at all: rank correlation -0.001
between the model's estimated and the true distance over 1,407 checks; the
estimate's median is 3.5 cm whether the target is 2 cm or 35 cm away, and it
points the right way in 24 % of checks (a random direction: 33 %). The same
measurement on the teacher's own episodes: 0.54 and 67 %. The model learned the
distribution of the teacher's offset numbers, not the reading: its stated offsets
have the teacher's median (-2, +24) grid units exactly. Passes come almost
entirely from the first, map-based move.

Supervising the readings with their true values (the `teacher-v3` ablation)
roughly triples the unaided pass rate: arm (b) reaches **0.360** on reach_above and
**0.273** on reach, both in the band; it improves the absolute readings (gripper
error 31 to 9 grid units) but still not the check-turn offsets.

It is not a memorised script in the earlier sense (`runs/posttrain`): no cell
other than the fixed stop line equals a training cell with its numbers, and the
cells are as close to the training cells as the teacher's own held-out episodes
are to them once numbers are normalised.

## For GRPO

For full tasks, start from arm (b) + traj-v2 (below: teacher-v3 true episodes
plus traj-v2's full episodes, one epoch; adapter
`abc-halo/runs/warmstart/warmstart-v3-true-traj2/train/checkpoint-2160/`). It is
the only adapter here that passes full tasks unaided (put_relative 0.200,
handover 0.125 with 10 completed handovers in 80), puts grasp_lift in the band
(0.242) and lifts the reach rungs to 0.497 / 0.312, all under the v2 contract.
For the reach rungs alone, the earlier recommendation was arm (b):

Start from arm (b) (`teacher-v3` true-reading episodes, checkpoint 726, merged
into the base; adapter on the project host under
`abc-halo/runs/warmstart/warmstart-v3-true/train/checkpoint-726/`). Unaided it
puts reach_above (0.360), reach (0.273) and touch (0.485 [0.338, 0.618], 17 rows)
in the band; grasp_lift is just below (0.142 [0.058, 0.242], 15 rows); aided it
reaches 0.475 and 0.370 on the reach rungs (`results/rungs2-v3-true.json`,
`aided-v3-true.json`). Curriculum rows: reach_above, reach and touch, aided and
unaided, plus the resets study's near_goal rows (0-2 and 2-8 cm are in the band
for every model tested), with grasp_lift as the next rung. near_object,
stable_grasp and the full tasks give no passes with any adapter here.
What GRPO has to add is the reading in the correction loop: no adapter's
check-turn offsets carry information about the true offset.

## What was run

**Training.** `configs/sft-warmstart-qwen3.5-9b.yaml`: the teacher's recipe
(stock Halo SFT-VLM, LoRA r 32 / alpha 64 on q/k/v/o/gate/up/down, lr 1e-4 cosine,
10 warm-up steps, batch 8 rows, 16k tokens, `qwen3.5-native.jinja`) on
`teacher-v2`, 2 epochs, seed 0, an adapter and a validation loss every 121 steps.
The LoRA reaches the MLP of all 32 layers and the attention of the 8
full-attention layers (128 merged tensors), not the linear-attention projections
or the vision tower. 728 steps took 6,755 s on one H100 the first time (that VM
and its adapters were lost, below) and about 1 h 48 min the second; validation
loss 0.0726 at step 121 against 0.0720 the first time.

Validation is held out **by episode**: `split_rows.py` puts 34 of the 677
episodes (147 of 3,052 rows) in the `test` split of a `save_to_disk` dataset,
which Halo keeps when `test_size` is unset. Halo's VLM SFT trains every
assistant turn of a row (`train_on_last_assistant_only` is refused there) and a
row repeats the episode's earlier turns, so a turn is trained 3.0 times on
average: turn 1 (the probe cell) 4.5 times, turn 7 once (`split.json`).

| step | 121 | 242 | 363 | 484 | 605 | 726 |
| --- | --- | --- | --- | --- | --- | --- |
| validation loss | 0.0726 | 0.0685 | 0.0680 | 0.0673 | 0.0679 | 0.0679 |

(second run; the first run's values agree to 0.0006). Training loss falls from
1.16 to 0.064 and opens no gap to validation; the floor is the noised reading
numbers.

**Evaluation.** Closed loop through `rollouts.py` (Halo's eval episode loop,
`abc_code`, image observations); each adapter merged into the base
(`merge_peft_adapters.py --streaming`, about a minute) and served by Halo's vLLM
image. Rows and contract are grpo-pilot's: eval split, generator seed 1602, 100
rows (reach_above and reach, 20 per family), `mild`, `minimal_v2_unaided`,
`grpo-pilot-9b-reach.yaml` (T=0.7, 7 turns, 15k tokens per episode); the rows
regenerated on the VM are byte-identical to grpo-pilot's (sha256 `c125e421`).
Eight samples per row, so a row is a GRPO group of 8. Intervals are 95 %
bootstraps over rows (`analyze.py`, which imports grpo-pilot's metric code and
reproduces its base table from its own episodes). 0 invalid episodes in every run.

## Results

Unaided, 800 episodes per model (`results/main.json`):

| model | reach_above pass | reach pass | groups with variance | final distance cm | valid cells | turns |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.030 [0.015, 0.048] | 0.022 [0.007, 0.043] | 0.45 | 27.0 | 0.94 | 6.7 |
| step121 | 0.058 [0.033, 0.087] | 0.007 [0.000, 0.018] | 0.47 | 29.9 | 0.98 | 6.8 |
| step242 | 0.087 [0.058, 0.120] | 0.037 [0.015, 0.062] | 0.68 | 22.5 | 1.00 | 6.6 |
| step363 (1 epoch) | 0.138 [0.098, 0.180] | 0.050 [0.027, 0.077] | 0.81 | 18.0 | 1.00 | 6.4 |
| step484 | 0.130 [0.092, 0.168] | 0.025 [0.007, 0.048] | 0.76 | 18.2 | 1.00 | 6.5 |
| step605 | 0.155 [0.117, 0.193] | 0.037 [0.020, 0.058] | 0.83 | 17.1 | 1.00 | 6.3 |
| step726 (2 epochs) | **0.193 [0.145, 0.240]** | **0.043 [0.022, 0.068]** | 0.85 | 16.4 | 1.00 | 6.3 |

Paired against base on the same rows, step726: reach_above +0.163
[+0.112, +0.215], reach +0.020 [-0.003, +0.043]; mean objective 0.170 against
0.042. Closed-loop skill keeps growing after the validation loss flattens:
step121 is no better than base although its loss is within 0.005 of the end.
Groups with variance counts rows whose 8 objectives are not all equal (partial
credit included).

Aided (`--sdk-profile minimal_v2`, same rows, 4 samples; `results/aided.json`):

| model | reach_above pass | reach pass | final distance cm |
| --- | --- | --- | --- |
| base | 0.010 [0.000, 0.025] | 0.025 [0.005, 0.050] | 23.3 |
| step363 | 0.245 [0.170, 0.325] | 0.215 [0.135, 0.295] | 13.1 |
| step726 | 0.365 [0.265, 0.465] | 0.290 [0.210, 0.370] | 11.9 |

Further rungs, starts and the `strong` band, unaided, 8 samples unless marked
(`results/rungs2.json`, `strong.json`, `resets-step726.json`, `resets3.json`,
`full.json`):

| rows | base | step726 | in the band |
| --- | --- | --- | --- |
| touch (eval split, generator seed 1603, 17 rows) | 0.015 | 0.059 [0.022, 0.103] | no |
| grasp_lift (15 rows) | 0.000 | 0.017 [0.000, 0.042] | no |
| reach_above / reach under `strong` (4 samples) | 0.020 / 0.010 | 0.120 / 0.055 | no |
| reset near_goal 0-2 / 2-8 / 8-15 cm (6 rows x 8 each) | 0.44 / 0.21 / 0.15 | 0.56 / 0.27 / 0.08 | 0-2 and 2-8 cm, as for base |
| reset near_object 1-5 / 5-10 / 10-25 cm | 0/48 each | 0/48 each | no |
| reset stable_grasp | 0/48 | 0/48 | no |
| full tasks (42 rows: 10 per task, 6 for each bottle task) | 0/336 | 0/336 | no |

The reset rows are the resets study's (`resets/rows/study.jsonl`, train seeds
0-9, `mild`, contract `signal-v2-frozen.yaml`), base measured here on the same
rows; with 6 rows per bin the intervals are wide (near_goal 0-2 cm: base 0.44
[0.23, 0.63], step726 0.56 [0.23, 0.85]), and the warm start does not move any bin
beyond them. Full tasks: eval split, generator seed 1604 (`run.sh
data`), handover, bottle_placement, bottle_throw, grab_from_clutter,
put_relative, unaided. In handover the base model never grasps (80/80
`never_grasped`); step726 grasps in 6 of 80 episodes and never transfers.

### The mixed adapter (noised readings, grasp prefixes)

`mix-v1-noised-grasp` (`configs/sft-warmstart-mix-qwen3.5-9b.yaml`): teacher-v2
plus the `traj-v1` rows (ABC expert recordings written as cells) whose assistant
turns are all `probe`, `approach` or `check` (11,673 of 18,209 rows, 3,372
episodes; no carry, hand-over or place turn is trained, because those cells replay
expert key poses), validation = teacher-v2's held-out episodes plus traj-v1's own
validation split (held out by source recording). 14,578 rows, one epoch, 1,823
steps at 8 rows per step on 4 H100 (torchrun, 5,056 s; validation loss 0.0760 to
0.0684). Every reading in its data is noised, so it is the baseline of the
ablation below, not the GRPO starting point.

| rows | step726 | mix step1823 |
| --- | --- | --- |
| reach_above (main rows) | 0.193 [0.145, 0.240] | 0.237 [0.188, 0.290] |
| reach | 0.043 [0.022, 0.068] | 0.083 [0.052, 0.115] |
| touch / grasp_lift | 0.059 / 0.017 | 0.154 [0.103, 0.206] / 0.017 |
| reset near_goal 0-2 / 2-8 / 8-15 cm | 0.56 / 0.27 / 0.08 | 0.69 / 0.27 / 0.02 |
| reset near_object, stable_grasp | 0 | 0 |
| full tasks | 0/336 | 0/336; handover grasped 30/80, put_relative non-zero 24/80 |
| turn-1 target error, median / within 50 | 30 / 0.65 | 29 / 0.74 |
| check-turn offsets: rank correlation / right direction | -0.001 / 0.24 | 0.074 / 0.29 |

Paired against step726 on the reach rows: +0.043 [+0.005, +0.079] pooled. The
grasp prefixes add reaching and closing on the object, and touch rises; nothing
about perception in the correction loop changes.

### Ablation: noised versus true readings

The owner's hypothesis: the model imitates the distribution of the teacher's
readings because the readings were noised; supervising them with the true value
should teach perception. Arms on `teacher-v3` (true projections in every stated
number in `true` episodes, plus single-turn perception rows), each with
step726's recipe and evaluated at checkpoint 726 on the same reach rows: (a)
noised = step726; (b) true episodes only; (c) true episodes + 3,616 perception
rows (1,456 steps, so the episode rows get (b)'s exposure; also evaluated at
726); (d) all teacher-v3 episodes (79 % true, 21 % noised). (a) uses teacher-v2's
cells and (b)-(d) teacher-v3's atomic cells, so (b) against (d) is the clean
comparison of reading sources.

| arm, checkpoint 726, unaided | reach_above | reach | pooled | final dist cm | turn-1 target / gripper error | check offsets: rank corr., right direction |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.030 | 0.022 | 0.026 | 27.0 | 165 / - | - |
| (a) noised (teacher-v2) | 0.193 [0.145, 0.242] | 0.043 [0.022, 0.065] | 0.117 | 16.4 | 30 / 31 | -0.001 / 0.24 |
| (b) true | 0.360 [0.282, 0.443] | 0.273 [0.210, 0.338] | 0.316 | 9.9 | 21 / 9 | 0.041 / 0.39 |
| (c) true + perception, step 726 | 0.210 [0.155, 0.265] | 0.105 [0.070, 0.140] | 0.158 | 16.3 | 26 / 11 | 0.156 / 0.26 |
| (c) true + perception, step 1452 | 0.310 [0.247, 0.372] | 0.207 [0.152, 0.268] | 0.259 | 12.4 | 21 / 7 | 0.143 / 0.30 |
| (d) true + noised | 0.287 [0.223, 0.350] | 0.245 [0.188, 0.310] | 0.266 | 10.8 | 23 / 12 | 0.045 / 0.37 |
| teacher-v2 / teacher-v3 own episodes | | | | | | 0.54 / 0.67, 0.65 / 0.74 |

Errors are medians in grid units against the runner-side projection (`probe.py`);
check offsets from `offsets.py` (random direction: 0.33). Paired (b) - (a): +0.199
[+0.146, +0.254] pooled. With true readings both reach rungs are in the band
unaided. The gain comes from the absolute readings: the gripper reading's median
error falls from 31 to 9 units and two samples on the same image differ by 6
units, so the probe-fitted map and the first move land closer (final distance
9.9 cm); the check turns mostly report "close enough" and lower the gripper. The
offset readings of the check turns are still not read from the image: their
estimate has a median of 1.6 cm whether the target is 2 cm or 38 cm away. True
labels teach absolute perception; they do not, at this scale, teach the offset
reading. Within teacher-v3's cells, adding its noised episodes (21 % of the rows,
arm (d)) costs 0.050 [0.006, 0.092] pooled against true only, with a less accurate
gripper reading (12 against 9 units). Perception rows (arm (c), about 680 of the
3,616 sampled rows ask for an offset) give the most accurate gripper reading (7
units at step 1452) but fewer passes than (b) at either step count (-0.057
[-0.109, -0.008] at matched episode exposure), and no offset reading.

The data recipe this supports for the reach rungs: true readings only, episode
rows, no noised rows, no perception rows. The offset reading in the correction
loop needs another mechanism than labels.

### Full-task demonstrations (traj-v2)

Arm (b)'s rows plus `traj-v2` (13,865 rows from ABC's recorded expert episodes,
written as cells with true readings in teacher-v3's convention; its own
validation split holds out whole recordings), 17,295 train rows, one epoch
(2,162 steps, 5 h 51 min on one H100 at 8-9 s/step), evaluated at step 2160
under the v2 contract (`results/traj2-*.json`):

| rows (unaided, 8 samples) | arm (b) | (b) + traj-v2 | paired difference |
| --- | --- | --- | --- |
| reach_above / reach | 0.360 / 0.273 | 0.497 / 0.312 | pooled +0.089 [+0.040, +0.135] |
| touch / grasp_lift | 0.485 / 0.142 | 0.515 / 0.242 [0.150, 0.342] | grasp_lift +0.100 [+0.025, +0.183] |
| put_relative (10 rows) | 0/80 | 16/80 = 0.200 [0.113, 0.300] | |
| handover (10 rows) | 0/80 (33 grasps) | 10/80 = 0.125 [0.050, 0.212] (10 `completed`) | |
| grab_from_clutter / bottle tasks | 0 | 3/80 / 0 | |
| reset near_goal 0-2 / 2-8 / 8-15 cm | 0.56 (step726) | 0.33 / 0.15 / 0.04 | |
| check-turn offsets: rank corr. / right direction | 0.04 / 0.39 | 0.03 / 0.37 | |

These are the first full-task passes of the study (every earlier adapter and the
base model: 0/336 on the same rows). The check-turn offsets are still not read.

### Contract v3: full image history, no turn count

Training rows under contract v2 drop older images while the replies that read
them are still trained (27-44 % of coordinate-stating replies). Contract v3
(`signal/configs/signal-v3.yaml`) keeps every image and shows no turn count or
cap. Percept's (b') (subtraction check turns, v2 rows) against the same draw
rendered under v3 (`teacher-v3sub/sft-c3`, one row per episode, 0 unseen-image
readings), trained to the same number of trained turns (504 steps; 10.2-11.4 s
per step against 7.6-8.6 on v2 rows, peak 41.8 GB against 40.8; the longest row
12.9k tokens, so `max_length` stays 16384), on the fixed reach rows
(`results/c3-controlled.json`):

| adapter | trained on | eval contract | pooled pass | check offsets: rank corr. / direction |
| --- | --- | --- | --- | --- |
| (b) | v2 rows | v2 / v3 | 0.316 / 0.319 | 0.04 / 0.39, 0.11 / 0.39 |
| (b') | v2 rows | v2 / v3 | 0.381 / 0.390 | 0.11 / 0.46, 0.10 / 0.43 |
| c3sub step 252 | v3 rows | v3 | 0.228 [0.185, 0.269] | |
| c3sub step 504 | v3 rows | v3 | 0.404 [0.343, 0.468] | 0.10 / 0.38 |

Neither the inference contract (+0.003, +0.009) nor training on v3 rows (+0.014
[-0.046, +0.069] against (b') under v3) changes the pass rate, and the check-turn
offsets still do not follow the image. Without a turn count no adapter stops
honestly: under v3, (b') makes 188 success claims in 189 stops, 171 of them wrong.

Percept's check-turn image-swap probe under v3 (`run.sh swap`: 40 scenes x 12
states, 8,460 requests; rank correlation / direction / median error in grid units
of the stated offset against the true one; `results/swap-c3-score.md`):

| check turn | (b') | c3sub step 504 |
| --- | --- | --- |
| as is | 0.21 / 0.68 / 45 | 0.22 / 0.66 / 47 |
| last image swapped for another scene's | 0.10 / 0.61 / 56 | 0.15 / 0.64 / 51 |
| last image replaced by the previous one | 0.07 / 0.59 / 58 | 0.10 / 0.62 / 56 |
| earlier coordinates redacted | 0.27 / 0.69 / 45 | 0.36 / 0.75 / 40 |

A model that read the check-turn image would lose the offset when the image is
swapped; the c3-trained adapter barely does, and redacting the earlier
coordinates in the text helps it. Training without unseen-image readings did not
move the correction loop onto the image.

### The teacher-v5 c3 mix, 9B against Gemma

The 9B trained on exactly the rows smoke27's Gemma-4-26B-A4B warm start used
(teacher-v5 scratch and student-state episodes in the carried target mode,
teacher-v4-c3, 12,000 perception rows without offset questions; 21,420 train /
1,122 held-out rows by episode), one pass (2,678 steps, 6 h 08 min on one H100,
peak 44.5 GB), evaluated under `signal-v3.yaml` (`results/v5mix-*.json`).
Halo's VLM dataset map overflowed Arrow's 2 GB per-array limit on this mix
(8-9-image rows contiguous in one preprocessing shard); `split_rows.py --shuffle`
fixed it without changing the rows or the split.

| suite | 9B | Gemma (smoke27) |
| --- | --- | --- |
| reach_above / reach | 0.537 / 0.420 | 0.652 / 0.585 |
| reach pooled | 0.479 [0.414, 0.545] | 0.619 [0.547, 0.684] |
| touch / grasp_lift | 0.647 / 0.300 | 0.743 / 0.375 |
| full tasks (42 rows) | 10/336 | 17/336 |

This is the 9B's best reach result (+0.075 [+0.015, +0.141] over the c3
controlled test). Its check-turn estimates still do not rank with the true error
(0.00; direction 0.52); Gemma's do (percept's probe). For full tasks the 9B's best
remains arm (b) + traj-v2 under v2.

## Memorisation versus skill

**Copies** (`memo.py`, `results/memo.json`). Cells are the code blocks; numbers
normalised to `N`. The teacher writes from templates, so the reference is how
close the teacher's own 34 held-out episodes are to the training cells:

| source | 8-grams found in training | near copy (5-gram Jaccard >= 0.8) | equal with numbers, not done() |
| --- | --- | --- | --- |
| teacher, held-out episodes | 0.999 | 0.714 | 0.000 |
| step726 | 0.998 | 0.857 | 0.000 |
| step363 | 0.998 | 0.849 | 0.000 |
| base | 0.011 | 0.000 | 0.000 |

The 370 step726 cells that equal a training cell with their numbers are all one
line, `done('Not completed: This is the last turn and the goal is not
confirmed.')`. The model writes the teacher's style, a little more uniformly
than the teacher does, and never replays a training episode's numbers.

**Image dependence of the absolute readings** (`probe.py`, `results/probe-*.json`).
On the 100 eval rows the first request is sent as the eval loop sends it, twice
with the row's own reset image and twice with the reset image of a row from
another family (same text); runner side, the target centre and both grasp points
are projected into the top view on the 0-1000 grid.

| | base | step363 | step726 |
| --- | --- | --- | --- |
| target reading stated | 0.32 | 1.00 | 1.00 |
| target error vs true projection, median (grid units) | 165 | 28 | 30 |
| target error within 50 | 0.06 | 0.64 | 0.65 |
| gripper reading stated / median error | 0.005 / - | 1.00 / 36 | 1.00 / 31 |
| reading shift, own vs own image (median) | 354 | 27 | 35 |
| reading shift, own vs swapped image (median) | 304 | 182 | 181 |
| arm agrees, own vs own / own vs swapped | 0.75 / 0.60 | 0.85 / 0.60 | 0.91 / 0.64 |

The tuned readings follow the image: stable on the same image, moved by about
180 units when the scene changes. After a swap the reading lands nearer the
donor scene's target only 54 % of the time, because the instruction usually names
an object the donor scene does not contain. The teacher's simulated reading noise
is 10.9 px (about 17 grid units) for objects; the model's median is about twice
that.

**Offset readings in the correction loop** (`offsets.py`, `results/offsets-*.json`).
Each check turn prints the model's estimated error to the target (`error X cm
[dx, dy]`, from its offset reading and map) and the poses it has logged; the true
error is the target centre (runner side) minus the pose the image was taken at.
Samples 0-3 of every row:

| | checks | rank correlation, estimated vs true distance | right direction (60 degrees) | median miss cm |
| --- | --- | --- | --- | --- |
| teacher-v2 episodes (all / unaided) | 1,065 / 603 | 0.54 / 0.69 | 0.67 / 0.76 | 3.7 / 3.5 |
| step363 | 1,451 | 0.06 | 0.26 | 15.6 |
| step726 | 1,407 | -0.001 | 0.24 | 14.6 |

By true distance (step726): estimate median 2.7 / 3.5 / 3.5 / 3.5 / 3.5 cm for
true 0-3 / 3-6 / 6-10 / 10-20 / over 20 cm. The check loop is a random walk, and
the "close enough" branch fires on readings, not on proximity: 315 of the 325
checks where the model estimated under 2 cm were more than 3 cm off. The stated
offsets themselves (1,401 on samples 0-3) have the same median as the teacher's 919,
(-2, +24) grid units, with the target "below the gripper tip" in 85 % of them
(teacher: 76 %, where it follows from the parallax of a gripper held above the
object). This also
tests the teacher's assumption that a student reads the target's offset from the
gripper by eye near the target (2 px + 12 %): after SFT at this scale it does not.

**Generalisation.** Per task, pass rate does not follow the number of
demonstrations (Pearson -0.17 over the 12 eval tasks; the fewest-demonstration
task, bottle_placement.reach_above with 24 episodes, passes 0.175). The held-out
suite was not run.

## What the trajectories show

Read: 11 step726 episodes (6 passes, 5 failures; reach_above, reach, touch and
grasp_lift; five families) and 5 base episodes on the same rows.

- **Base**: reads a rough target position in a third of first turns, probes the
  SDK's 5 cm move but confuses image axes ("I moved +x, which is 'up' in the
  image, but I calculated a shift in y"), steps by hand-made scales, and ends with
  `done("Grasp point hovers 5-10 cm directly above the cereal jar.")` with the arm
  about 30 cm away. All 140 of its stops on samples 0-3 claim success; 139 are wrong.
- **step726, passes**: the teacher's procedure end to end. "In the top view the
  rolling pin is at about (318, 443), and the left gripper at image coordinates
  (226, 490)", a probe cell over three logged poses, "the image differences
  between the four sightings give how the image changes per metre in x, y and z",
  then `goal above the target: 0.327 0.301` against a true 0.324 0.292; the
  episode ends on success after two cells. Most passes are this first move.
- **step726, failures**: the first move lands 5-15 cm off, then the check turns
  report offsets like (51, 51), (39, 50), (-2, 36) while the true error stays 4-6
  cm in another direction; gain-0.8 steps wander until the last turn, which says
  `done('Not completed: This is the last turn and the goal is not confirmed.')`.
  When a check reading happens to fall under the tolerance it stops with "The left
  gripper hovers above the whisk; last measured error under tolerance" (42 of its
  44 success claims are wrong in this way). It re-reads after every move and
  corrects, but the readings carry no information.
- **step726, touch and grasp_lift**: the same probe, map and check loop, then the
  rung's last action. A touch pass (handover, whisk) came from two check readings
  of 1.5 and 1.3 cm that happened to be right; a grasp_lift failure read
  offsets (6, 14), (10, 4), (30, 51), (-1, 24) while its estimated error stayed
  near 5 cm, and it never descended to grasp.

## Reproduce

On one H100 (`warm.sky.yaml`; setup is repro's `host_setup.sh halo`), the whole
study as one SkyPilot job (autostop counts jobs only):

```bash
sky launch -c abc-warm abc-halo/baseline-sample/warmstart/warm.sky.yaml --use-spot -i 20 --down -y \
    --detach-run --env STEP=study                    # prep, data, train, evals in the study's order
sky exec abc-warm abc-halo/baseline-sample/warmstart/warm.sky.yaml -d \
    --env STEP="model step726 rungs2 resets strong"  # one model, any suites
python abc-halo/baseline-sample/warmstart/analyze.py <out>/eval --suite main   # tables
python abc-halo/baseline-sample/warmstart/offsets.py --run <out>/eval/step726/main
python abc-halo/baseline-sample/warmstart/memo.py --rows abc-halo/data/teacher-v2/sft/train.jsonl \
    --split <out>/split/split.json --runs <out>/eval/step726/main
python abc-halo/baseline-sample/warmstart/stops.py <out>/eval/step726/main
```

`run.sh` steps: `prep` (rows relocated, by-episode split), `data` (eval rows),
`train`, `merge stepN`, `model <base|stepN> <suite...>`, `curve`; every step
appends its command, commit, start, seconds and exit code to
`<out>/record.jsonl`. Measured on one H100 spot VM (a3-highgpu-1g, $3.22/h
catalogue): launch to training start 14 min (provisioning, image pulls, the
1.4 GB row upload); training 6,424 s; merge 69 s per adapter; serving 125-170 s
to ready; an 800-episode reach suite 1,222-1,572 s; a 400-episode suite 627-788 s;
touch/grasp_lift (256 episodes) 473-515 s; the probe 144-168 s. Adapters and raw
results are on the project host under `abc-halo/runs/warmstart/` (not in git).
