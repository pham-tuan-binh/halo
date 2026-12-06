# gemma-v6: Gemma-4-26B-A4B warm start on teacher-v6 (stop from evidence)

Agent `smoke27`, 2026-12-05/06. Goal: a `google/gemma-4-26B-A4B-it` adapter that stops from what it sees. The first
warm start (`../gemma-warm/`, step 2678) reaches the goal in 0.71 of reach episodes in deployment mode but ends on it
in 0.575 (cap 7) / 0.497 (cap 20), and its success claims are right 56 % of the time. teacher-v6 (teacher's
"teacher-v6 DONE" note) teaches verify-then-done(), holding at the goal, give-ups that state their reading, 1,704
full-task rows and episodes of up to 20 turns. Reasoning stays off (bigbase's test).

## Commands (from the checkout root)

```bash
MAXTOK=40960 UPLOAD=1 bash abc-halo/experiments/gemma-v6/build.sh    # this host: mix A rows -> gs://abc-gwarm-data-c3-0/v6mix/
Y=abc-halo/experiments/gemma-v6/gemma-v6.sky.yaml                    # a3-highgpu-4g; v6 images copied from teacher's bucket
sky launch -c abc-gv6 $Y --use-spot -i 20 --down -y --env NGPU=4 --env TRAIN_MAXLEN=32768 --env STEP=stress
sky exec abc-gv6 $Y --env NGPU=2 --env TRAIN_MAXLEN=20480 --env STEP=stress     # ... one job per layout tried
sky exec abc-gv6 $Y --env NGPU=4 --env TRAIN_MAXLEN=24576 --env STEP=train      # resumes from gs://abc-gv6-ckpt-0
sky launch -c abc-gv6-eval abc-halo/experiments/gemma-v6/eval.sky.yaml --use-spot -i 20 --down -y \
    --env STEP="eval step1250 main rungs2 full"                                 # mid checkpoint, 1x H100
```

The stages are `../gemma-warm/run.sh`'s, pointed at this mix by the spec's envs (`ROWS_FILE`, `IMAGE_ROOT`, `LINKS`,
`TRAIN_MAXLEN`, `OUT`). Recorded per run: `record.jsonl`, `train.yaml`, the prep line with every dropped row,
`split/split.json`, GPU memory samples.

## Mix A (seed 0)

`build.sh` (teacher's `infra/sft/mix_rows.py`): every teacher-v6 row (scratch 7,280, goal 2,487, bottle 88,
student 4,080, traj 1,229) plus 7,384 of the first run's 12,000 perception rows (4,900 target/grippers at check
states, 2,484 held/absent/moved/object/half). No teacher-v4/v5 episode rows. 22,548 rows, 204.2M exact Gemma tokens
(teacher's per-row counts; perception rows from the first run's), median 9,899, p95 17,177, max 39,667.

## Step 1: memory (max_length)

`stress`: the 16 longest rows that fit the length, the run's recipe (LoRA r32/a64 incl. native expert LoRA, ep1,
ZeRO-3, batch 1, gradient checkpointing), 6 steps; peak per GPU from nvidia-smi.

| GPUs | max_length | result |
|---|---|---|
| 4x H100 | 32,768 | OOM at the loss: 54.2 GB allocated, the fp32 upcast of one row's logits needs 31.4 GiB more |
| 4x H100 | 28,672 | OOM at the loss, short by 0.7 GB (needs 27.7 GiB, 27.0 free) |
| **4x H100** | **24,576** | **fits: peak 77.0-77.6 GB, 8.54 s/step** |
| 2x H100 | 24,576 | OOM at the loss (needs 23.9 GiB, 19.5 free) |
| 2x H100 | 20,480 | runs, peak 80.9 GB (the whole card): no margin |

Halo turns the fused loss off for the `gemma4` multimodal wrapper, so each rank holds a row's full 262k-vocabulary
logits in bf16 and in fp32 (~1.5 MB per token, ~50 GB at 32k). ZeRO-3 only shards weights and optimizer state, so no
GPU count reaches 32k; that would need the fused/chunked head loss through the wrapper (`halo/**`, not done).
**Chosen: 4x H100 at 24,576**, dropping 279 rows (1.2 %, 8.1M tokens; all 12-20 turns: 12: 2, 13: 6, 14: 39,
15: 51, 16: 51, 17: 40, 18: 34, 19: 30, 20: 26; scratch 215, student 55, goal 5, bottle 4). 22,269 rows kept,
21,151 train / 1,118 validation rows (5 % of episodes held out).

## Step 2: training

One epoch from base Gemma on `abc-gv6` (a3-highgpu-4g spot, europe-west2-c, no preemption): 2,644 steps of 8 rows
(4 GPUs x accumulation 2), the first run's recipe (LoRA r32/a64 on q/k/v/o + native expert LoRA, lr 1e-4 cosine,
warmup 10, gradient checkpointing, ZeRO-3), max_length 24,576. Job 21,069 s (5 h 51 min) including load and 11 eval
passes, ~6-7 s/step. Peak 79.4-81.1 GB per GPU (nvidia-smi): essentially full, no OOM. Eval loss (1,118 held-out
rows) 0.1401 (250) → 0.1207 (500) → 0.1155 (750) → 0.1113 (1,000) → 0.1072 (1,250) → 0.1052 (1,500) → 0.1037 (1,750)
→ 0.1012 (2,000) → 0.0981 (2,250) → 0.0971 (2,500) → 0.0970 (2,644). Checkpoints (adapter + optimizer) 250…2644 in
`gs://abc-gv6-ckpt-0`.

## Step 3: evaluation (final adapter = step 2644)

Same fixed rows as the first run (reach seed 1602 x 100, touch/grasp_lift seed 1603 x 32, 42 full-task rows seed 1604;
sha256 checked), 8 samples, unaided, contract v3, our Gemma template, merged adapter on Halo's vLLM image, one H100
per server. Deployment mode = `end_on_success: false` (only done() or the silent cap ends an episode); cap 20 served
at 64k context. Paired differences on shared rows, 95 % row bootstrap. Commands: `gemma-warm/run.sh prepare step2644`,
then on four GPUs at once `eval step2644 …` with `GPU`/`PORT` and `TAG=-deploy7 DEPLOY=1 MAX_TURNS=7` /
`TAG=-deploy20 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536`; tables: `bash abc-halo/experiments/gemma-v6/analyze.sh`
(`results/`). w1 = the first run's step 2678.

**Headline, deployment mode at cap 20:**

| suite | w1 final pass | **v6 final pass** | Δ paired [95 %] | pass at any point w1 → v6 | success-claim precision w1 → v6 | reached then left (of reached) w1 → v6 | turns w1 → v6 |
|---|---|---|---|---|---|---|---|
| reach (800) | 0.497 | **0.620** [0.546, 0.691] | **+0.122 [+0.061, +0.185]** | 0.711 → 0.726 (+0.015 [−0.030, +0.064]) | **0.56 → 0.62** | 0.30 → 0.15 | 7.3 → 6.0 |
| touch + grasp_lift (256) | 0.574 | 0.594 [0.469, 0.711] | +0.020 [−0.062, +0.102] | 0.668 → 0.664 | 0.73 → 0.71 | 0.14 → 0.11 | 9.4 → 8.8 |
| full tasks (336) | 0.057 | **0.021** [0.006, 0.042] | **−0.036 [−0.068, −0.006]** | 0.098 → 0.021 (−0.077 [−0.125, −0.033]) | 0.14 → 0.11 | 0.42 → 0.00 | 12.1 → 14.9 |

Cap 7, deployment mode: reach 0.575 → 0.603 (+0.028 [−0.028, +0.085]), claim precision 0.56 → 0.62, done() rate
0.55 → 0.92; touch/grasp 0.539 → 0.520 (−0.020 [−0.102, +0.059]); full 0.060 → 0.009 (−0.051 [−0.098, −0.012]).
v6 cap 20 − cap 7: reach +0.017 [−0.019, +0.052], touch/grasp +0.074 [−0.004, +0.152] (pass at any point +0.098
[+0.031, +0.168]), full +0.012 [−0.006, +0.030]: more turns no longer hurt (w1: reach −0.077). The detector's share
(v6 deploy cap 7 − v6 standard): reach −0.006 [−0.051, +0.040], touch/grasp −0.004, full 0.000.

**Standard eval** (detector on, cap 7; for comparability): reach 0.619 → 0.609 (−0.010 [−0.062, +0.042]); touch/grasp
0.570 → 0.523 (−0.047 [−0.125, +0.031]); full 0.051 → **0.009 (−0.042 [−0.086, −0.006])**, valid-cell rate 0.94 on full
tasks (1.00 elsewhere).

**Mid checkpoint (step 1250):** standard reach 0.446, touch/grasp 0.426, full 0.024; deployment cap 20 reach 0.432
(vs w1 step2678 −0.065 [−0.139, +0.008]), pass at any point 0.568, claim precision 0.44, no give-ups at all. The stop
was learnt in the second half of the epoch.

**Judged eval** (seed 1, 200 episodes, 0 invalid, merged checkpoint, 966 s on one H100): **0.53**, mean reward 0.678
(w1 0.535 / 0.693); fixed eval set 0.67 (w1 0.61), fresh eval 0.50 (0.58), fresh held-out 0.28 (0.34). Not paired: the
first run's per-item judged results were deleted locally to save disk.

**Check-turn probe** (percept's, the 470 matched states, 9 variants; `probe_paired.py`, `results/probe-vs-w1.md`):

| on shared states | w1 | v6 | v6 − w1 [95 %] |
|---|---|---|---|
| grasp-point error, single turn / in history (median, grid units) | 9.1 / 9.4 | 10.6 / 12.0 | +1.5 [+0.5, +2.2] / +2.6 [+1.4, +3.7] |
| target error in history | 3.1 | 12.0 | +8.9 [+5.3, +12.4] |
| check cell offset (h-full) error / right direction (262 states both parsed) | 13.4 / 0.73 | 15.6 / 0.73 | +2.2 [−0.1, +5.2] / +0.00 [−0.07, +0.07] |
| swap: answer moves with the previous / another scene's image | 94 / 139 | 88 / 115 | −6 [−16, +3] / −24 [−52, −3] |

v6 reads slightly worse (a few grid units) but still from the current image; the swap answer is nearer the donor's
truth 0.49 of the time (w1 0.59).

## Step 4: how it stops now (12 deployment-mode episodes read, cap 20)

- **Reach: the stop is a code branch on its own measurement.** Each check turn re-reads the grasp point in the latest
  image, keeps the target's reading from an earlier clear view ("the gripper now hides most of the bottle, so I keep
  the reading from the earlier, separated view"), refits the map over all logged pairs and computes the remaining
  offset in cm; under the stage's threshold (1.5-2.5 cm) the cell calls `done("… measured error 0.9 cm in the last
  image")`, otherwise it corrects and looks again (one episode wrote the done() branch, missed the threshold, corrected
  once more, then stopped). Right stops end 1.5-1.6 cm from the target.
- **Wrong reach claims are confident and far:** 17.5 and 19.4 cm off with "measured error 1.5 / 0.7 cm". The error is
  computed against the target reading carried from turn 1-2; when that reading (or the map) is wrong, every later check
  agrees with itself. Reached-then-left episodes passed through the goal while correcting and stopped 4-8 cm away.
- **It never gives up on reach** (0 of 798 reach stops admit failure), so every reach error is a false claim. On
  touch/grasp 5 of 218 stops are give-ups; on full tasks 129 of 167 (2 of those 129 actually pass).
- **Full tasks:** passes end with a stated check of the image ("The object reads (758, 418), inside the far side of
  the table (551, 332)-(795, 760) in the last image"). Wrong stops are mostly honest give-ups with a reading ("the
  cupcake rests 3.7 cm from the goal"; "the fingers closed to 1.2 mm: the object slipped out"); one pass ended with
  "Not completed: the lemon rests 10.9 cm from the goal" (a false give-up). Half the full episodes (165/336) hit the
  cap in a **non-converging grasp loop**: "Its top centre is (x, y) from the gripper tip … under 1.5 cm I close,
  otherwise correct" for 15+ turns while the offset drifts ((2, 3) → (24, 17); (10, 33) → (52, 61)), never closing;
  one restarted its whole probe at turn 14.

## Cost (catalogue, spot)

| item | time | cost |
|---|---|---|
| `abc-gv6` a3-highgpu-4g ($12.89/h): data copy, 6 memory tests, training, final evals | ~9.1 h | $117.58 |
| `abc-gv6-eval` a3-highgpu-1g ($3.22/h): mid evals, judged eval, probe (plus one VM lost at setup) | ~5.2 h | $16.78 |
| **total** | | **$134.36** (cap $250) |
