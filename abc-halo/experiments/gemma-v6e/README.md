# gemma-v6e: fifth Gemma-4-26B-A4B warm start (frontier-astra's stage 2b: v6c base + teacher wrist recoveries)

Agent `smoke27`, 2026-12-07. Same recipe as v6c / v6d (LoRA r32/a64 on q/k/v/o + native expert LoRA, lr 1e-4 cosine,
8 rows/step on 4x H100 ZeRO-3, max_length 24,576, one epoch from base Gemma). Data: stage 2b
(`gs://abc-gwarm-data-c3-0/v6e-stage2b-55851a3a9815/{train,validation}.jsonl`, sha256 fcb34223… / b5e7fe8b…, report
`abc-halo/experiments/frontier/astra/v6c/STAGE-2B.md`), the explicit pair, 27,696 / 1,529 rows after prep's length
filter (1 row dropped), **rows shuffled after membership is fixed** (`SHUFFLE=1`: the source order put the image-heavy
v7w2 rows together and Halo's VLM map overflowed Arrow's 2 GB column). 3,462 steps, final eval loss 0.0906 (v6c 0.1037,
v6d 0.1065), peak 81 GB per GPU. Checkpoints: `gs://abc-gv6e-ckpt-0/stage2b/checkpoint-*` (final 3462).

```bash
Y=abc-halo/experiments/gemma-v6e/gemma-v6e.sky.yaml   # stage-1 spec; stage 2b passed by env as below
E="--env OUT=/home/gcpuser/scratch/abc-runs/gemma-v6e-s2b --env CKPT=/home/gcpuser/scratch/gwckpt/stage2b"
sky launch -c abc-gv6e $Y --use-spot -i 20 --down -y $E --env NGPU=4 --env TRAIN_MAXLEN=24576 --env SHUFFLE=1 \
    --env ROWS_FILE=<stage 2b train> --env VAL_FILE=<stage 2b validation> --env LINKS="<the 12 roots, + v7w2-scratch>" --env STEP=train
sky exec abc-gv6e $Y $E --env STEP="prepare step3462"   # then the four evals and "judged step3462" as for v6d
python3 abc-halo/experiments/gemma-v6e/analyze.py --v6e-step 3462 --json results/analysis.json > results/analysis.md
```

## Results (`results/analysis.md`)

Fixed rows (seeds 1602-1604 × 8 samples), paired, 95 % row bootstrap; deployment mode, silent cap 20.

| cap 20 deploy, final pass | w1 (2678) | v6c | v6d | **v6e (3462)** | v6e − w1 | v6e − v6c |
|---|---|---|---|---|---|---|
| reach (100 rows) | 0.497 | 0.550 | 0.328 | **0.589** | +0.091 [+0.025, +0.154] | +0.039 [−0.020, +0.102] |
| touch + grasp_lift (32) | 0.574 | 0.605 | 0.387 | **0.582** | +0.008 [−0.066, +0.086] | −0.023 [−0.148, +0.098] |
| full tasks (42) | 0.057 | 0.051 | 0.039 | **0.137** | +0.080 [+0.021, +0.143] | +0.086 [+0.024, +0.157] |
| judged 200 items, cap-20 contract | 0.550 | – | 0.330 | **0.520** | −0.030 [−0.115, +0.055] | – |
| judged 50 held-out, cap-20 contract | 0.34 | – | 0.30 | **0.38** | +0.04 [−0.12, +0.20] | – |

- **Full tasks, cap 20, by family (passes / ran out 20 turns, of 80; bottles of 48):** put_relative w1 8/16, v6c 6/33,
  **v6e 30/14**; clutter 8/24, 6/39, **15/39**; handover 3/23, 5/36, **1/29**; bottle_placement 0 everywhere (13 ran out
  for v6e); bottle_throw 0 (28). Ran out all 20 turns: w1 98, v6c 154, v6d 161, **v6e 123** of 336. Passing v6e
  episodes finish at turns 7-20 (median 10).
- **False success claims, full tasks:** w1 86 of 100, v6c 74 of 90, **v6e 59 of 81**. All suites v6e 440 of 1,080 (v6c
  497 of 1,108); bare `done('Holding …')` 86 (v6c 101).
- **AssertionError turns:** 0 of 9,140 (v6d 7.0 %). Longest cap-20 prompt 40,673 tokens; 0 generation errors.

### Wrist camera before closing (cap 20, trajectory files)

| | closing turns | after a wrist look | pre-close wrist decisions | called negative | called positive |
|---|---|---|---|---|---|
| full tasks, v6e | 499 | 220 (44 %) | 221 | **1** (then rose and re-read) | 218 |
| grasp_lift, v6e | 140 | 83 (59 %) | 83 | **0** | 83 |
| w1 / v6c (both groups) | | 0 | 0 | 0 | 0 |

v6e learned to look through the wrist camera before closing, but not to say no: 1 negative call in 304 decisions
(on the v7w2 grasp_lift rows of its training data the same classifier finds 237 negative of 2,009). Its positive calls are often wrong: on full tasks 144 of 241
closes after a positive call closed empty (97 held), about the same as closes without a look (109 held of 289); on
grasp_lift 78 of 108 held after a positive call against 40 of 79 without a look. So the recovery branch (negative →
rise → fresh top-view reading) is almost never exercised at eval; the full-task gain comes from put_relative and clutter.

## Recommendation

**Submit v6e (step 3462)** in place of w1: best at the cap-20 headline on reach (+0.091) and full tasks (+0.080, 2.4x
w1), tied on touch + grasp_lift, judged eval within noise of w1 (−0.03, held-out +0.04), no general-ability drop
(`abc-halo/general_check/`, worst −0.01 [−0.03, +0.00]).

## Cost

`abc-gv6e` a3-highgpu-4g spot in asia-south2 ($16.80/h): 15 h 18 min, **$256.93**, over the $220 cap by $36.93. About
3.5 h went before training: the stage-1 image copy into the region, the stage-1 → 2b switch, and two failed
preprocessing attempts (the Arrow overflow); then 8 h 54 min of training, then evals, the judged run and the base / v6e
general checks on the same VM. The w1 general check ran on its own 1x H100 spot VM: 38 min, $2.02.
