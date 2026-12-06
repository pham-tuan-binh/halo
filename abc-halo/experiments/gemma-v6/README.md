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
