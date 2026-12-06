# gemma-v6c: third Gemma-4-26B-A4B warm start (teacher's mix v6c)

Agent `smoke27`, 2026-12-06. Same recipe and layout as `../gemma-v6/` (LoRA r32/a64 on q/k/v/o + native expert
LoRA, lr 1e-4 cosine, 8 rows/step on 4x H100 ZeRO-3, max_length 24,576, one epoch from base Gemma); only the mix
changes. Mix v6c (teacher's "MIX v6c READY" note, `infra/sft/build_v6b.sh`): full-task and grasp rows are
successes only (give-ups 13.9 % → 1.9 % of full-task rows), no grasp row with 6+ corrections before closing, reach
verify turns re-read the target as well as the gripper (1,097 rows start from a wrong turn-1 target reading, 912 catch
it), plus teacher-v5's successful full-task episodes replayed under v6's stop. 22,532 rows, 196.0M exact Gemma tokens,
all ≤ 24,576.

## Commands (from the checkout root)

```bash
Y=abc-halo/experiments/gemma-v6c/gemma-v6c.sky.yaml       # v6 spec + mounts v6b-reach, v6b-v5; own checkpoint bucket
sky launch -c abc-gv6c $Y --use-spot -i 20 --down -y --env NGPU=4 --env TRAIN_MAXLEN=24576 --env STEP=train
sky exec abc-gv6c $Y --env STEP="prepare step2675"        # eval rows + merged final adapter, once
X="--gpus H100:1"                                          # then four evals at once, one GPU each:
sky exec abc-gv6c $Y $X --env GPU=0 --env PORT=8000 --env STEP="eval step2675 main rungs2 full"
sky exec abc-gv6c $Y $X --env GPU=1 --env PORT=8001 --env TAG=-deploy7 --env DEPLOY=1 --env MAX_TURNS=7 \
    --env STEP="eval step2675 main rungs2 full"
sky exec abc-gv6c $Y $X --env GPU=2 --env PORT=8002 --env MAXLEN=65536 --env TAG=-deploy20 --env DEPLOY=1 \
    --env MAX_TURNS=20 --env STEP="eval step2675 main"
sky exec abc-gv6c $Y $X --env GPU=3 --env PORT=8003 --env MAXLEN=65536 --env TAG=-deploy20 --env DEPLOY=1 \
    --env MAX_TURNS=20 --env STEP="eval step2675 rungs2 full"
J=abc-halo/experiments/gemma-v6c/judged.sky.yaml           # paired judged evals, every per-item file kept
sky launch -c abc-gjudge $J --use-spot -i 20 --down -y --env CKPT=/home/gcpuser/ckpt-w1 \
    --env OUT=/home/gcpuser/scratch/abc-runs/judged-w1 --env STEP="judged step2678"
sky exec abc-gjudge $J --env CKPT=/home/gcpuser/ckpt-v6 --env OUT=/home/gcpuser/scratch/abc-runs/judged-v6 \
    --env STEP="judged step2644"                           # likewise judged-v6c / step2675, and "percept step2675"
python3 abc-halo/experiments/gemma-v6c/compare.py --v6c-step 2675 --json ... > results/compare.md
```

## Paired judged re-runs (step 2678 and v6)

The earlier judged runs of step 2678 and v6 step 2644 had lost some per-item shard files to a disk clean-up, so both
were re-run on the same 200 items (seed 1) with every file kept (`abc-halo/runs/gemma-v6c/judged-*/`, git-ignored;
compact per-item outcomes in `results/judged-items.jsonl`). Re-run results: step 2678 **0.545** (mean reward 0.676;
the first run gave 0.535), v6 **0.545** (0.670; first run 0.53). Sampling is at temperature 0.7, so two runs of one
adapter differ by about a point; the comparison below pairs items.
