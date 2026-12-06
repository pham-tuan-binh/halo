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

## Results: three adapters, paired (`results/compare.md`, `compare.json`, `judged-items.jsonl`)

Fixed rows (seeds 1602-1604, 8 samples each): reach 100 rows, touch + grasp_lift 32, full tasks 42. Deployment
mode (`end_on_success: false`), silent cap 20 is the headline; cap 7 secondary. 95 % intervals and paired
differences resample rows (2,000 draws). v6c's full-task deployment runs (cap 7 and cap 20) and its judged run were
redone on one-GPU VMs `abc-gv6c-a/-b` after a preemption (same merged weights, same rows).

| cap 20 deployment, final pass | w1 (2678) | v6 (2644) | v6c (2675) | v6c − w1 | v6c − v6 |
|---|---|---|---|---|---|
| reach | 0.497 | 0.620 | 0.550 | +0.053 [−0.011, +0.115] | −0.070 [−0.136, −0.006] |
| touch + grasp_lift | 0.574 | 0.594 | 0.605 | +0.031 [−0.086, +0.148] | +0.012 [−0.090, +0.113] |
| full tasks | 0.057 | 0.021 | 0.051 | −0.006 [−0.035, +0.025] | +0.030 [+0.009, +0.055] |
| judged eval, 200 items (seed 1, legacy pilot contract) | 0.545 | 0.545 | 0.490 | −0.055 [−0.140, +0.025] | −0.055 [−0.130, +0.025] |
| judged eval, 50 held-out items | 0.36 | 0.34 | 0.40 | +0.04 [−0.10, +0.18] | +0.06 [−0.10, +0.20] |

Full tasks at cap 20 (336 episodes each; v6c 334 valid): ran out all 20 turns w1 **98**, v6 **165**, v6c **154**;
success claims w1 100 (86 false), v6 38 (34 false), v6c 90 (74 false); give-ups w1 137, v6 129, v6c 88. Longest cap-20
prompt: w1 41,304, v6 39,465, v6c 43,651 tokens; 0 generation errors in 1,392 episodes each, so no episode was cut by
context length (served at 65,536). Per-family pass turns and ran-20 counts are in `results/compare.md`.

**Recommendation: submit w1 (step 2678).** At the cap-20 headline no difference between v6c and w1 is outside noise
on any suite; w1 has the highest judged score (0.545 vs 0.490, paired, interval crosses 0), and its full-task episodes
run out the 20 turns far less often (98 vs 154). v6 wins reach at cap 20 but loses full tasks significantly
(−0.036 [−0.068, −0.006] vs w1). This stands until v6d is measured on the same rows.

## Judged eval at cap 20 (w1)

`configs/signal-v3-cap20.yaml` (passed per run; default unchanged), seed 1, same 200 items, one H100: **0.550** (mean
reward 0.700; held-out 0.34); paired against the same adapter on the pilot contract +0.005 [−0.075, +0.075]. Wall time
1,061 s for the 200 episodes (`run.json`), plus ~13 min merge and ~3.5 min server start.

## The grasp loop at cap 20 (12 v6c episodes read: 10 full tasks, 2 per family, 1 capped + 1 not; 2 passes)

The loop is not gone; it changed shape. v6 hovered and never closed; v6c closes, misses, reopens and retries:
- **Close-miss-reopen from a stale target** (both bottle families, handover, put_relative): "The fingers closed to
  1.2 mm, so they hold nothing. Open, go back up and look again", 6 to 15 times per episode, each retry from the target
  reading of turn 1-2 ("the gripper now hides most of the bottle, so I keep the reading from the earlier, separated
  view (261, 357)"). The target reading is never re-taken, so the retries land in the same wrong place.
- **The same failing cell repeated**: one grab_from_clutter episode ran the cell that raises
  `IndexError` on `seen[8]` in 10+ turns without changing the code; one handover episode did the same with `log[13]`.
- **Unreachable-step loops**: "rejected as unreachable … a half step toward the goal" repeated.
- **False claims are confident readings**: 2 of the 4 non-capped failures stopped with "The named object reads (861,
  503), inside the box …" while failing; the 2 passes stopped with the same kind of stated check.
