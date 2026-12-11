# Self-training on the model's own wins

## 1. Wins of the RL model, mixed with teacher rows, lift the judged score again

- **Tried:** RL step 70 played 18,926 new training scenes in deployment mode
  (`configs/signal-v3-cap20-deploy.yaml`: the success check does not end an episode). A win is an episode the model
  ended with done() that passes the task's settled check. The wins at or under each rung's median turn count became
  8,340 rows; 4,170 teacher rows were mixed in (0.5 per win), 12,510 rows in all. A fresh LoRA r32 was trained from
  the merged RL model at lr 5e-5 for one epoch, 1,486 steps (`abc-halo/results/selfwin/phase2-sft.md`).
- **Happened:** judged success over seeds 1-3 went from 0.5650 (step 70) to 0.6183. The paired difference is
  +0.053 [+0.013, +0.092] over 600 items; on fresh eval items +0.120 [+0.047, +0.193]. No general-check category
  dropped beyond its interval; the worst is tool, −0.02 [−0.05, +0.00] against base
  (`abc-halo/results/selfwin/phase3-eval.md`).
- **Why:** not established. The run changed three things at once against step 70: new scenes, the model's own
  short successful episodes as targets, and a second supervised pass with teacher rows.
- **Rule:** the pass rule was fixed before the evals ran: a paired interval above zero over seeds 1-3, no drop on
  fresh items, no general-check category down beyond its interval. Keep doing that.

## 2. What deployment mode costs

- **Happened:** in the 426-episode pilot the success check was met at some point in 0.624 of episodes, and 0.531
  ended as a win. The gap, 0.093, is episodes that went on after success and lost it, or called done() away from it.
  No episode that ran to the 20-turn cap passed the settled check (`abc-halo/results/selfwin/phase1-rollouts.md`).
- **Rule:** train on what deployment scores: the episode as the model ended it.

## 3. Failed tries on the way

- SFT job 43 failed in the teacher-image copy: a burst of token refreshes from many parallel copies failed DNS
  lookups. `train/selfwin/sft.sh` now copies in rounds and stops if images are still missing after them.
- SFT job 44 trained all 1,486 steps and ended before the cached bucket mount had uploaded `checkpoint-1486`; 4 small
  files reached the bucket. Job 45 trained steps 1,251-1,486 again and copied the final checkpoint with
  `gcloud storage rsync`, sizes checked (`abc-halo/results/selfwin/phase2-sft.md`). The script now does that
  copy itself.
- Eval job 50 failed building the fixed rows: the builder also read a study's `study.jsonl`, which the Dec 10
  history rewrite had removed from the tip. `evaluation/fixed_rows.sh` builds only the three files the evals read
  and checks their sha256 ([repository.md](repository.md)).
