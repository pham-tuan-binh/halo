# selfwin phase 2: SFT data and training

All times UTC (`date -u`).

## Command

    sky jobs launch -y -n selfwin-sft abc-halo/experiments/selfwin/sft.sky.yaml   # runs experiments/selfwin/sft.sh

Job 44 (job 43 failed at the teacher-image copy, see below). Code at `work` 38c5f68b. 4xH100 spot a3-highgpu-4g,
europe-west2-b ($12.89/h), launched 07:11 Dec 11, 8 h hard stop in the launch settings, managed job.

## Rollouts summarised (rows.py over all 37 chunks + pilot; `phase1-rows.json`)

Deployment mode (`configs/signal-v3-cap20-deploy.yaml`), 18,926 episodes.

| rung | episodes | win (done() and settled) | ever success | ended by cap | turns mean |
|---|---|---|---|---|---|
| all | 18,926 | 0.553 | 0.654 | 1,279 | 7.33 |
| reach | 6,523 | 0.577 | 0.659 | 50 | 6.12 |
| reach_above | 7,256 | 0.582 | 0.720 | 39 | 6.04 |
| touch | 2,039 | 0.655 | 0.748 | 227 | 7.69 |
| grasp_lift | 1,700 | 0.535 | 0.554 | 395 | 11.68 |
| carry_to | 1,408 | 0.170 | 0.274 | 568 | 13.76 |

Physics-budget ends: 2. Mean turns of wins 6.19. Median turns of wins (the cut): reach 6, reach_above 6, touch 6,
grasp_lift 8, carry_to 8.

Drops: settled check fails 8,437; not ended by the model's done() 21; a non-ok cell 2; over the rung's median turns
2,126. Published checks (wording, privileged numbers, band, contamination, 13-gram, secrets, images, tokens): 0 dropped.
Same instruction text as an eval prompt on another scene: 6,455 rows, reported not dropped (as the published check).

Rows kept: 8,340 (reach_above 3,491, reach 2,964, touch 1,094, grasp_lift 671, carry_to 120; clutter 1,656,
relative 2,233, bottles 1,417, spell 1,097, handover 1,937). Max tokens 15,862.

## Mix (mix.py --per-win 0.5 --seed 0; `phase2-mix.json`)

Teacher train.jsonl sha256 48adedc9… (= published `sft` split at 573899af). 4,170 teacher rows stratified over
(kind, rung, family): episode 2,115, perception 1,302, wrist_question 623, negative_prefix 86, empty_close_prefix 44.
Total 12,510 rows, train.jsonl sha256 0310dccfc475e73ecaae17e8827a1d0cf4b600224d3cb6a448dd80072ec4c7ca.
Tokens: wins 96.1 M, teacher 37.5 M. Prep at max_length 24,576 kept 12,510, dropped 0. Split (seed 0, val 5%):
11,885 train, 625 eval.

## Training

Start `gs://abc-one-ckpt-0/selfwin/merged-rl70` (RL step 70 merged into one-3980). Fresh LoRA r32, lr 5e-5 cosine,
8 rows/step (4 GPUs x grad-accum 2), max_length 24,576, seed 0, one epoch = 1,486 steps, save every 250 to
gs://abc-selfwin-ckpt-0. Started 07:47; 6.5 s/step at step 19, projecting about 2 h 40 m. First logged losses
0.030-0.065 (token accuracy 0.98): the wins are the model's own text.

## Failed attempt

Job 43 (europe-west2-b, 25 m, about $5.4): teacher image copy failed on DNS errors for iamcredentials.googleapis.com
across 32 parallel copies. sft.sh now copies in rounds driven by a missing-image check, 16 parallel.

## Final checkpoint (job 45)

Job 44 trained all 1,486 steps (train rc=0, 10:52) but ended 141 (SIGPIPE on its last log line) before the cached
bucket mount had uploaded checkpoint-1486: only 4 small files reached the bucket. Job 45 (work 141dc5df, europe-west2-b,
1 h 9 m, about $15) resumed from the complete checkpoint-1250 (optimizer, scheduler and RNG state restored), trained
steps 1,251-1,486 (11:29-12:06), and copied checkpoint-1486 to the bucket with `gcloud storage rsync`, sizes checked:
18 files, mismatch {}. Job 44: 3 h 41 m x $12.89 = about $47.5. Training logs: gs://abc-selfwin-ckpt-0/logs/.
