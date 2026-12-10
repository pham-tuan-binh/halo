# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it, revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52
- Final checkpoint: the GRPO checkpoint `long12` step 70, a LoRA adapter on the SFT model `one-3980` (the last step of
  the SFT run `one`), both merged into the base weights for serving.
- Checkpoint repo: `binhpham/gemma-4-26B-A4B-abc-code-as-policy`, WAITING: not created yet.
- Best-use tracks: none
- Team lead: @pham-tuan-binh
- Branch of the public fork that holds the final code: TODO(lead): the branch name

## What changed and why

### The task

A vision-language model controls the two arms of the ABC-Sim robot simulator by writing code. Each
turn it writes one Python cell against a small robot SDK: look through a camera, read the robot state, move an
arm, open or close a gripper, call `done()`. The cell runs in a sandbox, and its printed output and the camera
images come back as the next turn. Tasks range from reaching an object to grasping, carrying, placing and handing
over objects. A model that can do this is a controller you can read and correct, line by line.

### The contract the model works under

Unaided: no painted markers and no helper that reports where the gripper
is; the model reads its own gripper from the images. No success detector at deployment: only the model's `done()`,
a silent turn cap or the physics budget ends an episode. No turn count anywhere the model reads. Every image of the
episode stays in its context.

### The data

A scripted teacher plays seeded episodes in the simulator. It sees the
simulator, but every turn states only what the images and the robot state show, and its cells compute from those
readings. `abc-halo/dataset/generate.sh` runs the stages from one config, `abc-halo/dataset/teacher.yaml`. It draws
scenes and plays them. It checks for leaks: no privileged number in any cell, a changed reading changes the action,
no seed shared with the eval. It keeps successes, and give-ups after a real attempt, by fixed rules. Then the rows
stage applies the current teacher's wording to the played plans, a revision without replay, cuts each kept episode
into one training row and adds single-image perception questions from the same frames. No model generated any row.

### A defect in the earlier data, fixed in the published data

Our earlier internal adapters (w1, v6e)
were trained on rows whose first move from a restored start used the object's true height, a number the model had
not seen. The current generator rises from the start pose instead, and its selection rejects any such number. The
dataset published at https://huggingface.co/datasets/binhpham/abc-code-as-policy is the corrected one.

### SFT

LoRA on the attention, and on the experts through Halo's native expert LoRA, one epoch from the base model with
Halo's `scripts/training/sft.py` under ZeRO-3. The config is `abc-halo/configs/sft-image-lora.yaml`, rendered per
model by `abc-halo/experiments/smoke27/models.sh`.

### RL

Halo's environmental GRPO in our `abc_code` environment, with Halo's reference recipe for this model; the
reward is how far the task's own evaluator moved from the reset state, read after the scene settles. Training on
image observations needed a change to Halo, now part of this submission: environmental GRPO builds image rows,
Gemma 4 included: `halo/trainers/grpo/environmental/turn_images.py` and
`halo/environments/episodes/image_parts.py`, with CPU tests. A second change keeps a round's image patches on the
host and moves only each scoring chunk's own patches to the GPU (`step_batch.py`, `turn_images.py`), so long image
episodes fit in memory; what is computed does not change. A short positive control from an SFT adapter raised the fixed-row pass rate at the evaluation
temperature, with a paired interval above zero; the training reward at training temperature did not show it.

The submitted run, `long12`, started from `one-3980` with Halo's reference values (learning rate 3e-6, cosine, groups
of 8, sampling temperature 1.0), a silent 12-turn cap in deployment mode, and the task mix weighted by the reward
variance measured on the start. It stopped at step 70.

## Result

Every number below is in `result.points` of `submission.yaml`. Files: `abc-halo/experiments/one/results` (judged eval,
general check) and `abc-halo/experiments/gemma-rl/results/long12-evals.md` (fixed rows); one page with every condition,
interval and source: `abc-halo/learnings/results-final.md`. Success rate, the fraction of episodes whose final state
passes the task's own evaluator.

| Judged eval, cap-20 contract, 200 items a seed | Base model | SFT `one-3980` | Final: GRPO step 70 |
|---|---|---|---|
| Seeds 1, 2, 3 | 0.070, 0.035, 0.055 | 0.570, 0.515, 0.480 | 0.595, 0.535, 0.565 |
| Mean of the three seeds | 0.0533 | | 0.565 |
| The 100 fixed items / 50 fresh eval / 50 fresh held-out, mean of seeds | 0.0567 / 0.0467 / 0.0533 | 0.5633 / 0.5200 / 0.4400 | 0.6467 / 0.4733 / 0.4933 |

The SFT stage makes the large gain, on every part, fresh held-out items included. The GRPO stage adds to it on the 100
fixed items, which its own mid-run evals watched; on the fresh items its difference from the SFT model is within
noise (paired intervals in `results-final.md`).

| Fixed rows, deployment mode, silent cap 20, 8 samples a row | GRPO start `one-3980` | Final: GRPO step 70 |
|---|---|---|
| reach, 50 rows | 0.593 | 0.647 |
| reach_above, 50 rows | 0.652 | 0.632 |
| touch, 17 rows | 0.706 | 0.750 |
| grasp_lift, 15 rows | 0.317 | 0.425 |
| full tasks, 42 rows | 0.116 | 0.155 |

| Fixed rows, success check on, cap 7, 8 samples a row | Base model | SFT `one-3980` |
|---|---|---|
| reach + reach_above, 100 rows | 0.046 | 0.579 |
| touch + grasp_lift, 32 rows | 0.086 | 0.523 |
| full tasks, 42 rows | 0.0 | 0.045 |

The base model was not run on the fixed rows at cap 20 or in deployment mode.

| General check, 100 items per category | Base model | Final: GRPO step 70 |
|---|---|---|
| instruction following, knowledge, math, tool use | 0.88, 0.82, 0.93, 0.94 | 0.89, 0.83, 0.95, 0.93 |

Conditions: as `result.conditions` in `submission.yaml`. The eval suites:
- Judged eval, `finetune.eval_command`: the 100 fixed reach_above / reach items plus fresh eval and held-out items
  drawn from `--seed`, on one H100. It installs nothing into the image and downloads what it needs to scratch.
- Fixed-row suites: reach, touch and grasp_lift, and the full tasks on fixed seeds, in deployment mode.
- General check, `abc-halo/general_check/`: fixed text items scored by code, base vs ours.

## How to reproduce

One command per stage, from the checkout root (paths of this commit).

```bash
bash abc-halo/dataset/generate.sh abc-halo/dataset/teacher.yaml OUT          # 1. the training set
sky jobs launch -n abc-one abc-halo/experiments/one/one.sky.yaml -y -d --env STEP=pipeline \
    --env ROWS_SRC=hf://datasets/binhpham/abc-code-as-policy@573899af241a6c0439f968f2708b1afebe813fea \
    --env TRAIN_SHA=d38f3b210f5717128fc6f714d1465599715fa886b9462f1aa1f4b847dcb8ea69 \
    --env VAL_SHA=513a955e19ed86caadfa86813dc419bac64aaec9457622a301c30b9e5eb68fc6 \
    --env CKPT_BUCKET=<your bucket>                                           # 2. SFT from the Hub data, merge, evals
sky jobs launch -n abc-ggrpo-long12 abc-halo/experiments/gemma-rl/gemma-rl-8x.sky.yaml --use-spot -d \
    --env STEP='pipeline long12' --env CONFIG=abc-halo/configs/grpo-gemma4-rl-cap12.yaml --env START=one-3980 \
    --env SFT_BUCKET=<your SFT bucket> --env START_CKPT=/home/gcpuser/scratch/sftckpt/checkpoint-3980 \
    --env POOL_MIX=reach=0.2,reach_above=0.2,touch=0.15,grasp_lift=0.2,carry_to=0.1,full=0.15 --env POOL_TAG=-c12 \
    --env STEPS=90 --env ROW_CAPS=15500 --env STOP_AT=70                     # 3. GRPO, 8x H100
python abc-halo/run.py judged-eval --model google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --seed 1
python abc-halo/run.py judged-eval --model <our checkpoint> --chat-template abc-halo/templates/gemma4-image-nothink.jinja \
    --reasoning-parser '' --seed 1                                            # 4. the eval, base and ours
python3 abc-halo/general_check/run.py run --base-url http://127.0.0.1:8000/v1 --model <served id> --out <dir>   # 5.
```

- Step 2 is `finetune.command`; it reads the published dataset, so it needs no access to our buckets (the data stage
  rebuilds the rows and images the trainer reads and checks their sha256).
- Steps 2 and 3 together are `finetune.command`. Step 3's settings are reconstructed from the team's run notes: the
  run itself trained steps 1-5 with an 18,000-token row cap before `ROW_CAPS=15500`, after running out of memory.
- Halo's GRPO CPU tests (`pytest -m cpu tests/cpu/grpo`, in the public Halo image) pass on `base_commit` and, with
  the stand-in trainers updated for our image-row change, on this commit.
- Our change to Halo runs on the public image without a rebuild: launch from this checkout with `whitehalo shell`,
  which mounts it at `/workspace`, so Halo is imported from the checkout. The judged eval does not use the change.
- WAITING: step 4's checkpoint repo. TODO(result): a cold run's minutes for step 4 (measured runs reused a server).

## What it builds on

- ABC-Sim, MuJoCo, Gemma 4, vLLM, and the general check's item sources, with versions: `builds_on` in `submission.yaml`.

## Limits

Simulation only (ABC-Sim). The teacher has no full-task policy for handover and spell, so those families have rung
demonstrations only. The judged eval scores the reach_above and reach rungs; the full tasks are scored by the
fixed-row suites. Grasping is the weakest rung, and on the two bottle tasks no model succeeded.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pham-tuan-binh, 2026-12-03
