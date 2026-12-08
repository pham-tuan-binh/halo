# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it, revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52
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
`halo/environments/episodes/image_parts.py`, with CPU tests. A short positive control from an SFT adapter raised the fixed-row pass rate at the evaluation
temperature, with a paired interval above zero; the training reward at training temperature did not show it.

- TODO(result): which adapter is final, run `one`'s SFT adapter or the RL long run on top of it, and the RL long run's result.

## Result

- TODO(result): judged eval, base model vs ours, success rate over 3 seeds: `result.baseline` and `result.value`.
- TODO(result): the fixed-row suites, deployment mode, silent 20-turn cap: reach, touch and grasp_lift, full tasks.
- TODO(result): the general check, base vs ours: instruction following, knowledge, math, tool use.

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
    --env ROWS_SRC=<rows> --env TRAIN_SHA=<sha256> --env VAL_SHA=<sha256> --env IMG_SRC=<images> --env ROW_PREFIX=<prefix>
                                                                              # 2. SFT, merge, evals (4x H100, spot)
sky jobs launch -n abc-ggrpo-long abc-halo/experiments/gemma-rl/gemma-rl.sky.yaml --use-spot -d \
    --env STEP="pipeline long" --env START=<sft name> --env START_CKPT=<sft checkpoint>   # 3. GRPO
python abc-halo/run.py judged-eval --model google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --seed 1
python abc-halo/run.py judged-eval --model <our checkpoint> --chat-template abc-halo/templates/gemma4-image-nothink.jinja \
    --reasoning-parser '' --seed 1                                            # 4. the eval, base and ours
python3 abc-halo/general_check/run.py run --base-url http://127.0.0.1:8000/v1 --model <served id> --out <dir>   # 5.
```

- TODO(result): the checkpoint repo for step 4, the GRPO start for step 3, and the minutes each stage took.

## What it builds on

- TODO(lead): published work this reuses, the `builds_on` list, named by the participant.

## Limits

Simulation only (ABC-Sim). The teacher has no full-task policy for handover and spell, so those families have rung
demonstrations only. The judged eval scores the reach_above and reach rungs; the full tasks are scored by the
fixed-row suites.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pham-tuan-binh, 2026-12-03
