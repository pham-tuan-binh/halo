# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it, revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52
- Final checkpoint: `one-3980`, the last step of the SFT run `one`, merged into the base weights for serving.
  TODO(result): the RL long run's checkpoint instead, if it beats `one-3980`; then this line and the result table change.
- Checkpoint repo: TODO(result): the Hugging Face repo id once published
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

- TODO(result): the RL long run's result, started from `one-3980`.

## Result

Every number below is in `result.points` of `submission.yaml`; the files are in `abc-halo/experiments/one/results`.
Success rate, fraction of episodes, `one-3980` against the base model where both were measured the same way.

| Eval | Base model | `one-3980` |
|---|---|---|
| Judged eval, cap-20 contract, mean of seeds 1, 2, 3 (200 items each) | 0.0533 (0.070, 0.035, 0.055) | 0.5217 (0.570, 0.515, 0.480) |
| Judged eval, paired `one-3980` − base, 600 items (3 seeds × 200), 95 % interval | | +0.468 [+0.427, +0.512] |
| Judged eval, 3 seeds: the 100 fixed items / 50 fresh eval / 50 fresh held-out, per seed averaged | 0.057 / 0.047 / 0.053 | 0.563 / 0.520 / 0.440 |
| Fixed rows, success check on, cap 7: reach, 100 rows x 8 | 0.046 | 0.579 |
| Fixed rows, success check on, cap 7: touch + grasp_lift, 32 rows x 8 | 0.086 | 0.523 |
| Fixed rows, success check on, cap 7: full tasks, 42 rows x 8 | 0.0 | 0.045 |
| Fixed rows, deployment mode, cap 20: reach | not measured | 0.624 |
| Fixed rows, deployment mode, cap 20: touch + grasp_lift | not measured | 0.543 |
| Fixed rows, deployment mode, cap 20: grasp_lift alone, 15 rows x 8 | not measured | 0.325 |
| Fixed rows, deployment mode, cap 20: full tasks | not measured | 0.113 |
| General check: instruction following, knowledge, math, tool use, 100 items each | 0.88, 0.82, 0.93, 0.94 | 0.88, 0.84, 0.95, 0.93 |

- Judged eval at 3 seeds: `abc-halo/experiments/one/results/judged3-base-one.md` (per seed, per part, wall time, run
  records). 0 invalid episodes in all six runs.
- TODO(result): the base model in deployment mode at cap 20 on the fixed rows, for a like-for-like comparison.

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
sky jobs launch -n abc-ggrpo-long abc-halo/experiments/gemma-rl/gemma-rl.sky.yaml --use-spot -d \
    --env STEP="pipeline long" --env START=<sft name> --env START_CKPT=<sft checkpoint>   # 3. GRPO
python abc-halo/run.py judged-eval --model google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --seed 1
python abc-halo/run.py judged-eval --model <our checkpoint> --chat-template abc-halo/templates/gemma4-image-nothink.jinja \
    --reasoning-parser '' --seed 1                                            # 4. the eval, base and ours
python3 abc-halo/general_check/run.py run --base-url http://127.0.0.1:8000/v1 --model <served id> --out <dir>   # 5.
```

- Step 2 is `finetune.command`; it reads the published dataset, so it needs no access to our buckets (the data stage
  rebuilds the rows and images the trainer reads and checks their sha256).
- Halo's GRPO CPU tests (`pytest -m cpu tests/cpu/grpo`, in the public Halo image) pass on `base_commit`; on this
  commit some fail because their stand-in trainers predate our image-row change. TODO(lead): apply the test-only
  patch `abc-halo/learnings/grpo-tests-image-rows.patch`, after which the whole suite passes.
- Our change to Halo runs on the public image without a rebuild: launch from this checkout with `whitehalo shell`,
  which mounts it at `/workspace`, so Halo is imported from the checkout. The judged eval does not use the change.
- TODO(result): the checkpoint repo for step 4, the GRPO start for step 3, and the minutes each stage took.

## What it builds on

- TODO(lead): published work this reuses, the `builds_on` list, named by the participant.

## Limits

Simulation only (ABC-Sim). The teacher has no full-task policy for handover and spell, so those families have rung
demonstrations only. The judged eval scores the reach_above and reach rungs; the full tasks are scored by the
fixed-row suites. Grasping is the weakest rung: grasp_lift is lower than reach and touch in the table above.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pham-tuan-binh, 2026-12-03
