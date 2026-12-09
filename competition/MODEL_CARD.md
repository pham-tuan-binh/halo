---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
datasets:
  - binhpham/abc-code-as-policy
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - robotics
  - code-as-policy
  - halo
  - white-circle-halo-competition
---

<!-- Draft of the Hugging Face model card. Copy it to the model repo's README.md when the checkpoint is published.
Everything that changes with the final checkpoint is between the FINAL-MODEL markers: the name, the training line
and the result table. Today it describes one-3980 (gs://abc-one-ckpt-0/checkpoint-3980). Sources of each number:
abc-halo/experiments/one/README.md, abc-halo/experiments/one/results/analysis.md and
abc-halo/experiments/one/results/judged-step3980-seed1/judged.json. -->

# Gemma-4-26B-A4B that controls two robot arms by writing Python

This model drives the two arms of the ABC-Sim robot simulator (MuJoCo) by writing code. It is
`google/gemma-4-26B-A4B-it` post-trained with [Halo](https://github.com/whitecircle/halo) for the White Circle Halo
Competition (post-training track).

Each turn the model sees a top camera image of a table, the robot state and a task, for example "pick up the bottle
farthest from the robot and hold it in the air". It answers with a short plan and one Python cell against a small robot
SDK: look through a camera, read the robot state, move an arm, open or close a gripper, call `done()`. The cell runs,
and the model then sees what it printed and new camera images, and writes the next cell. It works unaided: no markers
on the fingers, no helper that reports where the gripper is in the image, no turn count, and nothing that tells it
whether it has succeeded. It has to check with its own eyes and decide when to stop.

Writeup: TODO(lead): the writeup's address on the Hugging Face Space or Lovable.
Code: TODO(lead): the branch of the public fork https://github.com/pham-tuan-binh/halo that holds the final code.

<!-- FINAL-MODEL: begin -->
## This checkpoint: `one-3980`

The last step of the supervised fine-tuning run `one`, with its LoRA adapter merged into the base weights. The merged
weights are what you serve: vLLM cannot load Halo's expert LoRA as an adapter.

- Base model: `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
- Data: the `sft` config of [`binhpham/abc-code-as-policy`](https://huggingface.co/datasets/binhpham/abc-code-as-policy),
  31,838 training and 1,721 validation rows used, from one scripted teacher in the simulator. No model generated any row.
- Training: Halo's `scripts/training/sft.py`, LoRA rank 32, alpha 64 on the attention projections plus Halo's native
  expert LoRA, learning rate 1e-4 with a cosine schedule, 8 rows per optimizer step, one epoch (3,980 steps),
  `max_length` 24,576, ZeRO-3 on 4 H100 80 GB, seed 0. Final validation loss 0.0743 (step 3,500, the last logged).
- Config: `abc-halo/configs/sft-image-lora.yaml` in the public fork, launched by `abc-halo/experiments/one/one.sky.yaml`.

### Results

Success rate: the fraction of episodes whose final state passes the task's own evaluator. Fixed rows are fixed task and
seed pairs, run 8 times each. "Deployment mode" means only the model's `done()`, a silent turn cap or the physics budget
ends an episode; "success check on" means the episode also ends as soon as the task passes.

| Eval | Base model | This checkpoint |
|---|---|---|
| Judged eval, seed 1, 200 reach items (cap 20, success check on) | not measured on this setting yet | 0.57 |
| — of which 50 fresh held-out items | not measured yet | 0.44 |
| Fixed rows, success check on, cap 7: reach, 100 rows | 0.046 | 0.579 |
| Fixed rows, success check on, cap 7: touch + grasp_lift, 32 rows | 0.086 | 0.523 |
| Fixed rows, success check on, cap 7: full tasks, 42 rows | 0.0 | 0.045 |
| Fixed rows, deployment mode, cap 20: reach | not measured | 0.624 |
| Fixed rows, deployment mode, cap 20: touch + grasp_lift | not measured | 0.543 |
| Fixed rows, deployment mode, cap 20: grasp_lift alone, 15 rows | not measured | 0.325 |
| Fixed rows, deployment mode, cap 20: full tasks | not measured | 0.113 |

General abilities, 100 text items per category scored by code (IFEval, MMLU, GSM8K and BFCL items), base → this
checkpoint: instruction following 0.88 → 0.88, knowledge 0.82 → 0.84, math 0.93 → 0.95, tool use 0.94 → 0.93. No
category drops beyond its interval.

TODO(result): the judged eval at 3 seeds for the base model and this checkpoint.
<!-- FINAL-MODEL: end -->

## How to use it

The model expects the `abc_code` harness: the SDK description in the system turn, camera images as image parts, and
the reply format "short plan, then one fenced Python cell". Serve the merged weights with Halo's vLLM image and our chat
template `abc-halo/templates/gemma4-image-nothink.jinja` (thinking off, no reasoning parser), with up to 24 images per
prompt and 65,536 tokens of context. The evaluation command, from a checkout of the public fork on one H100:

```bash
python abc-halo/run.py judged-eval --model <this repo> --chat-template abc-halo/templates/gemma4-image-nothink.jinja \
    --reasoning-parser '' --seed 1
```

## Intended use and limits

- For research on vision-language models that act through code, in simulation. It has not been tested on a real
  robot arm; do not run it on hardware without your own safety limits.
- Trained and tested only on ABC-Sim's two YAM arms, its tasks and its cameras.
- Grasping is its weakest skill: grasp_lift scores below reach and touch in the table above.
- The teacher had no full-task policy for handover and spelling, so those tasks were trained from their parts only.
- It can claim success while the task has failed. In deployment mode, check the final state yourself.

## Licence and attribution

Apache-2.0, the licence of the base model (Gemma 4 licence terms: https://ai.google.dev/gemma/docs/gemma_4_license).
Trained with Halo (White Circle). The simulator, scenes, objects, tasks and success checks are ABC-Sim
(`amazon-far/abc`, Apache-2.0), run with MuJoCo (Apache-2.0).
