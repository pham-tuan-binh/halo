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
and the result table. Today it describes selfwin step 1486 on long12 step 70 on one-3980. Sources of each number:
abc-halo/learnings/results-final.md and the files it names; earlier sources:
abc-halo/results/sft/analysis.md and
abc-halo/results/judged/judged-step3980-seed1/judged.json. -->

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

Writeup: TODO(lead): the writeup's address on the Hugging Face Space.
Code: TODO(lead): the branch of the public fork https://github.com/pham-tuan-binh/halo that holds the final code.

<!-- FINAL-MODEL: begin -->
## This checkpoint: `selfwin` step 1486

Three stages, all with Halo. Supervised fine-tuning gave the model `one-3980`. Halo's environmental GRPO then trained
a LoRA adapter on top of it for 70 steps in the simulator (`long12` step 70). A second, short supervised stage then
trained that model on its own successful episodes (`selfwin`). All three are merged into the base weights here: vLLM
cannot load Halo's expert LoRA as an adapter, so the merged weights are what you serve.

- Base model: `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
- **Stage 1, SFT (`one-3980`).** Data: the `sft` config of
  [`binhpham/abc-code-as-policy`](https://huggingface.co/datasets/binhpham/abc-code-as-policy), 31,838 training and
  1,721 validation rows used, from one scripted teacher in the simulator; no model generated any row. Halo's
  `scripts/training/sft.py`, LoRA rank 32, alpha 64 on the attention projections plus Halo's native expert LoRA,
  learning rate 1e-4 with a cosine schedule, 8 rows per optimizer step, one epoch (3,980 steps), `max_length` 24,576,
  ZeRO-3 on 4 H100 80 GB, seed 0. Config `abc-halo/configs/sft-image-lora.yaml`.
- **Stage 2, GRPO (`long12`, step 70).** Halo's environmental GRPO in the `abc_code` environment, starting from
  `one-3980`: LoRA rank 64, alpha 128 on q/k/v/o; DAPO loss, beta 0, groups of 8, 96 episodes a step on 8 H100 (6
  trainer ranks, 2 rollout servers); sampling temperature 1.0; learning rate 3e-6 with 10 warmup steps and a cosine
  schedule over a 90-step horizon, stopped at step 70. Episodes ended only by the model's `done()`, a silent 12-turn
  cap or the physics budget; the reward is the task's own success measure, read after the scene settles. Turn rows
  longer than 18,000 tokens (steps 1-5) and 15,500 tokens (steps 6-70) were left out of the loss. Config
  `abc-halo/configs/grpo-gemma4-rl-cap12.yaml`.
- **Stage 3, SFT on the model's own wins (`selfwin`, step 1486).** The stage 2 model played 18,926 episodes in
  deployment mode (only `done()`, a silent 20-turn cap or the physics budget ends an episode) on scenes that no eval,
  teacher episode or GRPO step had used. Of the 10,489 episodes that ended in a correct `done()`, the 8,340 at or under
  the median turn count of a win on their rung were kept and mixed with 4,170 rows of the stage 1 teacher data. A fresh
  LoRA of rank 32 on the merged stage 2 model, learning rate 5e-5, one epoch (1,486 steps) on 4 H100 80 GB. Config
  `abc-halo/configs/signal-v3-cap20-deploy.yaml` for the rollouts; `abc-halo/train/selfwin.sh` and scripts in `abc-halo/train/selfwin/`.

### Results

Success rate: the fraction of episodes whose final state passes the task's own evaluator.

**Judged eval** (the competition's metric): 200 reach items a seed (the same 100 fixed items, plus 50 fresh eval and
50 fresh held-out items drawn from the seed), silent 20-turn cap, the episode ends when the task passes, temperature
0.7, one sample per item; seeds 1, 2, 3.

| | Base model | After SFT (`one-3980`) | After GRPO (`long12` step 70) | This checkpoint |
|---|---|---|---|---|
| Seeds 1, 2, 3 | 0.070, 0.035, 0.055 | 0.570, 0.515, 0.480 | 0.595, 0.535, 0.565 | 0.630, 0.625, 0.600 |
| Mean | 0.0533 | 0.5217 | 0.5650 | **0.6183** |
| Fixed 100 / fresh eval 50 / fresh held-out 50, mean of seeds | 0.057 / 0.047 / 0.053 | 0.563 / 0.520 / 0.440 | 0.647 / 0.473 / 0.493 | 0.660 / 0.593 / 0.560 |

Paired over the same 600 items (95 % intervals): this checkpoint − base +0.565 (+0.525 to +0.605), on the fresh
held-out items +0.507 (+0.420 to +0.587). SFT − base +0.468 (+0.427 to +0.512). GRPO − SFT +0.043 (+0.002 to +0.088),
all of it on the 100 fixed items (+0.083, +0.020 to +0.150); on the fresh items the GRPO stage's change includes zero.
This checkpoint − GRPO +0.053 (+0.017 to +0.092): fixed +0.013 (−0.040 to +0.067), fresh eval +0.120 (+0.047 to
+0.200), fresh held-out +0.067 (−0.013 to +0.147).

**Fixed task rows in deployment mode** (only `done()`, a silent 20-turn cap or the physics budget ends an episode;
8 samples a row; paired by row; the last column is this checkpoint minus the GRPO stage):

| Rung (rows) | After SFT | After GRPO (`long12` step 70) | This checkpoint | This checkpoint − GRPO, 95 % interval |
|---|---|---|---|---|
| reach (50) | 0.593 | 0.647 | 0.650 | +0.003 (−0.062 to +0.060) |
| reach_above (50) | 0.652 | 0.632 | 0.767 | +0.135 (+0.072 to +0.203) |
| touch (17) | 0.706 | 0.750 | 0.801 | +0.051 (−0.015 to +0.125) |
| grasp_lift (15) | 0.317 | 0.425 | 0.475 | +0.050 (−0.067 to +0.167) |
| full tasks (42) | 0.116 | 0.155 | 0.167 | +0.012 (−0.030 to +0.057) |

Only reach_above moves beyond its interval for this checkpoint; no rung drops. GRPO − SFT on these rows: reach +0.055
(+0.005 to +0.102), reach_above −0.020 (−0.077 to +0.035), touch +0.044 (−0.088 to +0.162), grasp_lift +0.108 (+0.008 to
+0.217), full tasks +0.039 (+0.006 to +0.077).

The base model was not run in this setting. In standard mode at a 7-turn cap, on the same rows, base scored 0.046
(reach and reach_above), 0.086 (touch and grasp_lift) and 0.0 (full tasks), against 0.579, 0.523 and 0.045 after SFT.

General abilities, 100 text items per category scored by code (IFEval, MMLU, GSM8K and BFCL items), base → this
checkpoint: instruction following 0.88 → 0.89, knowledge 0.82 → 0.83, math 0.93 → 0.95, tool use 0.94 → 0.92
(−0.02, interval −0.05 to +0.00). No category drops beyond its interval.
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
- Grasping is its weakest skill: grasp_lift scores below reach and touch (table above).
- The teacher had no full-task policy for handover and spelling, so those tasks were trained from their parts only.
- It can claim success while the task has failed. In deployment mode, check the final state yourself.

## Licence and attribution

Apache-2.0, the licence of the base model (Gemma 4 licence terms: https://ai.google.dev/gemma/docs/gemma_4_license).
Trained with Halo (White Circle). The simulator, scenes, objects, tasks and success checks are ABC-Sim
(`amazon-far/abc`, Apache-2.0), run with MuJoCo (Apache-2.0).
