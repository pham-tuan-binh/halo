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

# Gemma-4-26B-A4B that uses two robot arms by writing Python

I spent two weeks post-training a VLM to go from 0 to 1 in using robots. This is the result:
`google/gemma-4-26B-A4B-it`, post-trained with [Halo](https://github.com/whitecircle/halo), driving the two arms of
the ABC-Sim simulator (MuJoCo) by writing code. On my main eval, reaching objects in scenes it never trained on, it
goes from 5% to 62% of tasks done.

Each turn the model sees a top camera image of a table, the robot state and a task, like "pick up the bottle farthest
from the robot and hold it in the air". It answers with a short plan and one Python cell against six tools: look
through a camera, read the robot state, move an arm, open or close a gripper, wait, call `done()`. The cell runs, the
model sees what it printed and new images, and writes the next cell. It gets no help beyond that. No markers on the
fingers, no helper that says where the gripper is in the image, no turn count. The camera isn't even calibrated, so
the model measures the map from image to table itself.

- Try it in the browser: [the Space](https://huggingface.co/spaces/binhpham/abc-code-as-policy), which also holds the writeup
- Code, with Docker: https://github.com/pham-tuan-binh/abc-code-as-policy
- Code, as submitted to the White Circle Halo Competition (post-training track): https://github.com/pham-tuan-binh/halo, branch `work`
- Dataset: [binhpham/abc-code-as-policy](https://huggingface.co/datasets/binhpham/abc-code-as-policy)

## How it was trained

Three stages, all with Halo.

1. **Warm start with SFT.** The base model can't reach anything, and RL can't teach a model that never wins. So a
   scripted teacher (plain Python, no VLM) shows it how first.
2. **Boost with RL.** Now that the model wins sometimes, GRPO has something to compare. It practises in the
   simulator and the reward is the task's own success measure.
3. **Boost with self win.** The model already knows how to win, just not every time. It plays a lot of new scenes,
   and I keep only the episodes where it said done and was right, then SFT on those.

All three are merged into the base weights here. vLLM can't load Halo's expert LoRA as an adapter, so the merged
weights are what you serve.

The details, for the people who want them:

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
  `abc-halo/configs/signal-v3-cap20-deploy.yaml` for the rollouts; scripts in `abc-halo/train/selfwin/`.

## Results

Success rate is the share of episodes whose final state passes the task's own check.

**The main eval**: reaching objects, 200 scenes per seed, seeds 1, 2 and 3, the same scenes for every model. None of
the scenes was trained on. 50 of the 200 are also out-of-distribution: task families the model never trained on
(lego sorting, dish rack, spelling blocks), or a harsher camera and lighting setup. 20 turns that the model isn't
told about, temperature 0.7, one try per scene. The episode ends when the model calls `done()` or the moment the
task passes.

| | Base model | After SFT | After SFT + RL | This checkpoint |
|---|---|---|---|---|
| Seeds 1, 2, 3 | 0.070, 0.035, 0.055 | 0.570, 0.515, 0.480 | 0.595, 0.535, 0.565 | 0.630, 0.625, 0.600 |
| Mean | 0.053 | 0.522 | 0.565 | **0.618** |
| Out-of-distribution scenes | 0.053 | 0.440 | 0.493 | 0.560 |

Is each step real, or luck? Compared scene by scene, with 95% intervals:

| Step | All scenes | Out-of-distribution scenes |
|---|---|---|
| SFT − base | +0.468 [+0.427, +0.512] | +0.387 [+0.300, +0.473] |
| RL − SFT | +0.043 [+0.002, +0.088] | +0.053 [−0.033, +0.140] |
| this checkpoint − RL | +0.053 [+0.017, +0.092] | +0.067 [−0.013, +0.147] |
| this checkpoint − base | +0.565 [+0.525, +0.605] | +0.507 [+0.420, +0.587] |

SFT does the heavy lifting. RL and self win each add about five points, and on the out-of-distribution scenes alone
neither of the two is sure.

**Rung by rung, the strict way**: here only `done()` ends an episode, so the model has to know when to stop. Same
scenes for every model, each one played 8 times, 20 turns.

| Rung (scenes) | After SFT | After SFT + RL | This checkpoint | This checkpoint − RL |
|---|---|---|---|---|
| reach (50) | 0.593 | 0.647 | 0.650 | +0.003 [−0.062, +0.060] |
| reach above (50) | 0.652 | 0.632 | 0.767 | +0.135 [+0.072, +0.203] |
| touch (17) | 0.706 | 0.750 | 0.801 | +0.051 [−0.015, +0.125] |
| grasp and lift (15) | 0.317 | 0.425 | 0.475 | +0.050 [−0.067, +0.167] |
| full tasks (42) | 0.116 | 0.155 | 0.167 | +0.012 [−0.030, +0.057] |

Only reach above moved for sure in the last stage, and nothing dropped. RL − SFT on the same scenes: reach +0.055
[+0.005, +0.102], reach above −0.020 [−0.077, +0.035], touch +0.044 [−0.088, +0.162], grasp and lift +0.108
[+0.008, +0.217], full tasks +0.039 [+0.006, +0.077].

The base model was not run in this setting. At a 7-turn cap with the task check ending the episode, on the same
scenes, base scored 0.046 (reach and reach above), 0.086 (touch and grasp and lift) and 0.0 (full tasks), against
0.579, 0.523 and 0.045 after SFT.

**Did it get dumber at everything else?** 400 questions that have nothing to do with robots, 100 per category,
scored by code. Base → this checkpoint: instructions (IFEval) 0.88 → 0.89, knowledge (MMLU) 0.82 → 0.83, maths
(GSM8K) 0.93 → 0.95, tool calls (BFCL) 0.94 → 0.92 (interval −0.05 to +0.00). No drop I can measure.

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
- Grasping is its weakest skill: grasp and lift scores below reach and touch (table above).
- The teacher had no full-task policy for handover and spelling, so those tasks were trained from their parts only.
- Its usual failure is saying done in the wrong place: it believes it is 1 cm away when it is 17 cm away. Check the
  final state yourself.

## Licence and attribution

Apache-2.0, the licence of the base model (Gemma 4 licence terms: https://ai.google.dev/gemma/docs/gemma_4_license).
Trained with Halo (White Circle). The simulator, scenes, objects, tasks and success checks are ABC-Sim
(`amazon-far/abc`, Apache-2.0), run with MuJoCo (Apache-2.0).
