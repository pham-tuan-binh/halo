# Image GRPO on Gemma-4-26B-A4B after SFT (agent gemma-grpo)

RL on `abc_code` image episodes from an SFT start, with Halo's environmental GRPO and our image-row patch
(`halo/trainers/grpo/environmental/turn_images.py`, Gemma 4 admitted in halo-private `81af2bbd`).

## Temperatures: read this first

Every number here carries the temperature it was sampled at.

- **Training** samples at **T 1.0, top_p 1.0**. These are Halo's reference values: the trainer and the engine score
  the same distribution, and the IS trust region reads no top-p cut as drift. Training rewards and the variance
  table are at T 1.0.
- **Evaluation** (fixed rows, judged eval) runs at **T 0.7** under rollout contract v3 (`signal-v3.yaml`, top_p at
  Halo's default 0.95). That is how every earlier number in this project was measured and how the model is
  deployed.
- The control's gain appears at T 0.7 and not at T 1.0 (below). Over the 40 steps, the training reward fell (on
  rows that change every step), while the T-0.7 fixed-row pass rose. **The mid-run paired fixed-row evals at T 0.7
  decide; the training curve does not.**

## Setup

- **Config:** `configs/grpo-gemma4-rl.yaml`, taken from Halo's recipe for this model
  (`examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-code-contests-lora-ep1.yaml`): LoRA r64/a128 on
  q/k/v/o, lr 3e-6 cosine with warmup 10, DAPO, beta 0 with the IS bands, groups of 8, batch std scaling with floor
  0.2, degenerate groups dropped, token mass balanced, prefetch on.
- **Deviations** (each with its reason) are tabled on the coordination board's design note. They are the batch
  (32 episodes on 2 trainer ranks against 96), the run length (cosine horizon = run length), our image chat
  template, and the 7-turn silent cap of contract v3.
- **Environment:** contract v3, unaided, **deployment mode** (`end_on_success: false`). Only done(), the silent cap
  or the physics budget ends an episode.
- **Reward:** the environment's settled improvement over the reset, in [0, 1]. A done() claim earns nothing.
- **Start:** an SFT adapter merged into base Gemma (`run.sh start`; `START`, `START_CKPT`).
- **Rows:** a train-split pool (generator seed 1641, screened). `contamination.py` refuses any overlap with the
  eval and held-out suites, the fixed eval rows, the bands, held-out tasks and the held-out perturbation. Mix
  weights are each task's share of groups with reward variance, measured on the start at T 1.0
  (`variance.py`).
- **Runs:** SkyPilot managed spot jobs (`gemma-rl.sky.yaml`, 4x H100: 2 trainers, server GPU 3, eval GPU 2;
  `gemma-rl-8x.sky.yaml`, 8x: 6 trainers, server GPU 6, eval GPU 7). `run.sh pipeline RUN` is idempotent: after a
  preemption the relaunch restores the pool, variance, evals and the newest checkpoint from `gs://abc-ggrpo-ckpt-0`.

## Positive control (w1-2678 start; touch + grasp_lift; reference config; 40 steps of a 200-step schedule)

Setup readings for all 40 steps:
- log-ratio −0.0002 to −0.0018;
- at most 8 % of one step's trajectories masked; 0 skipped updates;
- parity 0.002 / 0.006 nats;
- resume after preemption exact.

Curves: `results/control-curves.md`.

Fixed rows rungs2 (touch/grasp_lift, seed 1603, 32 rows x 16 samples, deployment cap 7), paired over rows:

| | start | step 40 | Δ [95 %] |
|---|---|---|---|
| final pass, **T 0.7** (contract v3) | 0.498 | 0.559 | **+0.061 [+0.021, +0.104]** |
| success-claim precision, T 0.7 | 0.63 | 0.86 | |
| final pass, **T 1.0** (training sampling) | 0.475 | 0.455 | −0.020 [−0.059, +0.021] |
| done() rate, T 1.0 | 0.52 | 0.49 | −0.033 [−0.076, +0.010] |

Training reward at T 1.0 on fresh rows went from 0.549 (steps 1-5) to 0.36-0.47 (steps 26-40). That is not
reproduced on fixed rows at T 1.0, and the task mix explains −0.008 of it. Tables: `results/control-*`.

## 8x smoke (6 ranks, 96 episodes a step)

- 1,104 / 678 / 646 s for steps 1 / 2 / 3; log-ratio about −0.001; at most 1.3 % masked; 59-64 GB per trainer rank.
- One rollout server needs ~440 s for 96 episodes against ~540 s of trainer work.
- Projected over the $750 cap for 120 steps, so the long run uses 4x (option B).
