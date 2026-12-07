# Environmental GRPO

## 1. GRPO from the base model learns nothing: the signal is too thin

- **Tried:** Qwen3.5-9B base, LoRA r32, image observations, reach rungs, 4 groups of 8 per step, lr 1e-5,
  beta 0.01, 50 steps (~1,600 episodes) on 1 trainer H100 + Halo's vLLM (ledger Q16;
  `abc-halo/experiments/grpo-pilot/`).
- **Happened:** fixed-row pooled pass 0.025 at the start, 0.025 / 0.028 / 0.018 at steps 20 / 40 / 50; every
  paired interval contains 0 (Δobjective at 50: −0.013 [−0.032, +0.007]). KL rose to 0.028: the policy moved,
  but not toward the target. The from-base trajectories still wrote guessed, rounded coordinates ("(850, 400)").
- **Why:** before any training, only 20 % of groups of 8 had reward variance, each from one lucky episode
  (ledger Q1); no rung was in the 20-80 % pass band (Q15). What variance there is comes from partial credit on a
  policy that cannot locate the target. Diverse reset states did not fix it either: only "near the goal" starts
  reach the band; every start that needs a grasp is near 0 (ledger Q19).
- **Rule:** no GRPO without a supervised warm start whose groups carry variance. Measure the share of groups
  with variance per task on the start policy before training, and weight the mix by it (`variance.py`).

## 2. GRPO from the 9B warm start did not move either, and the cause was mostly our deviations

- **Tried:** warm start step726 folded into the base, fresh LoRA, 24 steps at lr 3e-5; then 8 groups of 8,
  4-turn episodes, lr 5e-5, 4 trainer GPUs (ledger Q16 and its follow-up).
- **Happened:** 24 steps: reach_above 0.193 → 0.140 (Δ −0.052 [−0.105, −0.003]); KL only 0.005. The 4-turn run:
  reach_above 0.145 → 0.225 at step 20 (+0.080 [+0.027, +0.133]), but only because the policy stopped spending
  its last turn on `done()`; reach got slightly worse, valid cells fell 1.00 → 0.82, and the run collapsed after
  step ~33 (KL 1.161 over steps 33-37, pass 0.020 at step 36). Correction-turn readings stayed non-perceptual
  throughout (Spearman of estimated vs true offset near 0).
- **Why:** the pilot deviated from Halo's reference GRPO recipe on every stability knob: lr 17x the reference
  (5e-5 vs 3e-6), no IS trust region, top_p 0.95 (a cut the trust region reads as drift), beta 0.01, constant
  schedule (Board `[gemma-grpo] RL after SFT, DESIGN NOTE`). And policy gradient on a few hundred episodes does
  not fix readings that the SFT data taught wrong (see [teacher-data.md](teacher-data.md#1-correction-turns-were-blind-ask-for-absolutes-subtract-in-code)).
- **Rule:** start from the shipped reference recipe for the model and change only what the hardware forces, with
  the reason written next to each deviation.

## 3. A small LoRA update mostly vanishes when folded into bf16

- **Happened:** Halo folds the LoRA into the bf16 base at every weight sync. At checkpoint-10 (lr 1e-5) the true
  update was 1.6-2.4e-4 of the weight, below half a bf16 ulp for most elements: only 4-6 % of elements changed
  (Board `[grpo-pilot] step 10 of 60; FINDING`). The served policy realised 0.27-0.64 of the trainer's intended
  log-prob change in the first 4 steps of the warm run, then 0.71-0.89; an adapter served unmerged realised
  0.98-1.04 (ledger Q16, diagnostics).
- **Why it matters:** early in a low-lr run the rollout engine samples a policy closer to the base than the
  trainer's; and evaluating an adapter by merging it into bf16 can understate it.
- **Rule:** evaluate RL checkpoints served as a LoRA on the merged start (what the Gemma control does); measure
  the realised share once per new lr or rank. It was a lag, not what limited learning.

## 4. What made the Gemma control work

- **Tried:** w1-2678 merged as the start, Halo's reference recipe for exactly this model
  (`examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-code-contests-lora-ep1.yaml`): LoRA r64/a128 on
  q/k/v/o, lr 3e-6 cosine with warmup 10, DAPO, beta 0 with the IS bands as trust region, groups of 8, T 1.0 and
  top_p 1.0. Deviations: 32 episodes a step on 2 trainer ranks (96 in the reference), cosine horizon = run length,
  our image template, contract v3 with a silent cap 7, deployment-mode reward. 40 steps on touch + grasp_lift
  (`configs/grpo-gemma4-rl.yaml`, `experiments/gemma-rl/README.md`).
- **Happened:** setup readings in band for all 40 steps: log-ratio −0.0002 to −0.0018, at most 8 % of a step's
  trajectories masked, 0 skipped updates, parity 0.002 / 0.006 nats, exact resume after preemption. Fixed rows at
  T 0.7: 0.498 → 0.559 (+0.061 [+0.021, +0.104]); success-claim precision 0.63 → 0.86.
- **top_p:** the earlier Gemma smoke showed a log-ratio of −0.065 at Halo's default top_p 0.95; at top_p 1.0
  the control measured −0.001 with 0 masked trajectories, so the reference band [0.95, 1.05] needed no resize
  (Board `[gemma-grpo] RL: control running`).
- **Rule:** sample at T 1.0 and top_p 1.0 in training; size the IS band from a measured log-ratio at those
  settings; run a 40-step positive control with a paired fixed-row eval before any long run.

## 5. Temperature caveat: the training curve is not the verdict

- **Happened:** over the control's 40 steps the training reward on fresh rows fell from 0.549 (steps 1-5) to
  0.36-0.47 (steps 26-40), while the T 0.7 fixed-row pass rose. On the same fixed rows at T 1.0 the policy was
  unchanged: 0.475 → 0.455 (−0.020 [−0.059, +0.021]). The task mix explains −0.008 of the drop; the rest is row
  difficulty and sampling noise with 4-10 groups per cell (Board `[gemma-grpo] ANSWER: why the control's training
  reward fell`).
- **Why (likely, not proven):** RL sharpens the policy's mode, which shows at low temperature first.
- **Rule:** every number carries its temperature. Mid-run paired fixed-row evals at T 0.7 decide whether a run
  continues; the training reward does not.

## 6. Layout and throughput for Gemma image GRPO

- **Happened:** one trainer H100 runs out of memory by step 2 at contract-v3 row lengths; 2 trainer H100s
  (ZeRO-3, `--fsdp_reshard_after_forward=true`) + 1 server work (`experiments/gemma-grpo/README.md`). The
  control's first step took 770 s for 32 episodes (Board `[gemma-grpo] RL: control running`). On 8x H100
  (6 trainer ranks, 96 episodes a step) one server needed ~440 s per step against ~540 s of trainer work, so
  steps ran 646-678 s; the long-run plan gives GPU 7 to a second rollout server (Board `[gemma-grpo] 8x long run`).
- **Rule:** measure step time in a 3-step smoke on the final layout and project cost from it before launching.
