# Picking the base model

## 1. Ask "can it see?" before anything else

- **Tried:** a single-turn pointing probe. 197 rendered scenes at 640x480 with known projections; the model names
  the pixel of an object or a gripper; one forward pass each (ledger Q14, `abc-halo/baseline-sample/probe/`).
- **Happened:** median error / share within 20 px on the named object: Gemma-4-26B-A4B 4.1 px / 0.77,
  Qwen3.6-35B-A3B 4.9 / 0.69, Qwen3.8-27B 7.8 / 0.62, Qwen3-VL-8B 9.0 / 0.64, Qwen3.5-9B 10.9 / 0.65,
  Qwen3.5-2B 45.7 / 0.21, Ministral-3 3B and 8B over 100 px / under 0.05. At 320x240 every Qwen model fell to
  0.13-0.24 (ledger Q14).
- **Why:** a model that cannot localise in the image cannot learn manipulation from pixels, whatever the reward.
- **Rule:** run the probe first on any new candidate; it costs minutes per model. Keep 640x480 frames. Qwen models
  answer on their 0-1000 grid even when asked for pixels: parse both.

## 2. Seeing is not acting: every base model is near zero in closed loop

- **Tried:** the same fixed rows, contract and 8 samples for each base model, unaided (Board `[bigbase] FINAL`,
  `abc-halo/baseline-sample/bigbase/README.md`).
- **Happened:** reach pass rate Qwen3.5-9B 0.026, Gemma-4-26B-A4B 0.034 [0.019, 0.052] (0.050 under contract v3),
  Qwen3.8-27B 0.056 [0.035, 0.079], Qwen3.8-Flash-Next 0.062 [0.040, 0.087]; full tasks 0 for every model. The 9B
  after SFT on teacher data (arm b) reached 0.316. Gemma calls `done()` early: 138 reach episodes ended on a
  self-declared alignment and 1 of them passed. Every model misread its own gripper at hover by about 10 cm.
- **Why:** the bottleneck is closed-loop reading (where is my gripper relative to the target, now), not object
  recognition. Bigger did not help in proportion to size.
- **Rule:** the base model is chosen by perception, track and trainability, not by closed-loop base score; the
  teacher data carries the result. The final model is Gemma-4-26B-A4B (track `ft-gemma`; best probe, cleanest
  code: valid-cell rate 0.99).

## 3. Same data, bigger model: Gemma beats the 9B

- **Tried:** the w1 mix (teacher-v5 c3) on Qwen3.5-9B and on Gemma, same rows and evals (ledger Q7).
- **Happened:** 9B reach_above / reach 0.537 / 0.420, touch 0.647, grasp_lift 0.300, full 10/336; Gemma
  0.652 / 0.585, 0.743, 0.375, 17/336.
- **Rule:** iterate on recipes cheaply, but measure the final recipe on the final model; gains transfer in
  direction, not in size.

## 4. Reasoning (thinking) stays off for Gemma

- **Tried:** reasoning on vs off, paired on the same rows, caps raised in both modes (8,192 tokens a turn)
  (Board `[bigbase] RESULT reasoning OFF vs ON`, `abc-halo/baseline-sample/reasoning/README.md`).
- **Happened:** Gemma reach 0.035 → 0.060 (+0.025 [+0.002, +0.050]), touch/grasp 0.078 → 0.043 (−0.035
  [−0.074, +0.004]); 19.7 % of reach turns cut at 8,192 tokens (off: 0.1 %); completion tokens per episode 2,504
  → 17,259 (6.9x), wall time 3.6x. 988 of 2,350 probe replies hit 8,192 tokens, almost all without leaving the
  thought: Gemma drafts and redrafts the code cell inside it. Stop precision stayed at or below 1.4 % in every arm.
- **Why:** the thought loops instead of reading; and our SFT rows cannot carry reasoning: both templates render
  reasoning only after the last user message, and no teacher row has any.
- **Rule:** reasoning off for Gemma (our template `templates/gemma4-image-nothink.jinja` renders the empty
  thought block on every model turn so training and serving agree). If anyone tries reasoning, use GRPO with a
  thinking cap, not SFT.

## 5. Check trainability before committing to a model

- **Happened:** Gemma SFT does not fit one H100 at our row lengths: Halo turns the fused loss off for the `gemma4`
  multimodal wrapper, so a rank holds the full 262k-vocabulary logits in bf16 and fp32. 2x H100 with ZeRO-3
  fits at 16,384 tokens (peak 74.1 GB; `experiments/gemma-warm/README.md`). Qwen3.8-27B fits one H100 with the
  fused loss (peak 68.9 GB; Board `[smoke27] base Gemma under c3`). Gemma image GRPO needed a `halo/**` patch
  (`halo/trainers/grpo/environmental/turn_images.py`, commit 3ddbb4f0) before it trained at all.
- **Rule:** run a 2-step memory test (`stress`: the 16 longest rows) on the target layout before planning a run.
  See [infrastructure.md](infrastructure.md#gemma-memory-and-max_length).
