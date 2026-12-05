# Reasoning OFF vs ON, paired (agent `bigbase`, Dec 5)

**Question.** Every model so far ran with reasoning off (`rollout_thinking: false`). Does turning it on change
(a) how well the model reads the check-turn image and (b) closed-loop pass rate? Base Gemma-4-26B-A4B (the final
target), base Qwen3.8-27B (the fallback) and, as an out-of-distribution check, smoke27's Gemma step2678 adapter
(trained with reasoning off).

**Answer.** Turning reasoning on is not a main reason our results are weak. Paired on the same rows:
- **Closed loop**: Gemma reach pass 0.035 → 0.060 (+0.025 [+0.002, +0.050]), touch/grasp 0.078 → 0.043 (−0.035
  [−0.074, +0.004]); Qwen3.8 reach 0.070 → 0.094 (+0.024 [−0.001, +0.050]), objective +0.059 [+0.030, +0.088], median
  final distance −3.9 cm [−5.6, −2.5]; touch/grasp 0.055 → 0.082 (+0.027, n.s.). For scale: smoke27's Gemma SFT
  (reasoning off) took the same reach rows from 0.046 to 0.492 at its mid checkpoint (step 1250).
- **Check-turn reading**: Gemma ON is no more often right about the direction to the target (q-off 0.54 → 0.52;
  h-full 0.29 → 0.29 on matched states) and loses 43-63 % of its in-history check cells to thoughts that never close
  (42 % of all probe replies at 8,192 tokens; a 16k cap does not help: those are loops). Qwen3.8 ON reads the check
  image a little better (h-full 0.64 → 0.74, n.s.; redacted history 0.67 → 0.80, significant) and almost never loops.
- **Cost**: Gemma 6.9x the completion tokens and 3.6x the wall time per episode; Qwen3.8 3.6x and 1.8x.
- **Neither failure mode moves**: both still misread the gripper at hover and stop on a false "aligned" (stop precision
  ≤ 1.4 % either way; Gemma's self-stop share falls 85 % → 54 % mostly because cut turns burn its budget).
- **Training**: Halo's GRPO can keep reasoning in the trained tokens (sampled ids, `include_thinking`, optional
  `carry_reasoning`, a per-turn cap enforced by the parser); our SFT rows cannot as built (full-episode rows render
  only the last turn's reasoning, and no teacher row has any). If reasoning is wanted for Qwen3.8, GRPO with
  `rollout_max_thinking_tokens` is the path; for Gemma, untrained reasoning is a net cost on this task.

## How reasoning is switched on, per model

| | Gemma-4-26B-A4B-it | Qwen3.8-27B |
|---|---|---|
| template we train and serve with (`experiments/smoke27/models.sh`) | `abc-halo/templates/gemma4-image-nothink.jinja` (hub template + an empty thought block on every past model turn when thinking is off) | `jinja-templates/qwen3/qwen3.5-native.jinja` (Qwen3.5's verbatim hub template) |
| switch | `enable_thinking` (default **false**): true writes `<\|think\|>` at the top of the system turn and leaves the generation prompt open; false prefills an empty `<\|channel>thought\n<channel\|>` | `enable_thinking` (default **on**): false prefills `<think>\n\n</think>`, otherwise the prompt ends in `<think>\n` |
| effort levels | none in the template (on/off only) | none in qwen3.5-native; Qwen3.8's own hub template takes `reasoning_effort` xhigh (default) / medium / low |
| how a Halo contract turns it on | `rollout_thinking: true` plus a level (`environment_kwargs.reasoning_effort`); Halo sends the level as the request's top-level `reasoning_effort`, and the server sets `enable_thinking` from it. Halo refuses `enable_thinking` in `rollout_chat_template_kwargs`. Without a level the Gemma template stays off. | the same contract keys; the template thinks whenever `enable_thinking` is not false |
| reasoning returned separately | with vLLM's `gemma4` reasoning parser (`--reasoning-parser gemma4`): `message.reasoning`, content clean. Without a parser the thought lands in `content` ("thought\nThe user wants…", measured) | with the `qwen3` parser (already on in our serving): `message.reasoning` separate (measured) |
| past turns' reasoning in the next request | not rendered (a turn's thought renders only after the last user message) | not rendered (same rule: only turns after the last user message) |

## Can Halo train with reasoning kept?

Read only (no `halo/**` edits):

- **GRPO (environmental, our path): yes.** `rollout_thinking: true` samples reasoning; with `train_on_sampled_tokens:
  true` (all our GRPO configs) the trained tokens are the engine's sampled ids, reasoning included, and the trainer's
  own render uses `Message.to_dict(include_thinking=True)`. `carry_reasoning: true` sends the last turn's reasoning back
  in the next request (off by default; vLLM only). `rollout_max_thinking_tokens` caps reasoning per turn and needs a
  reasoning parser on the server (`gemma4` / `qwen3`); effort levels and reasoning-length rewards exist
  (agent-docs/training-methods/async-grpo/reasoning.md). Our `abc_code` environment reads only the content, so a
  parser is needed to keep reasoning out of the executed cell.
- **SFT (VLM rows): only on the last turn of a row.** A VLM row's messages keep `reasoning_content`, and the template
  renders it, but both templates above render a turn's reasoning only after the last user message. Our c3 rows are
  full episodes with every assistant turn trained, so all turns but the last would train without their reasoning. SFT
  with reasoning needs one row per turn (the history as prompt, that turn as the target), and teacher rows that carry
  reasoning text at all: none of ours do (a `reasoning_content` / `thinking` field in 0 of 3,231 rows of
  `data/teacher-v4-c3/train.jsonl` and 0 of 1,000 of `data/teacher-v5/student-c3/rows.jsonl`); the scripted teacher
  writes its plan as visible text.
- **Eval records**: Halo's `serialize_trajectory` drops reasoning (`to_dict()` keeps CoT out). This study adds it to
  `rollouts.py`'s episode records and trajectories (`reasoning`), so it can be read and counted.

## Method

- **One switch, everything else equal.** Contract = `signal/configs/signal-v3.yaml` (c3: every turn keeps its images,
  no turn count shown, 7 turns, T 0.7, rows unaided) with the caps raised in **both** modes so reasoning is not cut by
  the old budget: `rollout_max_tokens` 1,536 → 8,192 a turn, `rollout_max_episode_tokens` 15,000 → 48,000, served
  context 65,536. ON adds `rollout_thinking: true`, `environment_kwargs.reasoning_effort: medium` and
  `rollout_chat_template_kwargs: {preserve_thinking: false}` (`run.sh contracts` writes both files from signal-v3.yaml).
  No reasoning is carried between turns (`carry_reasoning` off, Halo's default), so each turn reasons afresh from the
  visible history.
- **Serving**: Halo's vLLM image on one H100, the templates the team trains with (`experiments/smoke27/models.sh`):
  Gemma = `gemma4-image-nothink.jinja`, no reasoning parser OFF (exactly smoke27's eval setup), `gemma4` parser ON;
  Qwen3.8-27B = `qwen3.5-native.jinja` with the `qwen3` parser both ways, `--max-num-seqs 256`. Revisions pinned
  (Gemma 4d7ae498, Qwen3.8 37561816).
- **Closed loop**: the warm-start rows (sha256 = `bigbase/rows.sha256`): reach_above + reach, generator seed 1602,
  100 rows; touch + grasp_lift, seed 1603, 32 rows (17 + 15); 8 samples per row; `rollouts.py` (Halo's eval episode
  loop). Paired ON − OFF on the same rows, 95 % bootstrap over rows (warmstart/analyze.py, grpo-pilot's code).
  `done()` rate = share of episodes whose model called `done()`; stop precision = share of those that passed.
- **Probe**: percept's check-turn probe as warmstart's `swap` ran it under c3: `percept/states.py` 64 scene draws x 12
  states (40 scenes, 470 states usable), requests by `percept/build_requests.py` under signal-v3.yaml, variants h-full
  (the check turn as is), h-donor (last image swapped for another scene's), h-prev (replaced by the previous one),
  h-redact (earlier coordinates redacted), q-off (single-turn offset question); one reply per state and mode. Same
  requests both modes; `probe_ask.py` sends each with the episode's effort level and the 8,192-token cap.
  `probe_paired.py` scores with percept's parser on the states **both** modes answered (ON leaves many cells
  unparsed, see below) and bootstraps ON − OFF over states.
- **Reasoning length** in the model's own tokens (`count_tokens.py`, pinned tokenizer); truncation = share of turns
  or replies with `finish_reason: length` at 8,192.
- **Cap check**: 40 Gemma ON h-full requests that hit 8,192 were asked again at 16,384 (`contracts/on16k.yaml` on the
  VM): 16 finished, all within 8,192 tokens (1,371-6,526), 24 ran to 16,384. A larger cap does not rescue them; the
  cut replies are loops (in the first 1,040 replies, 418 of 419 cut ones never closed the thought; the last 200 lines of three read in
  full were 56-65 % distinct: the model redrafts its code cell inside the thought). On the full probe, 986 of Gemma's
  988 cut replies never closed the thought.

## Results

### Closed loop (8 samples per row, unaided, contract v3 with the raised caps; paired ON − OFF on the same rows)

| | Gemma reach OFF | Gemma reach ON | Gemma touch/grasp OFF | Gemma touch/grasp ON | Qwen3.8 reach OFF | Qwen3.8 reach ON | Qwen3.8 touch/grasp OFF | Qwen3.8 touch/grasp ON |
|---|---|---|---|---|---|---|---|---|
| episodes | 800 | 800 | 256 | 256 | 800 | 800 | 256 | 256 |
| **pass** [95 %] | 0.035 [0.019, 0.054] | **0.060** [0.036, 0.087] | 0.078 [0.043, 0.117] | 0.043 [0.016, 0.074] | 0.070 [0.049, 0.094] | **0.094** [0.068, 0.120] | 0.055 [0.027, 0.082] | 0.082 [0.035, 0.137] |
| **Δ pass ON − OFF** [95 %] | | **+0.025 [+0.002, +0.050]** | | −0.035 [−0.074, +0.004] | | +0.024 [−0.001, +0.050] | | +0.027 [−0.016, +0.078] |
| objective | 0.102 | 0.126 (Δ +0.024 [−0.006, +0.055]) | 0.086 | 0.055 (Δ −0.032 [−0.075, +0.012]) | 0.109 | **0.168 (Δ +0.059 [+0.030, +0.088])** | 0.074 | 0.107 (Δ +0.033 [−0.013, +0.087]) |
| final distance cm, mean / median | 18.1 / 15.9 | 17.6 / 14.9 | 18.8 / 16.7 | 18.5 / 18.5 | 18.2 / 17.3 | **15.3 / 13.4** (Δ median −3.9 [−5.6, −2.5]) | 17.0 / 16.4 | 15.8 / 13.3 |
| per row split | reach_above 0.050, reach 0.020 | reach_above 0.075, reach 0.045 | touch 0.125, grasp_lift 0.025 | touch 0.074, grasp_lift 0.008 | reach_above 0.075, reach 0.065 | reach_above 0.122, reach 0.065 | touch 0.081, grasp_lift 0.025 | touch 0.132, grasp_lift 0.025 |
| valid-cell rate | 0.990 | 0.997 | 0.990 | 0.991 | 0.991 | 0.994 | 0.990 | 0.993 |
| `done()` rate | 0.85 | 0.54 | 0.75 | 0.54 | 0.14 | 0.21 | 0.01 | 0.08 |
| stop precision (passes / `done()` episodes) | 0.006 (4 / 679) | 0.009 (4 / 428) | 0.005 (1 / 193) | 0.014 (2 / 139) | 0.000 (0 / 109) | 0.000 (0 / 165) | 0.000 (0 / 3) | 0.000 (0 / 21) |
| turns used (cap 7) | 4.8 | 5.6 | 5.3 | 5.9 | 6.6 | 6.5 | 6.9 | 6.8 |
| completion tokens / episode | 2,504 | 17,259 (6.9x) | 2,419 | 16,632 | 1,472 | 5,349 (3.6x) | 1,403 | 5,265 |
| reasoning tokens / turn, mean (median) | 0 | 2,931 (1,606) | 0 | 2,679 (1,370) | 0 | 679 (512) | 0 | 632 (458) |
| turns cut at 8,192 tokens | 0.1 % | **19.7 %** | 0.0 % | **18.0 %** | 0.0 % | 0.0 % | 0.0 % | 0.0 % |
| prompt tokens / episode | 33,002 | 33,098 | 37,797 | 35,480 | 46,906 | 44,660 | 48,861 | 47,304 |
| wall seconds / episode (48 in parallel, 1 H100) | 123 | 446 | 126 | 423 | 225 | 412 | 233 | 416 |

- OFF reproduces the team's earlier base numbers on these rows under c3: smoke27's base Gemma 0.046 [0.030, 0.065]
  on reach (same template, no parser, 1,536-token cap); this run 0.035 [0.019, 0.054].
- A Gemma ON turn cut at the cap returns no cell: Halo answers "Your previous reply was empty / cut off… Reply with a
  short plan and one ```python block", which costs a turn. One Gemma ON turn in five ends that way.

### Check-turn probe (percept's code; 470 states, 1 reply per state and mode)

Cells: rank correlation of |offset| / share within 60° of the true direction (chance 0.33) / median error, grid
units of the 0-1000 image, **on the states both modes answered** (`probe_paired.py`; ON − OFF bootstrapped over
states). [results/probe-paired.json](results/probe-paired.json); percept's unpaired per-variant table in
[results/tables.json](results/tables.json).

| model, variant | cut OFF / ON | parsed OFF / ON | matched | rank OFF → ON | right direction OFF → ON [Δ 95 %] | median error OFF → ON [Δ 95 %] |
|---|---|---|---|---|---|---|
| Gemma, q-off (single turn) | 0 % / 2.8 % | 449 / 438 | 422 | 0.14 → 0.11 | 0.538 → 0.519 [−0.069, +0.036] | 172 → 133 [−64, −19] |
| Gemma, h-full (check turn) | 0 % / **47.7 %** | 311 / 97 | 63 | 0.00 → 0.07 | 0.286 → 0.286 [−0.127, +0.111] | 140 → 95 [−84, +0] |
| Gemma, h-redact | 1.5 % / 53.0 % | 349 / 154 | 110 | 0.05 → 0.39 | 0.409 → 0.427 [−0.109, +0.146] | 173 → 97 [−105, −48] |
| Gemma, h-prev | 0.4 % / 43.4 % | 291 / 127 | 80 | 0.02 → 0.06 | 0.400 → 0.312 [−0.200, +0.037] | 145 → 103 [−78, −17] |
| Gemma, h-donor | 0 % / 63.4 % | 186 / 46 | 25 | 0.27 → −0.05 | 0.36 → 0.36 [−0.24, +0.24] | 101 → 79 |
| Qwen3.8, q-off | 0 % / 0 % | 455 / 442 | 428 | 0.10 → 0.10 | 0.570 → 0.586 [−0.026, +0.061] | 115 → 110 [−21, +9] |
| Qwen3.8, h-full | 0 % / 5.3 % | 267 / 146 | 89 | 0.44 → 0.46 | 0.640 → 0.742 [−0.034, +0.225] | 55 → 43 [−28, +3] |
| Qwen3.8, h-redact | 0 % / 0.9 % | 254 / 142 | 88 | 0.18 → 0.46 | **0.670 → 0.795 [+0.011, +0.239]** | **54 → 39 [−28, −3]** |
| Qwen3.8, h-prev | 0 % / 5.7 % | 241 / 99 | 56 | 0.06 → 0.29 | 0.304 → 0.446 [+0.000, +0.286] | 102 → 79 [−47, +4] |
| Qwen3.8, h-donor | 0 % / 0.6 % | 106 / 14 | 5 | (n = 5) | | |
| Gemma step2678 (smoke27 SFT), h-full | 0 % / 0 % | 363 / 376 | 284 | 0.40 → 0.49 | 0.651 → 0.718 [+0.000, +0.137] | 13.6 → 13.9 [−2.7, +3.3] |
| Gemma step2678, h-donor | 0 % / 0 % | 375 / 390 | 315 | −0.07 → 0.05 | 0.248 → 0.273 [−0.022, +0.073] | 134 → 120 [−32, −1] |

| image swap (h-full vs h-donor, states where both parsed; direction scored against the real truth) | n | right direction, real image → donor image | answer moves (median) |
|---|---|---|---|
| Gemma OFF | 129 | 0.395 → 0.388 | 107 |
| Gemma ON | 14 | 0.214 → 0.143 | 61 |
| Qwen3.8 OFF | 63 | **0.714 → 0.270** | 165 |
| Qwen3.8 ON | 6 | (too few) | |
| Gemma step2678 OFF | 284 | **0.662 → 0.275** | 135 |
| Gemma step2678 ON (no reasoning written, below) | 312 | 0.728 → 0.272 | 111 |

| says the scene changed (keyword count in the reply, indicative) | h-full (real image) | h-donor (another scene) |
|---|---|---|
| Gemma OFF / ON (ON: of finished replies) | 0 / 470 ; 0 / 246 | 132 / 470 (28 %) ; 36 / 172 (21 %) |
| Qwen3.8 OFF / ON | 1 / 470 ; 7 / 445 | 232 / 470 (49 %) ; 215 / 467 (46 %) |

- **Gemma ON loses most check cells**: 42 % of its probe replies (988 of 2,350; 48-63 % of the in-history variants)
  hit 8,192 tokens, 986 of them without ever leaving the thought, so the cell has no answer. Finished replies take a
  median 2,360 tokens (p90 4,869). The single-turn question almost never loops (2.8 %).
- **Where both modes answered, ON does not point Gemma the right way more often** (q-off 0.54 → 0.52, h-full 0.29 →
  0.29). The lower median error is mostly calibration of size: ON's stated offsets are smaller and closer to the true
  magnitude (h-full median |estimate| 108 → 47 against a true 57; q-off 185 → 153 against 56).
- **Qwen3.8 ON reads the check-turn image a little better** (h-full 0.64 → 0.74, n.s.; with earlier coordinates
  redacted 0.67 → 0.80, significant). Its OFF answer is already image-grounded (swap: 0.71 → 0.27), as bigbase found.
- **Noticing a swapped image is not something reasoning adds**: OFF already says so (Qwen 49 %, Gemma 28 %); ON says
  it as often (Qwen 46 %) or, for the replies Gemma finishes, about as often (21 %).
- **Qwen3.8 ON states an offset at a check cell less often** (parsed 146 vs 267 on h-full, 14 vs 106 on h-donor;
  unparsed replies that do not flag a changed scene: 288 vs 199 and 210 vs 144): it more often judges the map in the
  history unreliable and starts over ("The least-squares map was ill-conditioned … I'll abandon it and do direct
  visual servoing"), so the matched comparisons above cover fewer states.
- **smoke27's step2678 adapter does not reason at check turns when switched on**: 0 of 940 ON replies carry any
  reasoning (median 608 tokens vs 602 OFF); it reasons only on a single-turn question (smoke: 589-841 tokens). Its
  ON/OFF difference (h-full 0.651 → 0.718, borderline) is the prompt render changing (`<|think|>` in the system turn,
  no empty thought blocks in history), not reasoning. Trained with reasoning off, it reads the check image well
  (median error 14 units; swap 0.66 → 0.28) without it.


## What the reasoning does at check turns

Read: 12 ON episodes in full (6 per model; passes and failures, reach rows) plus the head and tail of each check
turn's reasoning (turns 3-4) of 6 more, and the probe's cut replies.

**Gemma-4-26B ON.** At a check turn the thought does all three things, in this order:
- it **restates the plan** as a numbered list ("1. Calculate the scale `s` from the previous move. 2. Re-read the
  target … and current grasp position. 3. Move the right arm…");
- it **re-reads the image**, often twice, and sometimes corrects itself: "The gripper's grasp point looks to be at
  approximately (480, 600) … Wait, looking closer at the image … The gripper is actually positioned quite far from
  it in the image", and the cell then states (410, 520) instead. More often the target reading is carried over
  unchanged from turn 1 ("(588, 596)" in every turn) and only the gripper is re-read;
- it **recomputes** the scale and the step in full arithmetic ("Step x = -(596 - 480) / 1400 = -0.08285 …") and checks
  the sign convention ("+x is up, so the grasp point should move UP in the image (decreasing y)").
Then it **drafts the whole code cell inside the thought** and keeps redrafting it ("Wait, I'll remove the
`import numpy as np` if it's already there … Actually, I'll just write the code"). That is where one turn in five
dies at the cap with no cell, and Halo's recovery prompt eats the next turn. Heights are still guessed ("if the donut
is 12cm tall, z=0.10 is inside it. Let's assume the donut is ~3cm tall"), and the stop is still a false alignment
("The alignment is successful (error < 10 units)" → `done()`): stop precision stays under 1.5 %. Net: a little more
reach (+0.025), a little less touch/grasp (−0.035, n.s.), 7x the tokens and 3.6x the wall time.

**Qwen3.8-27B ON.** Shorter thoughts (median 512 tokens a turn) that describe the scene and check it against the
plan: "The shaker is no longer visible - the arm moved … it's hidden behind the arm/gripper … I should look at the
wrist camera to see the shaker relative to the fingertips"; "Wait, the gripper moved +5cm in x. In the top image +x
is up. So the grasp point should move up in the image. Let me look more carefully"; it lists the visible letters on
the blocks when it searches ("I don't see a Q clearly … The arm is blocking some blocks") and moves the arm out of the
view to read them. It closes the thought and writes a clean cell every time (no cut turns). Its failures are not the
thought's length: it sometimes replaces the probe with a table-edge estimate ("Using the table edges as reference …
s_x ≈ 630") and then declares alignment in world coordinates against its own estimate ("My gripper at world
(0.301, 0.244) is already well aligned over the juice cup (estimated world ≈ (0.30, 0.244))"), or spends turns
re-calibrating ("Hard to read"). Net: closer at the end (median −3.9 cm, objective +0.059, both significant), pass
+0.024 (n.s.), 3.6x the tokens, 1.8x the wall time.

In both models the reasoning describes the image and recomputes; it is not a restated plan alone. It does not fix the
two failure modes the earlier studies found: the absolute gripper reading at hover and the false "aligned" stop.

## Costs and time

SkyPilot catalogue spot rates (`sky cost-report`); both clusters torn down (`sky status` lists no `abc-reason-*`).

| VM | zone, rate | lifetime | cost | what ran |
|---|---|---|---|---|
| `abc-reason-gemma` | asia-south2-b, $4.20/h | 6 h 47 min | $28.52 | Gemma probe + closed loop OFF/ON, cap check, step2678 merge + probe |
| `abc-reason-qwen` | asia-south2-b, $4.20/h | 6 h 55 min | $29.03 | Qwen3.8-27B probe + closed loop OFF/ON |
| **total** | | | **$57.55** of $80 | |

| stage (1x H100, measured) | Gemma OFF | Gemma ON | Qwen3.8 OFF | Qwen3.8 ON |
|---|---|---|---|---|
| probe, 2,350 requests | 675 s | 5,755 s | 1,404 s | 7,358 s |
| reach, 800 episodes | 2,155 s | 7,990 s | 3,842 s | 7,092 s |
| touch/grasp, 256 episodes | 751 s | 2,774 s | 1,323 s | 2,448 s |
| per VM: setup ~10 min, probe states 166-182 s, requests 60-65 s, serve 172-323 s; step2678: merge 389 s, probe OFF 268 s, ON 266 s | | | | |

## Reproduce

```bash
sky launch -c abc-reason-gemma abc-halo/baseline-sample/reasoning/reasoning.sky.yaml --use-spot -i 20 --down -y \
  --detach-run --env STEP="then all+gemma4-26b adapter score"
sky launch -c abc-reason-qwen abc-halo/baseline-sample/reasoning/reasoning.sky.yaml --use-spot -i 20 --down -y \
  --detach-run --env STEP="then all+qwen38-27b score"
# on this host
bash abc-halo/baseline-sample/reasoning/pull.sh abc-reason-gemma; bash abc-halo/baseline-sample/reasoning/pull.sh abc-reason-qwen
python abc-halo/baseline-sample/reasoning/analyze.py --json abc-halo/baseline-sample/reasoning/results/tables.json
G=abc-halo/runs/reasoning/abc-reason-gemma/probe Q=abc-halo/runs/reasoning/abc-reason-qwen/probe
python abc-halo/baseline-sample/reasoning/probe_paired.py --json abc-halo/baseline-sample/reasoning/results/probe-paired.json \
  --replies $G/replies-gemma4-26b-o{ff,n}.jsonl $G/replies-gemma-step2678-o{ff,n}.jsonl $Q/replies-qwen38-27b-o{ff,n}.jsonl
```

`all KEY` = contracts, rows, probe OFF, closed loop OFF (main, rungs2), probe ON, closed loop ON, token counts.
Every VM step appends `{step, commit, start, seconds, rc}` to `$OUT/record.jsonl`; raw episodes, replies and logs stay
under the git-ignored `abc-halo/runs/reasoning/`.

## Files

| file | what |
|---|---|
| `run.sh` | contracts (off/on from signal-v3.yaml), rows, probe states, serve per model and mode, probe, closed loop, step2678 merge + probe, token counts |
| `reasoning.sky.yaml` | 1x H100 spot VM (one per model); carries the step2678 adapter as a file mount |
| `probe_ask.py` | percept's probe requests under a contract: the episode's effort level, one token cap, reasoning text, usage and finish reason recorded |
| `count_tokens.py` | reasoning length in the model's own tokens (rollout episodes, probe replies) |
| `analyze.py` | closed-loop OFF/ON tables with paired ON − OFF differences, percept's unpaired probe table, token counts: `results/tables.json` |
| `probe_paired.py` | the probe on states both modes answered, ON − OFF bootstrap, swap read per mode: `results/probe-paired.json` |
| `pull.sh` | a VM's outputs to `abc-halo/runs/reasoning/<cluster>/`, `eval/<model>-<mode>/<suite>` links |
| `../rollouts/rollouts.py` (shared) | now keeps each turn's reasoning in episode records and trajectories |
