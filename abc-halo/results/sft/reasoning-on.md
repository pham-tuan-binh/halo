# Reasoning on at eval time, SFT model `one-3980` (judged eval, two seeds)

**What this measures.** `one-3980` was trained with reasoning off: every training turn renders an empty thought block
(`abc-halo/templates/gemma4-image-nothink.jinja`), and the plan the model writes before its cell is visible text. Turning
reasoning on at eval time therefore puts the model in a setting outside its training. This measures that setting; it
does not say whether reasoning could help a model trained with it.

**Summary (for the article).** On the judged eval, turning reasoning on for our SFT model, which was trained with it
off, lowered the success rate from 0.5425 to 0.2100 (two seeds, 400 paired items: −0.333, 95 % interval −0.390 to
−0.273), at 4.6x the wall time.

## What "reasoning on" means here

Everything is the judged eval (`finetune.eval_command`, the cap-20 contract `configs/signal-v3-cap20.yaml`, the same
200 items a seed, temperature 0.7, top-p 0.95, Halo's vLLM 0.32.0 image on one H100, the merged `one-3980` served with
our chat template) except these, all in `configs/signal-v3-cap20-think.yaml`:

| | reasoning off (the judged eval) | reasoning on |
|---|---|---|
| template | an empty thought block `<\|channel>thought\n<channel\|>` before every answer | `rollout_thinking: true` with `environment_kwargs.reasoning_effort: medium`: Halo sends the level, the template opens `<\|think\|>` and leaves the thought open |
| reasoning parser | none | vLLM's `gemma4`: the thought goes to `message.reasoning`, only the visible content is parsed for the cell |
| thoughts of earlier turns | n/a | not rendered in later requests (`rollout_chat_template_kwargs: {preserve_thinking: false}`; Halo's default `carry_reasoning` off), as in the earlier probe (`baseline-sample/reasoning`) |
| tokens per turn | 1,536 | 8,192, of which the last 1,536 stay for the answer (`rollout_max_answer_tokens: 1536`: the engine closes thinking at 6,656 tokens), so the answer keeps the room it has with reasoning off |
| tokens per episode | 15,000 | 163,840 (20 turns x 8,192: never binds) |

The second arm the lead proposed (reasoning on with the unchanged 1,536 / 15,000 caps) was not run, by decision, because
the first arm's result was decisive and the account is at its spending ceiling.

## Success, paired (same seed, same item; 95 % interval resamples items within each seed)

| run | seed | success | mean reward | episodes | invalid | fixed 100 | fresh eval 50 | fresh held-out 50 | wall s | run record |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 1 | 0.570 | 0.7197 | 200 | 0 | 0.57 | 0.70 | 0.44 | 971 | `gs://abc-one-ckpt-0/results/judged/judged/step3980-merged` |
| off | 2 | 0.515 | 0.6621 | 200 | 0 | 0.57 | 0.50 | 0.42 | 938 | `gs://abc-one-ckpt-0/judged3/one-3980/seed2` |
| on | 1 | 0.215 | 0.3030 | 200 | 0 | 0.20 | 0.24 | 0.22 | 4,308 | `gs://abc-one-ckpt-0/judged3/one-3980/think8192-seed1` |
| on | 2 | 0.205 | 0.2837 | 200 | 0 | 0.20 | 0.24 | 0.18 | 4,612 | `gs://abc-one-ckpt-0/judged3/one-3980/think8192-seed2` |

| on − off | items | all | fixed | fresh eval | fresh held-out |
|---|---|---|---|---|---|
| seed 1 | 200 | −0.355 [−0.435, −0.275] | −0.370 [−0.490, −0.240] | −0.460 [−0.620, −0.300] | −0.220 [−0.360, −0.080] |
| seed 2 | 200 | −0.310 [−0.390, −0.225] | −0.370 [−0.490, −0.260] | −0.260 [−0.440, −0.080] | −0.240 [−0.400, −0.100] |
| **pooled** | **400** | **−0.333 [−0.390, −0.273]** | −0.370 [−0.450, −0.290] | −0.360 [−0.480, −0.230] | −0.230 [−0.330, −0.120] |

Mean over the two seeds: off 0.5425, on 0.2100. Every interval excludes 0, on every part and each seed alone.

## Episodes (`think_report.py` on the runs' own episode records, both seeds, 400 episodes an arm)

| arm | success | turns / episode | completion tokens / turn | visible answer tokens / turn | thinking tokens / turn | episodes with a length-capped turn | turns with no complete cell | turns whose plan states "(x, y)" | wall s per 200 episodes |
|---|---|---|---|---|---|---|---|---|---|
| off | 0.542 | 4.44 | 583 | 582 | 1 | 0 | 0 of 1,775 (0.0 %) | 92.5 % | 971, 938 |
| on | 0.210 | 12.29 | 672 | 556 | 116 | 0 | 305 of 4,914 (6.2 %) | 79.8 % | 4,308, 4,612 |

- **Turns:** 187 of 400 episodes with reasoning on run all 20 turns (off: 1).
- **First turns:** 111 first turns have no complete cell (off: 0).
- **Errors:** 41 episodes report a failed cell over a name never defined (off: 0).
- **Token cap:** thinking is short (116 tokens a turn on average), and no turn reached the token cap. The cap is not what hurts.

## Read by hand (ten each seed, five each way; `reasoning-on-episodes.md`)

Reasoning on won 27 of the 800 paired items, reasoning off 160.

- **Where reasoning on fails:**
  - **The first visible turn leaves the trained pattern.** It often skips the probe that measures the image scale and starts mid-procedure ("the cell subtracts the two, refits the map from all logged pose-reading pairs"), or writes no cell.
  - **Undefined names.** Later cells then use names that were never defined ("the first attempt failed because `YAW` was not defined"; also `pix`, `sightings`).
  - **Repetition.** It locks onto one sentence for 15 or more turns until the cap, for example "the gripper reads … not … as I read it earlier: the earlier look was off, so this reading counts". Reasoning off finishes the same items in 2 to 5 turns.
- **Where reasoning on wins:**
  - Mostly reach items where reasoning off kept an earlier target reading and stopped 1.5-2 cm short.
  - In one case reasoning off read the wrong bottle for "farthest to the right": (196, 566) where reasoning on read (416, 614).
  - The plans otherwise follow the same steps.

## Limits

- **The thought itself is not recorded.** Halo's eval records keep only the visible content, so the reasoning text was not read. "Thinking tokens" are the server's completion tokens minus the visible content's tokens (Gemma tokenizer at the pinned revision); on the off arm this gives 1 token a turn, the closing of the empty block.
- **Wall time** is per run of 200 episodes at the judged eval's concurrency, not per episode.
- **Seeds:** two (the third and the unchanged-cap arm were cut for cost).

## Cost

One 1x H100 spot job (`judged3.sky.yaml`, job 31, europe-west2-b, $3.23/h): merge of `one-3980` (535 s) and the two
runs, then cancelled when seed 2 finished. 2 h 54 min of VM time, about $9.4 of the $15 budget.

Reproduce: `sky jobs launch -n think-one abc-halo/experiments/one/judged3.sky.yaml --env TAG=one-3980
--env ADAPTER=gs://abc-one-ckpt-0/checkpoint-3980 --env REASONING_PARSER=gemma4 --env BUDGET_USD=15
--env RUNS="1:configs/signal-v3-cap20-think.yaml:think8192-seed1 2:configs/signal-v3-cap20-think.yaml:think8192-seed2"`;
then `python3 abc-halo/experiments/one/judged3_report.py off=… on8192=…` and `think_report.py off=… on8192=… --read 5`.
