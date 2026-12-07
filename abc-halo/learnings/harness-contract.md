# The harness and the rollout contract

The model writes one Python cell per turn against a small SDK (`packages/abc-harness`); the cell runs in a
sandbox against ABC-Sim and its printed output plus camera images come back as the next user turn. The rollout
contract fixes everything the model sees and how an episode ends. The current one is contract v3
(`baseline-sample/signal/configs/signal-v3.yaml`), with a silent cap of 20 turns for the judged eval
(`configs/signal-v3-cap20.yaml`).

## 1. Unaided everywhere we report

- **Tried:** aided profiles (painted finger markers and a `marker_position` helper) to give the base model
  signal (ledger Q1 update; `abc-halo/baseline-sample/signal/README.md`).
- **Happened:** aids barely moved the base model: reach_above groups with reward variance 16/30 aided vs 15/30
  unaided, pass 4.6 % vs 4.2 % (ledger Q1, Q15).
- **Decision:** owner decision, binding (Board `lead — OWNER DECISION: aids are for curriculum only`): no markers
  and no `marker_position` at deployment or in any reported evaluation. The final mixes are unaided only.
- **Rule:** every eval and held-out row uses `minimal_v2_unaided`; `make_dataset.py` refuses aided held-out rows.
  An aid may appear only in training rows, recorded per row.

## 2. No success detector: the model must stop itself

- **Tried:** the standard eval ends an episode as soon as the task's success check passes. Deployment mode
  (`end_on_success: false`) ends only on `done()`, the silent cap or the physics budget
  (`experiments/gemma-warm/README.md`, "Deployment mode").
- **Happened:** for w1, the detector's share is small (deploy cap 7 − standard: reach −0.044 [−0.094, +0.003]),
  but w1's own stop was right only 56 % of the time on reach, and it ended 17 % of standard reach episodes with
  `done()` because the detector usually ended them first.
- **Why:** on the real robot nothing ends an episode at success. With the detector on, the model is never trained
  on holding the goal or on its own stop.
- **Rule:** headline numbers are deployment mode; RL rewards are computed in deployment mode; a `done()` claim
  earns nothing by itself (the grade reads only the settled state).

## 3. No turn count in anything the model reads

- **Tried:** contract v2 showed the turn count and a "last turn" tail; contract v3 (owner decision, Dec 5) shows
  neither and enforces the cap silently (`show_turn_budget: false`).
- **Happened:** the switch alone changed nothing measurable on the 9B: 0.404 vs 0.381, paired +0.023 [−0.031,
  +0.074] (ledger Q7). But a visible budget is something the policy learns to game: under a 4-turn cap the 9B
  spent its last turn on `done('Not completed: This is the last turn ...')` (627 of 800 episodes), and GRPO's only
  significant gain was learning not to (ledger Q16 follow-up).
- **Rule:** no turn count in prompts, SDK text or feedback; evaluate at the cap the policy will be deployed with.

## 4. Cap 20 is the judged default

- **Tried:** cap 7 (the training contract) vs cap 20 in deployment mode.
- **Happened:** w1 gets worse with more turns on reach: −0.077 [−0.122, −0.034] (it reaches the goal as often,
  0.711, but leaves it more: 30 % vs 19 % of goal-reaching episodes). After v6's stop-from-evidence data, more
  turns no longer hurt: reach +0.017 [−0.019, +0.052] (`experiments/gemma-v6/README.md`). Cap-20 prompts reach
  41,304 tokens (w1) and need a 65,536-token server context. On the judged eval, w1 on cap 20 vs the pilot
  contract: +0.005 [−0.075, +0.075] (`abc-halo/README.md`).
- **Decision:** lead's decision, Dec 7: the judged eval defaults to `configs/signal-v3-cap20.yaml`, served with
  `--max-images 24 --max-model-len 65536` (Board `[smoke27] Judged eval default is now cap 20`).
- **Rule:** report cap 20 as the headline, cap 7 as secondary; serve with 64k context; check that no episode was
  cut by context length (0 generation errors in 1,392 episodes for every adapter so far).

## 5. Every image is kept for the whole episode

- **Tried:** v2 kept images for the last 2 turns only; v3 keeps every user turn's images (`image_history_turns:
  all`), up to 24 per prompt.
- **Happened:** no measurable change in pass rate or check-turn reading for the 9B (ledger Q7, controlled test).
  Kept because the model often needs an earlier, unoccluded view: the teacher keeps the target's reading "from
  the earlier, separated view" when the gripper hides it.
- **Cost:** a 640x480 frame is 266 Gemma soft tokens (267 with its markers in our counts), so images dominate
  long rows. Rows must not train a reading of an image the row no longer holds (`unseen_image_readings` must be 0).
- **Rule:** keep 640x480; cap at 24 images; drop any row with `unseen_image_readings > 0`.

## 6. Depth was tried and dropped

- **Tried:** a depth channel from Depth Anything V2 (estimated), from the simulator (exact), and from the
  simulator plus fitted noise (ledger Q18, `abc-halo/baseline-sample/depth/README.md`).
- **Happened:** scripted reach references, 88 episodes per condition: no depth 21/88, exact depth 31/88,
  `sim_noisy` 9/88, estimated 7/88. The estimate is 2.8x too far raw and puts object tops 6-11 cm too high after a
  table-plane fit; 0.35 s per look on 8 CPU threads.
- **Why:** only exact depth helps, and the robot will not have it.
- **Rule:** no depth in the contract. The code path (`abc_rl/depth`, `enable_depth`) stays switched off.

## 7. Images help the code, not the reward (at base)

- **Happened:** Qwen3.5-9B base, same 20 rung groups: valid-cell rate 0.55 (text) → 0.68 (image), turns cut at
  2,048 tokens 32 % → 9 %; passes 0 and 0 (ledger Q3).
- **Rule:** image observations; the gain comes after SFT teaches the model to turn image readings into moves.

## 8. The SDK was cut to what the model can use

- **Tried:** the first `minimal` SDK; most lost turns were API slips (`.offset()` on tuples, blocked imports,
  unreachable orientations) (ledger, "Findings (pilot)").
- **Rule:** the SDK text and system prompt are frozen by golden files (`packages/abc-rl/tests/golden/`,
  `tests/golden/`); a change to either is a contract change and gets a new version, never an edit in place.
