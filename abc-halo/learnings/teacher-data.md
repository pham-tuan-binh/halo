# Teacher data

The SFT warm start trains on episodes from a scripted teacher (`packages/abc-rl/src/abc_rl/teacher/`,
`dataset/make_teacher_dataset.py`) that sees privileged simulator state but writes the same cells and states the
same readings an unaided model could. Mixes: w1 = teacher-v5 + teacher-v4-c3 + perception rows
(`experiments/gemma-warm/README.md`); v6 = teacher-v6; v6c = v6 with the fixes in lesson 4; v6d = frontier-astra's
rewrite of v6c; v6e = stage 2b (`experiments/frontier/astra/v6c/STAGE-2B.md`). Results of each: [results.md](results.md).

## 1. Correction turns were blind: ask for absolutes, subtract in code

- **Tried:** teacher-v2 check turns stated the offset between gripper and target directly ("N grid units left
  of the gripper tip"), with noise added to the teacher's readings.
- **Happened:** after SFT the stated offsets did not follow the image: rank correlation of estimated vs true
  error −0.001 over 1,407 checks, right direction 24 % (random 33 %), the teacher's median offset reproduced
  (ledger Q8). Swapping the check image moved the stated offset 16 grid units while the gripper had moved 110
  (ledger Q20). Noised readings were worse than true ones: 0.117 vs 0.316 pooled reach pass (ledger Q8).
- **Why:** a directly stated offset is learned as a prior: the model copies the previous turn's number (R² 0.79
  on the previous stated dx, Board `[percept] item 2`). Absolute readings of one object are learnable
  (perception rows cut the grasp-point error from 54-59 to 21-23 units, ledger Q20).
- **Fix:** check turns state the gripper's and the target's absolute positions in the current image and the
  cell subtracts them in code (`offset_mode: subtract`, true readings): 0.316 → 0.381, paired +0.065 [+0.010,
  +0.117] (ledger Q20). w1 then reads the check image: grasp-point error at hover 9.1 grid units, base Gemma 81
  (`experiments/gemma-warm/README.md`).
- **Rule:** never train the model to state a relative quantity; train it to read absolutes and compute the rest
  in the cell. Train on true readings, not noised ones.

## 2. Stop from evidence helps reach and hurts full tasks if the failure share is not controlled

- **Tried:** teacher-v6: verify-then-`done()`, holding at the goal, give-ups that state their reading, 1,704
  full-task rows, episodes up to 20 turns (`experiments/gemma-v6/README.md`).
- **Happened:** reach at cap 20 0.497 → 0.620 (+0.122), claim precision 0.56 → 0.62; full tasks 0.057 → 0.021
  (−0.036 [−0.068, −0.006]). Half of v6's full episodes (165/336) hit the cap in a grasp loop that never closed.
- **Why (Board `[teacher] v6b item 1, DIAGNOSIS`):** the 8 % failure share was applied per stage, not per rung,
  so give-ups piled up in full tasks: 236 of 1,704 full rows (13.9 %), 131 of 387 scratch full rows (34 %);
  w1's mix had 99 successes and 1 give-up. And 12 % of kept grasp rows and 16 % of kept full rows had 5+ checks
  before closing, a re-approach tail the model copies. The memory limit dropped the 279 longest rows, all of them
  12-20-turn episodes (`experiments/gemma-v6/README.md`, step 1).
- **Rule:** set quotas (failures, give-ups) per rung and family. After every filter, count what it removed by
  rung, family and length. A model learns a stop or a give-up rate from its share of the data.

## 3. Re-reading the target only in the verify turn is not enough (v6c)

- **Tried:** v6c (Board `[teacher] v6b item 3 done → MIX v6c READY`): full and grasp rows successes only (give-ups
  13.9 % → 1.9 % of full rows), no grasp row with 6+ checks before closing, verify turns re-read the target
  (1,097 rows start from a wrong first reading, 912 catch it), v5's full successes replayed under v6's stop.
- **Happened:** no difference from w1 outside noise on any suite at cap 20; judged (pilot) 0.490 vs 0.545
  (−0.055 [−0.140, +0.025]). The grasp loop changed shape: close, miss, reopen, retry from the turn-1 target
  reading, 6 to 15 times per episode (`experiments/gemma-v6c/README.md`).
- **Rule:** the fresh reading has to drive the corrective action (re-approach from it), not only the stop.

## 4. Rewriting cells after the fact: asserts and unexecuted cells (v6d)

- **Tried:** frontier-astra's rewrite of v6c: check cells as `assert` statements; some cells and feedback
  edited without replaying them in the simulator (`experiments/gemma-v6d/README.md`; REVIEW-3 under
  `experiments/frontier/astra/v6c/`).
- **Happened:** 12,728 of 84,929 train turns contain `assert`, none keep an `if err < tol` / `else: correct`
  branch. The model then raised `AssertionError` on 538 of 7,717 assistant turns (7.0 %; w1 and v6c: 0) and
  mostly rewrote the cell with another assert. Reach at cap 20 0.328 vs v6c 0.550 (−0.223 [−0.285, −0.161]);
  judged (cap 20) 0.330 vs w1 0.550 (−0.220 [−0.300, −0.135]). The later audit found 2,679 train / 178
  validation cells that had been changed without replay, 725 / 42 of them with inherited feedback
  (Board `[frontier-astra] Original goal rows restored`).
- **Rule:** every trained cell was executed, and the feedback after it is the feedback it produced. A check is a
  branch with both outcomes (correct, or stop), never an assert. Never edit a cell without replaying the episode.

## 5. The wrist cameras were never used: an option that never reached half the specs

- **Tried:** `generate --check-view` to show a wrist view at check turns.
- **Happened:** the flag never reached from-scratch specs (only student starts), so every v5 and v6 scratch
  episode ran with the top view (Board `[teacher] Wrist views: step 1 done`). Segmentation on 200 rerun v6
  episodes: at the moment of closing, the acting wrist view shows the target between the open fingers in
  83-100 % of cases per family; the top view cannot show that relation at all.
- **Rule:** after adding a generator option, assert its effect in the rows (count rows with a wrist frame per
  spec path) before generating in bulk.

## 6. The wrist view detects a miss; the top view corrects it

- **Tried (teacher-v7w probe):** on an off-centre pre-close wrist view, two 1 cm probe moves, fit a 2x2
  wrist-image map, shift, look again.
- **Happened:** 8/27 (30 %) settled success; the fitted maps ranged from 400 to 22,000 units/m with flipping
  signs. The alternative, rise to hover, re-read the target in the top view, re-approach, wrist check, close:
  14/27 (52 %) on the same specs (Board `[teacher] Wrist-directed recovery: measured 30%` and `[teacher] Recovery
  that works`).
- **Why:** at grasp height the object fills the wrist frame and is cut by the frame edges and fingers, so its
  visible centroid jumps instead of moving with the gripper.
- **Rule:** use the wrist frame as the detector ("off-centre between the fingertips": centroid more than 80 px
  from the fingertip midpoint), and correct from a fresh top-view reading at hover. Teacher-v7's first version did
  neither: after a wrist miss it re-read from the top at the same XY, and after an empty close it re-read in 9 of
  319 cases (Board `[teacher] v7mix uploaded`).

## 7. A filter written for one purpose deleted the examples the stage was built for

- **Tried:** stage 2b was built to add recovery episodes (wrist miss, then success).
- **Happened:** of 735 teacher episodes with a wrist miss and a settled pass: 79 removed for a stop that
  contradicts the pass, 23 for reaching the cap, 249 for exceeding 24,576 tokens, **153 by the old "6 or more
  checks before the first close" rule** (written against v6's grasp loops; a recovery needs extra checks by
  construction), 37 for a hold claim without a live gap check, 8 for target displacement over 1 cm: 186 left
  (`experiments/frontier/astra/v6c/STAGE-2B.md`, "Where the teacher's 735 episodes went"). Full-task recoveries
  in the final stage: 11 training episodes, all put_relative.
- **Rule:** when a stage targets a behaviour, print a funnel of that behaviour through every filter and review
  each filter's removals before accepting the stage.

## 8. Converting ABC's recorded demonstrations into code was dropped

- **Tried:** traj-v1 and traj-v2 turned ABC's expert recordings (the `sim_224` release, Apache-2.0) into cells:
  traj-v1 replayed the expert's key poses, traj-v2 kept only the recording's plan as a short program on five SDK
  calls (`baseline-sample/traj2code/README.md`; `abc_rl/traj2code/`, `scripts/make_traj_dataset.py`).
- **Happened:** a recording contributes "only discrete and scalar choices" (arm, grasp tilt, lift height, meeting
  point, release point); every reading a turn states was written in from the simulator's true values at
  generation time, and recordings hold no text, so no reasoning either (same README, "What the recording
  contributes", "True readings"). Hand-overs lost much in conversion: with the receiver's grasp computed from the
  giver's live pose, 11 of 33 measured runs succeeded, against 14 of 33 with the exact recorded relative pose (same
  README). The calibration probe at the start of each episode was invented for the cells and solved backwards from
  the recorded grasp: stage 2b's review excluded all 1,080 recorded-trajectory train rows (791 unaided with a
  back-solved probe, 289 aided) (`experiments/frontier/astra/v6c/REVIEW-2.md`); of all 1,134 flagged v6-traj
  rows (train and validation), 104 were full unaided hand-overs (Board `[frontier-astra] Second-review build A–D`). traj-v2 did give the 9B its first full-task
  passes (put_relative 16/80, handover 10/80 completed; ledger Q7), but no Gemma adapter we would submit uses it:
  w1's mix has no traj rows (`experiments/gemma-warm/README.md`), and v6e's stage 2b excludes them. v6 (1,229 traj
  rows) and v6c (1,134) carried them.
- **Why dropped:** decisions without the readings and reasoning behind them teach the model to act on numbers it
  did not read; the probe that made them look grounded was solved from the answer; our results came from the
  scripted teacher. The user removed the conversion from the final repository (Dec 7).
- **Rule:** every number a cell uses must come from something the model saw in an earlier observation. A row
  whose action was computed backward from the known result is privileged and is dropped. The teacher has no
  full-task policy for handover or spell, so those families have rung rows only.

## 9. Name every constant prior in the teacher

- **Happened:** the teacher's goal-start cells use a fixed top-camera scale `S = [[0, -670], [-780, 0]]`
  (`NOMINAL_SCALE` in `abc_rl/teacher/policy.py`), a workspace-centre prior, in all 2,482 goal rows. Replacing it
  with the local camera map changes at least one stop-or-correct decision in 109 of 2,482 rows (4.39 %), the
  initial decision in 8 (STAGE-2B.md, "Known limits"). The lead kept the rows; it was first reported as an
  unmeasured camera matrix and excluded, then restored (Board `[frontier-astra] Fixed camera prior retained`).
- **Rule:** a prior in teacher code is named and documented as a prior, and its effect on decisions is audited
  before a reviewer has to find it.

## 10. Count tokens exactly, with the real processor

- **Happened:** the rows' `tokens_est` undercounted Gemma rows by about 30 % (Board `[smoke27] CORRECTION to my
  note above`); exact counts with the model's tokenizer, our template and the processor's image expansion (267
  tokens per 640x480 frame) match the collator within 1 token (`experiments/gemma-warm/README.md`).
- **Rule:** `max_length` and every length filter use exact counts (`count_tokens.py` / `link_rows.py`).

## 11. Student-state data depends on an adapter

- **Happened:** teacher-v4 and teacher-v5's student stages roll out a student adapter (Qwen3.5-9B
  `warmstart-v3-true/checkpoint-726`) and run the teacher from its states (`infra/sft/teacher_v4.sh`,
  `teacher_v5.sh`). Regenerating those rows from scratch needs that adapter.
- **Rule:** publish a stage's inputs (`starts.jsonl` and state snapshots) with its rows, so the stage can be
  rerun from the published starts (`teacher_v5.sh STAGE=starts`) without the student.
