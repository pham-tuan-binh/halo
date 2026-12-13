# Final results

The page the writeup and the article are written from. Every number has its source next to it: a file in this
repository (paths from `abc-halo/`), a run record, or a post on the team's board (`docs/COORDINATION.md` in the outer
workspace, cited by its heading). Nothing here is rounded beyond its source. Where two sources disagree, both are shown.

**The submitted model is `selfwin-1486`.** The self-training stage passed its rule against RL step 70 on Dec 11, and
its checkpoint is the final model ([selfwin.md](selfwin.md)). Its numbers are in section j, from
`results/selfwin/phase3-eval.md`. Sections a to i stand as written for the conditions through RL step 70, and "the
final model of this page" there means step 70.

**The final model of this page** is the RL checkpoint `long12` step 70 (`gs://abc-ggrpo-ckpt-0/long12/checkpoint-70`): a LoRA adapter
(rank 64, alpha 128, q/k/v/o) trained by Halo's environmental GRPO on top of the SFT model `one-3980`
(`gs://abc-one-ckpt-0/checkpoint-3980`, merged into `google/gemma-4-26B-A4B-it` @ `4d7ae498`). Names used below:

| Name | What it is |
|---|---|
| base | `google/gemma-4-26B-A4B-it` @ `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, served with our chat template |
| `one-3980` (SFT) | the last step of SFT run `one` on the published dataset, merged into base |
| RL step 30 / step 70 | `long12` checkpoints 30 / 70 on top of `one-3980` |
| w1, v6e | earlier SFT models (`gemma-warm` step 2678, `gemma-v6e` step 3462), trained on data with the privileged-height leak |

## a. Judged eval (the competition's metric)

**Conditions.** `python abc-halo/run.py judged-eval --model <m> --seed N` (`finetune.eval_command`). Contract
`configs/signal-v3-cap20.yaml`: silent 20-turn cap, every image kept, unaided profile `minimal_v2_unaided`, mild
perturbations, temperature 0.7, top-p 0.95, one sample per item, the episode ends when the task's success check
passes. 200 reach_above / reach items per seed: the same 100 fixed items every seed, plus 50 fresh eval and 50 fresh
held-out items drawn from the seed. Seeds 1, 2, 3. Served by Halo's vLLM 0.32.0 image on one H100. 0 invalid episodes
in all 9 runs. Paired differences: same seed, same item; the 95 % interval resamples items within each seed, 2,000
draws (`evaluation/judged3_report.py`).
Source: `results/judged/judged3-base-one-rl70.md` and `.json` (commit b959994d; base and `one-3980` first in
429568a5); run records copied to `results/judged/judged3-runs/` (seed 1 of `one-3980` in
`results/judged/judged-step3980-seed1/`).

| Model | Seed 1 | Seed 2 | Seed 3 | Mean (sd) | Fixed 100 / fresh eval 50 / fresh held-out 50, mean of seeds |
|---|---|---|---|---|---|
| base | 0.070 | 0.035 | 0.055 | **0.0533** (0.0176) | 0.057 / 0.047 / 0.053 |
| `one-3980` (SFT) | 0.570 | 0.515 | 0.480 | **0.5217** (0.0454) | 0.563 / 0.520 / 0.440 |
| **RL step 70** | 0.595 | 0.535 | 0.565 | **0.5650** (0.0300) | 0.647 / 0.473 / 0.493 |

Per seed and part (success rate):

| Model, seed | Fixed 100 | Fresh eval 50 | Fresh held-out 50 | Wall s |
|---|---|---|---|---|
| base 1 / 2 / 3 | 0.09 / 0.02 / 0.06 | 0.06 / 0.04 / 0.04 | 0.04 / 0.06 / 0.06 | 1405.8 / 1318.2 / 1329.5 |
| `one-3980` 1 / 2 / 3 | 0.57 / 0.57 / 0.55 | 0.70 / 0.50 / 0.36 | 0.44 / 0.42 / 0.46 | 971.3 / 937.7 / 1189.6 |
| RL step 70, 1 / 2 / 3 | 0.65 / 0.64 / 0.65 | 0.58 / 0.42 / 0.42 | 0.50 / 0.44 / 0.54 | 1059.8 / 969.6 / 1058.5 |

| Paired, 3 seeds | All (600 items) | Fixed (300) | Fresh eval (150) | Fresh held-out (150) |
|---|---|---|---|---|
| `one-3980` − base | **+0.468 [+0.427, +0.512]** | +0.507 [+0.450, +0.567] | +0.473 [+0.393, +0.553] | +0.387 [+0.300, +0.473] |
| RL step 70 − base | **+0.512 [+0.470, +0.555]** | +0.590 [+0.533, +0.647] | +0.427 [+0.340, +0.513] | +0.440 [+0.360, +0.520] |
| RL step 70 − `one-3980` | **+0.043 [+0.002, +0.088]** | +0.083 [+0.020, +0.150] | −0.047 [−0.133, +0.033] | +0.053 [−0.033, +0.140] |

**The RL gain over SFT comes from the 100 fixed items.** The same 100 items appear at every seed, and they are the
reach rows the RL run's own mid-run evals watched. On them RL − SFT is +0.083 [+0.020, +0.150]. On the 300 fresh items
(150 fresh eval, 150 fresh held-out) both intervals include zero: −0.047 [−0.133, +0.033] and +0.053 [−0.033, +0.140].
The overall +0.043 [+0.002, +0.088] barely excludes zero. The SFT gain over base holds on every part, fresh held-out
items included.

**Earlier base number on another contract.** Base was first judged on Dec 5 under the GRPO pilot's contract (7 turns,
turn count shown, images of the last 2 turns): 0.04 at seed 1 (`runs/smoke27/abc-judged/google_gemma-4-26B-A4B-it-s1/judged.json`,
contract `configs/grpo-pilot-9b-reach.yaml`). The 0.070 above is seed 1 under the cap-20 contract. Only the cap-20
numbers are comparable with the models above.

## b. Fixed rows at cap 20, deployment mode: the RL run

**Conditions.** The team's fixed rows (seeds 1602-1604, sha256-checked): reach 50 rows, reach_above 50, touch 17,
grasp_lift 15, full tasks 42 (put_relative, grab_from_clutter and handover 10 rows each, the two bottle tasks 6 each),
8 samples per row, unaided, contract v3, deployment mode (`end_on_success: false`: only `done()`, the silent cap or the
physics budget ends an episode), silent cap 20, temperature 0.7. Checkpoints served as a LoRA on the merged start.
Paired by row, 95 % row bootstrap, 2,000 draws (`evaluation/analysis/evaltable.py`).
Source: `results/rl/long12-evals.md` (commit 5e7f544f); family counts from the board,
`[gemma-grpo] Final eval: step 70 vs step 30 vs one-3980`.

| Rung (rows) | Start `one-3980` | Step 30 | Step 70 | 70 − start [95 %] | 70 − 30 [95 %] |
|---|---|---|---|---|---|
| reach (50) | 0.593 | 0.605 | 0.647 | **+0.055 [+0.005, +0.102]** | +0.043 [−0.005, +0.095] |
| reach_above (50) | 0.652 | 0.637 | 0.632 | −0.020 [−0.077, +0.035] | −0.005 [−0.058, +0.043] |
| reach + reach_above (100) | 0.623 | 0.621 | 0.640 | +0.018 [−0.020, +0.054] | +0.019 [−0.016, +0.054] |
| touch (17) | 0.706 | 0.691 | 0.750 | +0.044 [−0.088, +0.162] | +0.059 [−0.022, +0.147] |
| grasp_lift (15) | 0.317 | 0.458 | 0.425 | **+0.108 [+0.008, +0.217]** | −0.033 [−0.117, +0.042] |
| full tasks (42) | 0.116 | 0.158 | 0.155 | **+0.039 [+0.006, +0.077]** | −0.003 [−0.033, +0.024] |

The reach + reach_above row comes from the board post, not from `long12-evals.md`, which lists the two rungs
separately. Step 30 − start on full tasks: +0.042 [+0.006, +0.077] in the file, +0.042 [+0.009, +0.077] in the lead's
own count (a different bootstrap draw; board, `[gemma-grpo] RL over the cap`).

Full tasks by family, successes / episodes (start → step 30 → step 70): grab_from_clutter 21/80 → 24/80 → 26/80;
put_relative 14/80 → 23/80 → 23/80; handover 4/80 → 6/80 → 3/80; bottle_placement and bottle_throw 0/48 at all three.

Cap 7, deployment mode (step 30 only; step 70 was not run at cap 7), step 30 − start: reach +0.015 [−0.037, +0.070],
reach_above +0.025 [−0.033, +0.085], touch +0.029 [−0.037, +0.096], grasp_lift −0.067 [−0.142, +0.008], full −0.012
[−0.039, +0.009] (`long12-evals.md`).

Wrist checks at cap 20, counted on the kept trajectories (not paired by row; `long12-evals.md`):

| | Start | Step 30 | Step 70 |
|---|---|---|---|
| Full tasks: pre-close wrist decisions | 472 | 497 | 494 |
| Full tasks: called negative | 133 (0.28) | 124 (0.25) | 140 (0.28) |
| Full tasks: closes after a positive call that came back empty | 174 of 324 (0.54) | 219 of 360 (0.61) | 191 of 344 (0.56) |
| grasp_lift: pre-close wrist decisions | 147 | 128 | 135 |
| grasp_lift: called negative | 25 (0.17) | 20 (0.16) | 26 (0.19) |
| grasp_lift: empty closes after a positive call | 50 of 118 (0.42) | 29 of 106 (0.27) | 36 of 108 (0.33) |

**Two evaluations of the start disagree slightly.** `one-3980` was evaluated twice on these rows at cap 20: by
smoke27's run `one` (job 7) and by the RL run's start reference (job 9). The table above pairs the RL checkpoints with
job 9. Both are independent samples of the same checkpoint at temperature 0.7 (the server is not seeded):

| `one-3980`, cap 20, deployment | smoke27 (`results/sft/analysis.md`, `experiments/one/README.md`) | RL start reference (`long12-evals.md`) |
|---|---|---|
| reach + reach_above (100) | 0.624 | 0.623 |
| reach (50) / reach_above (50) | 0.610 / 0.637 (from the board, `[gemma-grpo] HIGHER CAP?`) | 0.593 / 0.652 |
| touch (17) | 0.735 (from the board, `[gemma-grpo] HIGHER CAP?`) | 0.706 |
| grasp_lift (15) | 0.325 | 0.317 |
| full tasks (42) | 0.113 | 0.116 |
| full-task passes: clutter / put_relative / handover | 24 / 10 / 4 of 80 | 21 / 14 / 4 of 80 |
| full tasks: empty closes after a positive wrist call | 212 of 351 | 174 of 324 |

**Base model on the fixed rows.** Base was never run on the fixed rows at cap 20 or in deployment mode. It was run
once at cap 7 with the success check on (standard mode), on the same rows (sha256 = bigbase's):

| Standard mode, cap 7, 8 samples | Base | `one-3980` |
|---|---|---|
| reach + reach_above (100 rows) | 0.046 [0.030, 0.065] | 0.579 [0.514, 0.642] |
| touch + grasp_lift (32 rows) | 0.086 [0.035, 0.145] (touch 0.154, grasp_lift 0.008) | 0.523 [0.391, 0.668] |
| full tasks (42 rows) | 0.000 [0.000, 0.000] | 0.045 [0.015, 0.083] |

Sources: base from `experiments/gemma-warm/README.md` and `results/rungs2.md`, `results/full.md`; `one-3980` from
`results/sft/analysis.md`. The two columns are separate runs (not paired); the intervals are each run's own
row bootstrap.

## c. The three SFT models

**Conditions** as in b (cap 20, deployment mode) and a (judged eval). w1 and v6e were judged at seed 1 only.
Sources: `results/sft/analysis.md`, `experiments/one/README.md` (grasp_lift alone).

| Cap 20 deployment, final pass | w1 (2678) | v6e (3462) | `one-3980` | `one` − w1 [95 %] | `one` − v6e [95 %] |
|---|---|---|---|---|---|
| reach + reach_above (100) | 0.497 [0.426, 0.571] | 0.589 [0.519, 0.656] | 0.624 [0.554, 0.693] | +0.126 [+0.061, +0.193] | +0.035 [−0.027, +0.096] |
| touch + grasp_lift (32) | 0.574 [0.457, 0.692] | 0.582 [0.457, 0.711] | 0.543 [0.406, 0.676] | −0.031 [−0.129, +0.070] | −0.039 [−0.149, +0.063] |
| grasp_lift alone (15) | 0.450 | 0.433 | 0.325 | −0.125 [−0.233, −0.025] | −0.108 [−0.250, +0.025] |
| full tasks (42) | 0.057 [0.027, 0.092] | 0.137 [0.068, 0.217] | 0.113 [0.048, 0.185] | +0.057 [+0.006, +0.118] | −0.023 [−0.086, +0.039] |
| Judged eval, seed 1, 200 items | 0.550 [0.480, 0.620] | 0.520 [0.445, 0.590] | 0.570 [0.505, 0.635] | +0.020 [−0.055, +0.100] | +0.050 [−0.030, +0.140] |
| Judged eval, seed 1, 50 held-out | 0.340 [0.220, 0.480] | 0.380 [0.240, 0.520] | 0.440 [0.300, 0.580] | +0.100 [−0.060, +0.260] | +0.060 [−0.121, +0.260] |

**w1 and v6e trained on data with the privileged-height leak.** In every teacher version from v4 to v7w2, a restored
start's first probe cell moved to the object's true top plus a margin, a number the model had not seen. Share of action
rows carrying it: w1 7,210 to 7,431 of 10,542 (68.4 to 70.5 %); v6e 3,577 to 3,647 of 18,003 (19.9 to 20.3 %); the range
depends on whether a literal 0.11 counts (board, `[teacher -> lead] bulk-fixed launched; gate passed; v6e/w1 answer`).
`one`'s data has 0 such rows: the generator's `select.privileged_numbers` rejected 0 and the published-data scan found
0 (board, `[teacher -> smoke27, hfdata] Rebuilt training set ready` and `[hfdata] bulk-fixed-r2 staged`). The three
datasets also differ in mix, size and teacher version, so these comparisons do not isolate the leak.

## d. General check

**What it is.** Our own stand-in for the judges' general check, which is not published: 400 fixed text-only items, 100
per category, scored by code. Instruction following: IFEval prompts with our checkers for 22 instruction types (strict,
prompt-level). Knowledge: MMLU, one question per subject then random. Math: GSM8K, the final number. Tool use: BFCL v3
simple, one JSON call from a schema in the prompt (not native tool calling). Greedy (temperature 0), the model's own
(hub) chat template, Halo's vLLM image. Paired differences, 95 % item bootstrap. With 100 items a category it resolves
differences of about 5 points, not 1 to 2. Sources: `general_check/README.md`; `results/sft/analysis.md`
(base, w1, v6e, `one`); `results/general/general-check-rl70.md` (RL step 70).

| Category (100 items) | Base | w1 | v6e | `one-3980` | RL step 70 | RL step 70 − base | RL step 70 − `one-3980` |
|---|---|---|---|---|---|---|---|
| instruction | 0.88 [0.81, 0.94] | 0.88 | 0.89 | 0.88 [0.81, 0.94] | 0.89 [0.82, 0.95] | +0.01 [−0.03, +0.06] | +0.01 [−0.04, +0.06] |
| knowledge | 0.82 [0.75, 0.89] | 0.80 | 0.82 | 0.84 [0.77, 0.91] | 0.83 [0.76, 0.90] | +0.01 [−0.04, +0.05] | −0.01 [−0.03, +0.00] |
| math | 0.93 [0.88, 0.97] | 0.93 | 0.94 | 0.95 [0.90, 0.99] | 0.95 [0.90, 0.99] | +0.02 [−0.02, +0.06] | +0.00 [+0.00, +0.00] |
| tool | 0.94 [0.89, 0.98] | 0.93 | 0.93 | 0.93 [0.88, 0.98] | 0.93 [0.88, 0.98] | −0.01 [−0.03, +0.00] | +0.00 [+0.00, +0.00] |

No category drops beyond its interval for any model. Worst against base: w1 knowledge −0.02 [−0.06, +0.02], v6e,
`one-3980` and RL step 70 tool −0.01 [−0.03, +0.00].

## e. Reasoning on vs off, `one-3980`

**Conditions.** The judged eval (as in a) at seeds 1 and 2, with reasoning on: `configs/signal-v3-cap20-think.yaml`,
reasoning effort medium, thoughts of earlier turns not carried, 8,192 tokens a turn with the last 1,536 kept for the
answer. Paired by item, 95 % interval resampling items within each seed. Source: `results/sft/reasoning-on.md`
and `reasoning-on-episodes.md` (commit a5a70376).
**Caveat:** `one-3980` was trained with reasoning off (an empty thought block on every training turn), so this measures
reasoning on as a setting outside its training, not whether reasoning could help a model trained with it.

| | Seed 1 | Seed 2 | Mean |
|---|---|---|---|
| Reasoning off | 0.570 | 0.515 | 0.5425 |
| Reasoning on | 0.215 | 0.205 | 0.2100 |

On − off, pooled over 400 items: **−0.333 [−0.390, −0.273]**; fixed −0.370 [−0.450, −0.290], fresh eval −0.360
[−0.480, −0.230], fresh held-out −0.230 [−0.330, −0.120]. With reasoning on: 12.29 turns an episode vs 4.44; 187 of 400
episodes run all 20 turns (off: 1); 116 thinking tokens a turn on average, no turn at the token cap; 6.2 % of turns
without a complete cell (off 0.0 %); wall time 4,308 and 4,612 s per 200 episodes vs 971 and 938 s. Seed 3 and the arm
with unchanged token caps were not run (decision; budget).

## f. The RL run as it happened

Sources: board posts of gemma-grpo from Dec 8 to Dec 10 (`[gemma-grpo] HIGHER CAP?`, `Job 12 ran out of memory`,
`long12 step 3 measured`, `Job 16 was preempted`, `Relaunched as job 22`, `RL over the cap`, `Final eval`), the configs
`configs/grpo-gemma4-rl-cap12.yaml` and `train/rl.sky.yaml`, and `checkpoint-70/trainer_state.json`
as read on the board.

- **Start:** `one-3980`, merged into base; a fresh LoRA rank 64, alpha 128 on q/k/v/o.
- **Algorithm:** Halo's environmental GRPO with Halo's reference values for this model: DAPO loss, beta 0, clip 0.2,
  groups of 8, sampling temperature 1.0 and top-p 1.0, learning rate 3e-6 with 10 warmup steps and a cosine schedule
  to 0 at a 90-step horizon (`STEPS=90`; the config file's `max_steps: 200` was overridden). Learning rate at step 60
  9.81e-7, at step 70 4.82e-7 (16 % of the peak).
- **Episodes:** deployment mode (`end_on_success: false`), reward = the task's settled improvement over the reset,
  silent **cap 12** (cap 20 measured too long for memory: rows to ~35k tokens at p90 for full tasks).
- **Batch:** 96 episodes a step (12 groups of 8, 16 per rank on 6 trainer ranks), two rollout servers, 8x H100.
- **Row cap:** each turn is its own training row; rows over the cap are left out of the loss (the earlier turns of the
  episode still train). 26k and then 18k ran out of memory; steps 1-5 trained at **18k**, everything after at
  **15.5k** (0.16-0.20 of turn rows over the cap at 15.5k).
- **Task pool and mix:** reach 0.200, reach_above 0.200, touch 0.176, grasp_lift 0.176, carry_to 0.134, full 0.114 of
  rows (full = put_relative, grab_from_clutter, handover; the bottle full tasks not in the pool), from the variance
  measured on the start at cap 12 (4 rows × 8 samples per task, 1,024 episodes).
- **Length:** 70 steps. The planned stop was 60, enforced by a watcher on the VM; preemptions after steps ~50, ~55 and
  ~60 replaced the VM, a recovery keeps only the launch settings (`STOP_AT=70`), so the run trained on to 70
  (`checkpoint-70`, Dec 10 13:32 UTC).
- **Step time:** steady 800-860 s; a cold first step after a start or a restart 1,231-1,627 s.
- **Launches and recoveries:** jobs 8, 10, 12-15 and 17 ran out of memory, failed in setup or were stopped before a
  step counted; job 16 trained steps 1-5 (one recovery), job 19 steps 6-10 (one recovery; its step 11 was never
  checkpointed), job 22 steps 11-70 with 5 recoveries on 6 VMs (europe-west2-b), about 6 h lost between checkpoints
  50 and 60. Jobs 18, 20 and 21 never had a VM.
- **Training success / reward on each step's own rows** (rows differ every step, so single steps are noisy): steps 1-3
  0.365 / 0.333 / 0.323 (18k), step 11 0.156; averages steps 31-40 ≈ 0.30 / 0.40, 41-50 ≈ 0.39 / 0.49, 51-60 ≈
  0.36 / 0.46, 61-70 ≈ 0.37 / 0.46; best step 48 0.542 / 0.65. A rerun of step 11 on the same rows gave 0.115 vs 0.156:
  the low values follow the rows drawn, not a falling policy.
- **Signal health:** |log-ratio| ≤ 0.0013, grad norm 0.003-0.015 (one 0.031 at step 26), no IS masking.
- **Mid-run evals:** start reference (job 9), step 15 quick eval (job 23), step 30 (job 24), step 70 (job 27).
- **Cost:** see g.

## g. Costs

All amounts below are estimates: machine time times the listed price of the region the machine ran in (catalogue or
spot list prices), as the agents posted them. None is from the cloud bill. Egress and the SkyPilot jobs controller are
not in them unless named.

| Item | Estimate | Source |
|---|---|---|
| SFT run `one` (data copy, training, merge, all its evals) | ≈ $256 VM (15 h 15 min × $16.80/h), + image egress estimated at $12-20, + controller share: ≈ $270-280 | board, `[smoke27] one-3980 full report` |
| Its pipeline test before launch | $5.52 | board, `[smoke27] one: job 6 cancelled` |
| One-version teacher data (trials, two bulk runs, the rows rebuild) | ≈ $81 | board, `[teacher -> smoke27, hfdata] Rebuilt training set ready` |
| Dataset staging and upload to the Hub | $2.74 | board, `[hfdata] Uploaded PRIVATE` |
| RL, everything (control, smokes, failed launches, the run, mid-run and final evals) | ≈ $1,261 against a $1,200 cap (≈ $1,233 before the final eval; job 22 alone ≈ $487) | board, `[gemma-grpo] RL over the cap` and `Final eval` |
| RL, the lead's own count at the ≈ $1,249 point | ≈ $1,286 (≈ $37 higher than gemma-grpo's) | same post, quoting the lead |
| Judged eval at 3 seeds: base ≈ $6.5, `one-3980` seeds 2-3 ≈ $3.2, RL step 70 ≈ $4.7; general check on RL step 70 ≈ $1.2 | ≈ $15.6 | board, `[smoke27] Judged eval at 3 seeds` |
| Reasoning-on eval | ≈ $9.4 | board, `[smoke27] Reasoning ON ... final` |
| SkyPilot jobs controller | $15.08 listed after 3 d 11 h (n4-standard-4) on Dec 9 | `sky cost-report`, Dec 9 |

The totals from the Google Cloud bill are not in this record. Earlier development runs (9B pilots, w1, v6 to v6e, the studies)
each have their own post; they are not summed here.

## h. What is not measured

- **Base on the fixed rows at cap 20 or in deployment mode:** never run. Base vs SFT on fixed rows exists only at cap 7
  with the success check on (section b).
- **RL step 70 on the fixed rows at cap 7:** not run (step 30 was).
- **The RL − SFT gain on fresh items:** three seeds give 300 fresh items, and both fresh-item intervals include zero.
  More seeds were not run.
- **w1 and v6e on the judged eval** beyond seed 1.
- **The GPU memory effect of commit d532579d** (image patches kept on the host until a scoring chunk selects them):
  no run measured memory with and without it. The relaunch at a 26k row cap still ran out of memory with it applied
  (board, `[gemma-grpo] Job 14`).
- **Reasoning on:** seed 3, the arm with unchanged token caps, and any model trained with reasoning on.
- **The RL seed:** `configs/grpo-gemma4-rl-cap12.yaml` sets none; the trainer's default applies (not verified here).
- **The general check** is our own 400-item stand-in; the judges' check is not published.
- **A real robot:** the serving package for the user's arms exists (`serve/`, commit 905889d2) but no
  result on hardware is recorded in the repository.
- **The project's total cost** from the cloud bill.

## i. What the article can say, and what it must not

Can state:
1. On the judged eval (200 reach items a seed, three seeds), the base model succeeds 0.0533 of the time, the SFT model
   `one-3980` 0.5217 and the final RL model 0.5650 (section a).
2. SFT is the large step: +0.468 [+0.427, +0.512] over base on 600 paired items, and +0.387 [+0.300, +0.473] on fresh
   held-out items the model never saw (section a).
3. RL on top of SFT adds +0.043 [+0.002, +0.088] on the judged eval, all of it on the 100 fixed items its own evals
   watched (+0.083 [+0.020, +0.150]); on fresh items the change is within noise (section a).
4. On the hardest tasks, run in deployment mode with a 20-turn cap, RL raised full-task success from 0.116 to 0.155
   (+0.039 [+0.006, +0.077], 42 rows × 8): grab_from_clutter 21 → 26 and put_relative 14 → 23 of 80; the two bottle tasks
   stayed at 0 (section b).
5. RL raised grasp_lift from 0.317 to 0.425 (+0.108 [+0.008, +0.217], 15 rows × 8) (section b).
6. Neither stage cost general ability on our 400-item check: the largest drop against base is −0.01 [−0.03, +0.00] on
   tool use (section d).
7. Turning reasoning on for the SFT model, trained with it off, lowered judged success from 0.5425 to 0.2100 (−0.333
   [−0.390, −0.273], two seeds), at about 4.6 times the wall time (section e).
8. The final training set contains no number the model has not seen; the earlier SFT models' data had a privileged
   object height in 19.9 to 70.5 % of action rows (section c).

Must not state:
- "RL improved reaching": at cap 20 reach_above moved −0.020 [−0.077, +0.035] and reach + reach_above +0.018
  [−0.020, +0.054]; only reach alone excludes zero, and on the judged eval's fresh items RL − SFT includes zero.
- "RL generalises to new scenes": the judged gain is on the 100 fixed items the run's evals watched.
- "Fixing the height leak caused the gain over w1 and v6e": the datasets differ in mix, size and teacher version too.
- Any comparison of base against the final model at cap 20 on fixed rows, or "x times better than base" on full tasks:
  base was not run there, and its cap-7 full-task rate is 0.
- "RL made the wrist check reliable": closes after a positive wrist call still come back empty 0.56 of the time on full
  tasks at step 70 (0.54 at the start).
- Anything about a real robot until a result is recorded.

## j. The submitted model: self-training on top of RL step 70

**What it is.** `selfwin-1486` (`gs://abc-selfwin-ckpt-0/checkpoint-1486`): a LoRA of rank 32 trained for one epoch,
1,486 steps at learning rate 5e-5, from the merged RL step 70, on 8,340 of that model's own winning episodes plus
4,170 teacher rows. Published merged at `binhpham/gemma-4-26B-A4B-abc-code-as-policy`. How the rows were made:
`results/selfwin/phase1-rollouts.md`, `phase2-sft.md`.

**Conditions** as in a (judged eval, seeds 1-3) and b (fixed rows at cap 20, deployment mode).
Source: `results/selfwin/phase3-eval.md`, `phase3-judged-four-models.md`.

| Model | Seed 1 | Seed 2 | Seed 3 | Mean (sd) | Fixed 100 / fresh eval 50 / fresh held-out 50, mean of seeds |
|---|---|---|---|---|---|
| RL step 70 | 0.595 | 0.535 | 0.565 | 0.5650 (0.0300) | 0.647 / 0.473 / 0.493 |
| **`selfwin-1486`** | 0.630 | 0.625 | 0.600 | **0.6183** (0.0161) | 0.660 / 0.593 / 0.560 |

| Paired, 3 seeds | All (600 items) | Fixed (300) | Fresh eval (150) | Fresh held-out (150) |
|---|---|---|---|---|
| `selfwin-1486` − base | **+0.565 [+0.525, +0.605]** | +0.603 [+0.547, +0.657] | +0.547 [+0.460, +0.633] | +0.507 [+0.420, +0.587] |
| `selfwin-1486` − RL step 70 | **+0.053 [+0.013, +0.092]** | +0.013 [−0.040, +0.067] | +0.120 [+0.047, +0.193] | +0.067 [−0.007, +0.147] |

**The gain over RL is on the fresh items**, the reverse of the RL stage: on the 100 fixed items the interval includes
zero.

| Fixed rows, cap 20, deployment mode, 8 samples a row | Rows | RL step 70 | `selfwin-1486` | Paired difference [95 %] |
|---|---|---|---|---|
| reach | 50 | 0.647 | 0.650 | +0.003 [−0.062, +0.060] |
| reach_above | 50 | 0.632 | 0.767 | +0.135 [+0.072, +0.203] |
| touch | 17 | 0.750 | 0.801 | +0.051 [−0.015, +0.125] |
| grasp_lift | 15 | 0.425 | 0.475 | +0.050 [−0.067, +0.167] |
| full tasks | 42 | 0.155 | 0.167 | +0.012 [−0.030, +0.057] |

Only reach_above moves beyond its interval; no rung drops. Serving differs in one respect: step 70 was served as its
LoRA on the merged start, `selfwin-1486` fully merged.

**General check**, 100 items per category, against base: instruction 0.89 (+0.01 [−0.03, +0.06]), knowledge 0.83
(+0.01 [−0.03, +0.05]), math 0.95 (+0.02 [−0.02, +0.06]), tool 0.92 (−0.02 [−0.05, +0.00]).
