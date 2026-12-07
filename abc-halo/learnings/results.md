# Results: every evaluated adapter

One table per evaluation setting. Model: `google/gemma-4-26B-A4B-it` at revision `4d7ae498…`, LoRA r32/a64 on
q/k/v/o plus native expert LoRA, one epoch from the base model, unless the row says otherwise. Every number is a
settled pass rate (success after the 0.5 s settle) with a 95 % row-bootstrap interval where the source gives one.

## Settings

- **Fixed rows**: reach (`reach` + `reach_above`, generator seed 1602, 100 rows), touch + grasp_lift (seed 1603,
  32 rows), full tasks (seed 1604, 42 rows), 8 samples per row, unaided, rollout contract v3, T 0.7, our Gemma
  template, merged adapter served by `halo:vllm-0.32.0` on one H100. Rows are checked against
  `abc-halo/baseline-sample/bigbase/rows.sha256`.
- **Standard**: the success check ends the episode, silent cap 7.
- **Deploy 7 / Deploy 20**: deployment mode (`end_on_success: false`: only `done()`, the silent cap or the physics
  budget ends an episode), silent cap 7 or 20. Cap 20 is the headline since Dec 7.
- **Judged**: `python abc-halo/run.py judged-eval --seed 1`, 200 items (100 fixed + 50 fresh eval + 50 fresh
  held-out). "Pilot" = the old default contract (`configs/grpo-pilot-9b-reach.yaml`: 7 turns, turn count shown,
  2 turns of images); "cap 20" = `configs/signal-v3-cap20.yaml`, the default since Dec 7.

## Fixed rows, standard (detector on, cap 7)

| Adapter | Reach | Touch + grasp_lift | Full tasks | Source |
|---|---|---|---|---|
| base Gemma | 0.046 [0.030, 0.065] | touch 0.154, grasp_lift 0.008 | 0.000 (0/336) | `experiments/gemma-warm/README.md`; Board `[smoke27] base Gemma under c3` |
| w1 step 1250 | 0.492 | touch 0.654, grasp_lift 0.300 | 0.027 | `experiments/gemma-warm/README.md` |
| **w1 step 2678** | **0.619** [0.547, 0.684] | 0.570 [0.430, 0.711] (touch 0.743, grasp_lift 0.375) | 0.051 [0.015, 0.092] | `experiments/gemma-warm/README.md`, `results/rungs2.md`, `results/full.md` |
| v6 step 1250 | 0.446 | 0.426 | 0.024 | `experiments/gemma-v6/README.md` |
| v6 step 2644 | 0.609 [0.537, 0.676] | 0.523 [0.395, 0.652] | 0.009 [0.000, 0.021] | `experiments/gemma-v6/results/standard-vs-w1-*.md` |
| v6c step 2675 | 0.522 [0.451, 0.596] | 0.531 [0.406, 0.656] | 0.042 [0.021, 0.068] | `experiments/gemma-v6c/results/compare.md` |
| v6d step 2673 | 0.323 [0.270, 0.375] | 0.359 [0.262, 0.461] | 0.027 [0.012, 0.045] | `experiments/gemma-v6d/results/analysis.md` |
| v6e | not measured yet | | | training on stage 2b, step 793 of 3,462 at 05:34 UTC Dec 7 (Board `[smoke27] v6e progress`) |

The w1 reach interval differs by bootstrap draw between sources: [0.547, 0.684] in the README, [0.549, 0.688] in
`results/deploy.md`, [0.546, 0.689] in `gemma-v6c/results/compare.md`. The point value agrees.

## Fixed rows, deployment mode

| Adapter | Reach, cap 7 | Reach, cap 20 | T+G, cap 7 | T+G, cap 20 | Full, cap 7 | Full, cap 20 | Source |
|---|---|---|---|---|---|---|---|
| **w1 2678** | 0.575 [0.497, 0.642] | 0.497 [0.426, 0.571] | 0.539 [0.406, 0.672] | 0.574 [0.457, 0.692] | 0.060 [0.021, 0.107] | 0.057 [0.027, 0.092] | `experiments/gemma-v6c/results/compare.md` |
| v6 2644 | 0.603 [0.527, 0.672] | **0.620** [0.547, 0.690] | 0.520 [0.387, 0.645] | 0.594 [0.477, 0.711] | 0.009 [0.000, 0.021] | 0.021 [0.006, 0.042] | same |
| v6c 2675 | 0.551 [0.474, 0.623] | 0.550 [0.477, 0.623] | 0.535 [0.406, 0.660] | 0.605 [0.477, 0.723] | 0.057 [0.021, 0.095] | 0.051 [0.027, 0.079] | same |
| v6d 2673 | 0.325 [0.271, 0.380] | 0.328 [0.272, 0.384] | 0.363 [0.254, 0.469] | 0.387 [0.301, 0.477] | 0.033 [0.015, 0.057] | 0.039 [0.021, 0.060] | `experiments/gemma-v6d/results/analysis.md` |

`experiments/gemma-warm/results/deploy.md` gives w1's cap-20 reach interval as [0.425, 0.565] (point value
agrees). `experiments/gemma-v6/README.md` gives v6 − w1 at cap 20 as reach +0.122 [+0.061, +0.185] and
touch + grasp_lift +0.020 [−0.062, +0.102]; the table below uses `compare.md`'s draw.

Paired differences at cap 20 (`gemma-v6c/results/compare.md`, `gemma-v6d/results/analysis.md`):

| Pair | Reach | Touch + grasp_lift | Full |
|---|---|---|---|
| v6 − w1 | +0.122 [+0.056, +0.184] | +0.020 [−0.059, +0.102] | −0.036 [−0.068, −0.006] |
| v6c − w1 | +0.053 [−0.011, +0.115] | +0.031 [−0.086, +0.148] | −0.006 [−0.035, +0.025] |
| v6d − w1 | −0.170 [−0.239, −0.105] | −0.188 [−0.270, −0.102] | −0.018 [−0.060, +0.021] |

Success-claim precision on reach at cap 20: w1 0.565, v6 0.622, v6c 0.551, v6d 0.328 (same sources).
Full-task episodes that ran out all 20 turns (of 336): w1 98, v6 165, v6c 154, v6d 161.

## Judged eval (seed 1, 200 items, one H100, 0 invalid)

| Adapter | Contract | All 200 | Held-out 50 | Mean reward | Source |
|---|---|---|---|---|---|
| base Gemma | pilot | 0.04 | 0.02 | 0.093 | `experiments/gemma-warm/README.md` (Board gives 0.0926) |
| w1 2678, first run | pilot | 0.535 | 0.34 | 0.693 | `experiments/gemma-warm/README.md` |
| w1 2678, re-run | pilot | 0.545 [0.475, 0.620] | 0.36 [0.24, 0.50] | 0.676 | `experiments/gemma-v6c/README.md`, `results/compare.md` |
| **w1 2678** | **cap 20** | **0.550** [0.480, 0.620] | 0.34 [0.22, 0.48] | 0.700 | `experiments/gemma-v6d/results/analysis.md`, `abc-halo/README.md` |
| v6 2644, first run | pilot | 0.53 | 0.28 | 0.678 | `experiments/gemma-v6/README.md` |
| v6 2644, re-run | pilot | 0.545 [0.480, 0.615] | 0.34 [0.22, 0.48] | 0.670 | `experiments/gemma-v6c/results/compare.md` |
| v6c 2675 | pilot | 0.490 [0.425, 0.560] | 0.40 [0.26, 0.54] | | same |
| v6d 2673 | cap 20 | 0.330 [0.270, 0.395] | 0.30 [0.18, 0.42] | | `experiments/gemma-v6d/results/analysis.md` |

Two runs of one adapter differ by about a point (T 0.7, the server is not seeded): w1 0.535 then 0.545, v6 0.53
then 0.545. The judges run three seeds; we have measured seed 1 only for Gemma. w1 on both contracts, paired:
+0.005 [−0.075, +0.075] (`abc-halo/README.md`).

## GRPO positive control (w1 2678 start, 40 steps)

Rungs2 fixed rows (seed 1603, 32 rows × 16 samples), deployment cap 7, paired over rows
(`experiments/gemma-rl/README.md`, `results/control-rungs2.md`; Board `[gemma-grpo] ANSWER: why the control's
training reward fell`):

| Sampling | Start | Step 40 | Δ [95 %] |
|---|---|---|---|
| T 0.7 (contract v3, how we evaluate and deploy) | 0.498 | 0.559 | **+0.061 [+0.021, +0.104]** |
| T 1.0, top_p 1.0 (how it trains) | 0.475 | 0.455 | −0.020 [−0.059, +0.021] |

Success-claim precision at T 0.7: 0.63 → 0.86. No GRPO run longer than this control had been evaluated when this
file was written.

## Earlier Qwen3.5-9B adapters (for history)

| Adapter | Setting | Result | Source |
|---|---|---|---|
| base 9B | judged, pilot, seeds 1 / 2 | 0.005 / 0.020 | `abc-halo/README.md` |
| step726 (teacher-v2, 2 epochs) | fixed reach rows, unaided, 7 turns | reach_above 0.193, reach 0.043 | ledger Q7 |
| arm (b) (teacher-v3 true readings) | same | pooled 0.316 (0.360 / 0.273), touch 0.485 | ledger Q8, Q7 |
| arm (b) + subtraction checks | same | pooled 0.381, +0.065 [+0.010, +0.117] vs arm (b) | ledger Q20 |
| 9B on the w1 mix (teacher-v5 c3) | fixed rows, c3 | reach 0.537 / 0.420, touch 0.647, grasp_lift 0.300, full 10/336 | ledger Q7 |
