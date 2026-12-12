# selfwin phase 3: evaluation and verdict

All times UTC. Model `selfwin-1486` = `gs://abc-selfwin-ckpt-0/checkpoint-1486` (fresh LoRA r32 on
`gs://abc-one-ckpt-0/selfwin/merged-rl70`), merged by Halo's streaming merge and served with our template, as
`judged3.sh` serves every adapter. Reference: RL step 70 (`rl-long12-70`, the existing runs at seeds 1-3 and its
existing general check).

## Rule (fixed before the runs)

selfwin replaces step 70 only if (1) the paired judged difference over seeds 1-3 has a 95 % interval above zero,
(2) the fresh items (fresh-eval, fresh-heldout) do not drop, and (3) no general-check category drops beyond its interval.

## Commands

    C="--env TAG=selfwin-1486 --env ADAPTER=gs://abc-selfwin-ckpt-0/checkpoint-1486 \
       --env BASE_SRC=gs://abc-one-ckpt-0/selfwin/merged-rl70 --env BUDGET_USD=20"
    for s in 1 2 3; do sky jobs launch -y -d -n judged3-selfwin-s$s abc-halo/evaluation/judged3.sky.yaml $C --env SEEDS=$s; done
    sky jobs launch -y -d -n judged3-selfwin-general abc-halo/evaluation/judged3.sky.yaml $C --env GENERAL=1
    python3 abc-halo/evaluation/judged3_report.py rl-long12-70=runs/judged3/rl-long12-70 selfwin-1486=runs/judged3/selfwin-1486
    python3 abc-halo/evaluation/general_check/run.py compare <base-hub> <rl-long12-70-hub> <selfwin-1486-hub>

Jobs 46-49, code at `work` 141dc5df, all europe-west2-b at $3.23/h, all SUCCEEDED. Results:
`gs://abc-one-ckpt-0/judged3/selfwin-1486/{seed1,seed2,seed3,general}`.

## Judged eval, seeds 1-3, paired with step 70 by (seed, item)

| model | seed | success | mean reward | episodes | invalid | eval (100) | fresh-eval (50) | fresh-heldout (50) | wall s | run record |
|---|---|---|---|---|---|---|---|---|---|---|
| rl-long12-70 | 1 | 0.595 | 0.7281 | 200 | 0 | 0.65 | 0.58 | 0.50 | 1059.8 | `runs/judged3/rl-long12-70/seed1` |
| rl-long12-70 | 2 | 0.535 | 0.6714 | 200 | 0 | 0.64 | 0.42 | 0.44 | 969.6 | `runs/judged3/rl-long12-70/seed2` |
| rl-long12-70 | 3 | 0.565 | 0.6938 | 200 | 0 | 0.65 | 0.42 | 0.54 | 1058.5 | `runs/judged3/rl-long12-70/seed3` |
| selfwin-1486 | 1 | 0.630 | 0.7840 | 200 | 0 | 0.66 | 0.66 | 0.54 | 956.5 | `runs/judged3/selfwin-1486/seed1` |
| selfwin-1486 | 2 | 0.625 | 0.7352 | 200 | 0 | 0.68 | 0.54 | 0.60 | 846.6 | `runs/judged3/selfwin-1486/seed2` |
| selfwin-1486 | 3 | 0.600 | 0.7489 | 200 | 0 | 0.64 | 0.58 | 0.54 | 858.9 | `runs/judged3/selfwin-1486/seed3` |

| model | seeds | mean success | min - max | sd across seeds |
|---|---|---|---|---|
| rl-long12-70 | 3 | 0.5650 | 0.535 - 0.595 | 0.0300 |
| selfwin-1486 | 3 | 0.6183 | 0.600 - 0.630 | 0.0161 |

| paired (same seed, same item) | seeds | items | part | difference | 95 % interval |
|---|---|---|---|---|---|
| selfwin-1486 − rl-long12-70 | 1,2,3 | 600 | all | +0.053 | [+0.013, +0.092] |
| selfwin-1486 − rl-long12-70 | 1,2,3 | 300 | eval | +0.013 | [-0.040, +0.067] |
| selfwin-1486 − rl-long12-70 | 1,2,3 | 150 | fresh-eval | +0.120 | [+0.047, +0.193] |
| selfwin-1486 − rl-long12-70 | 1,2,3 | 150 | fresh-heldout | +0.067 | [-0.007, +0.147] |

## General check (400 items, temperature 0, hub template)

| category | items | base-hub | rl-long12-70-hub | selfwin-1486-hub | rl-long12-70-hub − base-hub | selfwin-1486-hub − base-hub |
|---|---|---|---|---|---|---|
| instruction | 100 | 0.88 [0.81, 0.94] | 0.89 [0.82, 0.95] | 0.89 [0.83, 0.95] | +0.01 [-0.03, +0.06] | +0.01 [-0.03, +0.06] |
| knowledge | 100 | 0.82 [0.75, 0.89] | 0.83 [0.76, 0.90] | 0.83 [0.76, 0.90] | +0.01 [-0.04, +0.05] | +0.01 [-0.03, +0.05] |
| math | 100 | 0.93 [0.88, 0.97] | 0.95 [0.90, 0.99] | 0.95 [0.90, 0.99] | +0.02 [-0.02, +0.06] | +0.02 [-0.02, +0.06] |
| tool | 100 | 0.94 [0.89, 0.98] | 0.93 [0.88, 0.98] | 0.92 [0.86, 0.97] | -0.01 [-0.03, +0.00] | -0.02 [-0.05, +0.00] |

worst drop, rl-long12-70-hub − base-hub: tool -0.01 [-0.03, +0.00]

worst drop, selfwin-1486-hub − base-hub: tool -0.02 [-0.05, +0.00]

| category | items | rl-long12-70-hub | selfwin-1486-hub | selfwin-1486-hub − rl-long12-70-hub |
|---|---|---|---|---|
| instruction | 100 | 0.89 [0.82, 0.95] | 0.89 [0.83, 0.95] | +0.00 [-0.03, +0.03] |
| knowledge | 100 | 0.83 [0.76, 0.90] | 0.83 [0.76, 0.90] | +0.00 [-0.03, +0.03] |
| math | 100 | 0.95 [0.90, 0.99] | 0.95 [0.90, 0.99] | +0.00 [+0.00, +0.00] |
| tool | 100 | 0.93 [0.88, 0.98] | 0.92 [0.86, 0.97] | -0.01 [-0.03, +0.00] |

worst drop, selfwin-1486-hub − rl-long12-70-hub: tool -0.01 [-0.03, +0.00]

Tool, the only category below base: selfwin fails 2 tool items base passes and passes none base fails; its upper bound
is exactly 0.00 (resamples that miss both items), so the drop is not beyond its interval. Against step 70: 1 tool item
lost, 0 gained; instruction and knowledge 1 lost, 1 gained each; math identical.

## Verdict under the rule: PASS

1. Judged, all parts: +0.053 [+0.013, +0.092] over step 70: interval above zero. Mean success 0.618 vs 0.565.
2. Fresh items: fresh-eval +0.120 [+0.047, +0.193], fresh-heldout +0.067 [-0.007, +0.147]: neither drops.
3. General check: no category drops beyond its interval (worst: tool -0.02 [-0.05, +0.00] vs base, -0.01 [-0.03, +0.00] vs step 70).

The fixed 100 items alone move +0.013 [-0.040, +0.067]: the gain is on the fresh items.

## Fixed rows at deployment cap 20 (run after the pass)

Jobs 54 (`main`, `rungs2`) and 55 (`full`), `evaluation/fixed20.sky.yaml`, at cap 20, T 0.7, 8 samples a row, no invalid
episode in either model (1,392 episodes each). Paired by row with `long12-step70-deploy20` by
`evaluation/analysis/evaltable.py` (95 % row bootstrap). Results: `gs://abc-one-ckpt-0/selfwin/fixed20/eval/selfwin-1486-deploy20`.
Serving differs in one respect: step 70 was served as its LoRA on the merged start; selfwin is served fully merged.

| rung | rows | RL step 70 | selfwin 1486 | Δ paired [95 %] |
|---|---|---|---|---|
| reach | 50 | 0.647 | 0.650 | +0.003 [-0.062, +0.060] |
| reach_above | 50 | 0.632 | 0.767 | +0.135 [+0.072, +0.203] |
| touch | 17 | 0.750 | 0.801 | +0.051 [-0.015, +0.125] |
| grasp_lift | 15 | 0.425 | 0.475 | +0.050 [-0.067, +0.167] |
| full tasks | 42 | 0.155 | 0.167 | +0.012 [-0.030, +0.057] |

Episode counts: main 567 of 800 (step 70: 512), rungs2 166 of 256 (153), full 56 of 336 (52).
Only reach_above moves beyond its interval. No rung drops; touch, grasp_lift and full tasks, which selfwin never
trained on, are unchanged within their intervals.
