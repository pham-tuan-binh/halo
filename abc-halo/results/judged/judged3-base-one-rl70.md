| model | seed | success | mean reward | episodes | invalid | eval (100) | fresh-eval (50) | fresh-heldout (50) | wall s | run record |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 1 | 0.070 | 0.1259 | 200 | 0 | 0.09 | 0.06 | 0.04 | 1405.8 | `abc-halo/runs/judged3/base/seed1` |
| base | 2 | 0.035 | 0.0847 | 200 | 0 | 0.02 | 0.04 | 0.06 | 1318.2 | `abc-halo/runs/judged3/base/seed2` |
| base | 3 | 0.055 | 0.1256 | 200 | 0 | 0.06 | 0.04 | 0.06 | 1329.5 | `abc-halo/runs/judged3/base/seed3` |
| one-3980 | 1 | 0.570 | 0.7197 | 200 | 0 | 0.57 | 0.70 | 0.44 | 971.3 | `abc-halo/runs/one/abc-one/judged/step3980-merged` |
| one-3980 | 2 | 0.515 | 0.6621 | 200 | 0 | 0.57 | 0.50 | 0.42 | 937.7 | `abc-halo/runs/judged3/one-3980/seed2` |
| one-3980 | 3 | 0.480 | 0.6793 | 200 | 0 | 0.55 | 0.36 | 0.46 | 1189.6 | `abc-halo/runs/judged3/one-3980/seed3` |
| rl-70 | 1 | 0.595 | 0.7281 | 200 | 0 | 0.65 | 0.58 | 0.50 | 1059.8 | `abc-halo/runs/judged3/rl-long12-70/seed1` |
| rl-70 | 2 | 0.535 | 0.6714 | 200 | 0 | 0.64 | 0.42 | 0.44 | 969.6 | `abc-halo/runs/judged3/rl-long12-70/seed2` |
| rl-70 | 3 | 0.565 | 0.6938 | 200 | 0 | 0.65 | 0.42 | 0.54 | 1058.5 | `abc-halo/runs/judged3/rl-long12-70/seed3` |

| model | seeds | mean success | min - max | sd across seeds |
|---|---|---|---|---|
| base | 3 | 0.0533 | 0.035 - 0.070 | 0.0176 |
| one-3980 | 3 | 0.5217 | 0.480 - 0.570 | 0.0454 |
| rl-70 | 3 | 0.5650 | 0.535 - 0.595 | 0.0300 |

| paired (same seed, same item) | seeds | items | part | difference | 95 % interval |
|---|---|---|---|---|---|
| one-3980 − base | 1,2,3 | 600 | all | +0.468 | [+0.427, +0.512] |
| one-3980 − base | 1,2,3 | 300 | eval | +0.507 | [+0.450, +0.567] |
| one-3980 − base | 1,2,3 | 150 | fresh-eval | +0.473 | [+0.393, +0.553] |
| one-3980 − base | 1,2,3 | 150 | fresh-heldout | +0.387 | [+0.300, +0.473] |
| rl-70 − base | 1,2,3 | 600 | all | +0.512 | [+0.470, +0.555] |
| rl-70 − base | 1,2,3 | 300 | eval | +0.590 | [+0.533, +0.647] |
| rl-70 − base | 1,2,3 | 150 | fresh-eval | +0.427 | [+0.340, +0.513] |
| rl-70 − base | 1,2,3 | 150 | fresh-heldout | +0.440 | [+0.360, +0.520] |
| rl-70 − one-3980 | 1,2,3 | 600 | all | +0.043 | [+0.002, +0.088] |
| rl-70 − one-3980 | 1,2,3 | 300 | eval | +0.083 | [+0.020, +0.150] |
| rl-70 − one-3980 | 1,2,3 | 150 | fresh-eval | -0.047 | [-0.133, +0.033] |
| rl-70 − one-3980 | 1,2,3 | 150 | fresh-heldout | +0.053 | [-0.033, +0.140] |
