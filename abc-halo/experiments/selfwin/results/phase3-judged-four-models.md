| model | seed | success | mean reward | episodes | invalid | eval (100) | fresh-eval (50) | fresh-heldout (50) | wall s | run record |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 1 | 0.070 | 0.1259 | 200 | 0 | 0.09 | 0.06 | 0.04 | 1405.8 | `runs/judged3/base/seed1` |
| base | 2 | 0.035 | 0.0847 | 200 | 0 | 0.02 | 0.04 | 0.06 | 1318.2 | `runs/judged3/base/seed2` |
| base | 3 | 0.055 | 0.1256 | 200 | 0 | 0.06 | 0.04 | 0.06 | 1329.5 | `runs/judged3/base/seed3` |
| one-3980 | 1 | 0.570 | 0.7197 | 200 | 0 | 0.57 | 0.70 | 0.44 | 971.3 | `runs/one/abc-one/judged/step3980-merged` |
| one-3980 | 2 | 0.515 | 0.6621 | 200 | 0 | 0.57 | 0.50 | 0.42 | 937.7 | `runs/judged3/one-3980/seed2` |
| one-3980 | 3 | 0.480 | 0.6793 | 200 | 0 | 0.55 | 0.36 | 0.46 | 1189.6 | `runs/judged3/one-3980/seed3` |
| rl-long12-70 | 1 | 0.595 | 0.7281 | 200 | 0 | 0.65 | 0.58 | 0.50 | 1059.8 | `runs/judged3/rl-long12-70/seed1` |
| rl-long12-70 | 2 | 0.535 | 0.6714 | 200 | 0 | 0.64 | 0.42 | 0.44 | 969.6 | `runs/judged3/rl-long12-70/seed2` |
| rl-long12-70 | 3 | 0.565 | 0.6938 | 200 | 0 | 0.65 | 0.42 | 0.54 | 1058.5 | `runs/judged3/rl-long12-70/seed3` |
| selfwin-1486 | 1 | 0.630 | 0.7840 | 200 | 0 | 0.66 | 0.66 | 0.54 | 956.5 | `runs/judged3/selfwin-1486/seed1` |
| selfwin-1486 | 2 | 0.625 | 0.7352 | 200 | 0 | 0.68 | 0.54 | 0.60 | 846.6 | `runs/judged3/selfwin-1486/seed2` |
| selfwin-1486 | 3 | 0.600 | 0.7489 | 200 | 0 | 0.64 | 0.58 | 0.54 | 858.9 | `runs/judged3/selfwin-1486/seed3` |

| model | seeds | mean success | min - max | sd across seeds |
|---|---|---|---|---|
| base | 3 | 0.0533 | 0.035 - 0.070 | 0.0176 |
| one-3980 | 3 | 0.5217 | 0.480 - 0.570 | 0.0454 |
| rl-long12-70 | 3 | 0.5650 | 0.535 - 0.595 | 0.0300 |
| selfwin-1486 | 3 | 0.6183 | 0.600 - 0.630 | 0.0161 |

| paired (same seed, same item) | seeds | items | part | difference | 95 % interval |
|---|---|---|---|---|---|
| one-3980 − base | 1,2,3 | 600 | all | +0.468 | [+0.427, +0.512] |
| one-3980 − base | 1,2,3 | 300 | eval | +0.507 | [+0.450, +0.567] |
| one-3980 − base | 1,2,3 | 150 | fresh-eval | +0.473 | [+0.393, +0.553] |
| one-3980 − base | 1,2,3 | 150 | fresh-heldout | +0.387 | [+0.300, +0.473] |
| rl-long12-70 − base | 1,2,3 | 600 | all | +0.512 | [+0.470, +0.555] |
| rl-long12-70 − base | 1,2,3 | 300 | eval | +0.590 | [+0.533, +0.647] |
| rl-long12-70 − base | 1,2,3 | 150 | fresh-eval | +0.427 | [+0.340, +0.513] |
| rl-long12-70 − base | 1,2,3 | 150 | fresh-heldout | +0.440 | [+0.360, +0.520] |
| rl-long12-70 − one-3980 | 1,2,3 | 600 | all | +0.043 | [+0.002, +0.088] |
| rl-long12-70 − one-3980 | 1,2,3 | 300 | eval | +0.083 | [+0.020, +0.150] |
| rl-long12-70 − one-3980 | 1,2,3 | 150 | fresh-eval | -0.047 | [-0.133, +0.033] |
| rl-long12-70 − one-3980 | 1,2,3 | 150 | fresh-heldout | +0.053 | [-0.033, +0.140] |
| selfwin-1486 − base | 1,2,3 | 600 | all | +0.565 | [+0.525, +0.605] |
| selfwin-1486 − base | 1,2,3 | 300 | eval | +0.603 | [+0.547, +0.657] |
| selfwin-1486 − base | 1,2,3 | 150 | fresh-eval | +0.547 | [+0.460, +0.633] |
| selfwin-1486 − base | 1,2,3 | 150 | fresh-heldout | +0.507 | [+0.420, +0.587] |
| selfwin-1486 − one-3980 | 1,2,3 | 600 | all | +0.097 | [+0.055, +0.138] |
| selfwin-1486 − one-3980 | 1,2,3 | 300 | eval | +0.097 | [+0.037, +0.160] |
| selfwin-1486 − one-3980 | 1,2,3 | 150 | fresh-eval | +0.073 | [-0.007, +0.160] |
| selfwin-1486 − one-3980 | 1,2,3 | 150 | fresh-heldout | +0.120 | [+0.033, +0.200] |
| selfwin-1486 − rl-long12-70 | 1,2,3 | 600 | all | +0.053 | [+0.017, +0.092] |
| selfwin-1486 − rl-long12-70 | 1,2,3 | 300 | eval | +0.013 | [-0.040, +0.067] |
| selfwin-1486 − rl-long12-70 | 1,2,3 | 150 | fresh-eval | +0.120 | [+0.047, +0.200] |
| selfwin-1486 − rl-long12-70 | 1,2,3 | 150 | fresh-heldout | +0.067 | [-0.013, +0.147] |
