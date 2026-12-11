# long12 (cap 12, from one-3980): paired evals at deployment cap 20, T 0.7, fixed rows

Produced by `evaltable.py <eval dir> --start <a> --ckpt <b>` on the episodes in gs://abc-ggrpo-ckpt-0/eval/ (95 % row bootstrap).

## step 30 vs one-3980

| deploy20 | rows | start pass | long12-step30 pass | Δ paired [95 %] |
|---|---|---|---|---|
| reach | 50 | 0.593 | 0.605 | +0.013 [-0.043, +0.062] |
| reach_above | 50 | 0.652 | 0.637 | -0.015 [-0.060, +0.035] |
| touch | 17 | 0.706 | 0.691 | -0.015 [-0.125, +0.088] |
| grasp_lift | 15 | 0.317 | 0.458 | +0.142 [+0.058, +0.233] |
| full | 42 | 0.116 | 0.158 | +0.042 [+0.006, +0.077] |

| deploy7 | rows | start pass | long12-step30 pass | Δ paired [95 %] |
|---|---|---|---|---|
| reach | 50 | 0.570 | 0.585 | +0.015 [-0.037, +0.070] |
| reach_above | 50 | 0.618 | 0.642 | +0.025 [-0.033, +0.085] |
| touch | 17 | 0.662 | 0.691 | +0.029 [-0.037, +0.096] |
| grasp_lift | 15 | 0.292 | 0.225 | -0.067 [-0.142, +0.008] |
| full | 42 | 0.054 | 0.042 | -0.012 [-0.039, +0.009] |

| wrist use, deploy cap 20 | adapter | trajectories | closing turns | of them after a wrist look | pre-close wrist decisions | called negative | called positive | after a negative call | closes after a positive call: came back empty | after an empty close |
|---|---|---|---|---|---|---|---|---|---|---|
| full tasks | start | 212 | 355 | 338 (0.95) | 472 | 133 (0.28) | 324 | rises and re-reads 122, other 11 | 174 (0.54) of 324 | other 135, re-reads the target 42, episode ended 5, calls done() 2 |
| full tasks | ckpt | 215 | 396 | 372 (0.94) | 497 | 124 (0.25) | 360 | rises and re-reads 111, other 13 | 219 (0.61) of 360 | other 186, re-reads the target 28, episode ended 14, retries at the stored target reading 1 |
| grasp_lift | start | 82 | 122 | 119 (0.98) | 147 | 25 (0.17) | 121 | rises and re-reads 24, other 1 | 50 (0.42) of 118 | other 43, re-reads the target 5, episode ended 3 |
| grasp_lift | ckpt | 90 | 111 | 106 (0.95) | 128 | 20 (0.16) | 108 | rises and re-reads 18, other 2 | 29 (0.27) of 106 | other 23, re-reads the target 6 |

## step 70 vs one-3980

| deploy20 | rows | start pass | long12-step70 pass | Δ paired [95 %] |
|---|---|---|---|---|
| reach | 50 | 0.593 | 0.647 | +0.055 [+0.005, +0.102] |
| reach_above | 50 | 0.652 | 0.632 | -0.020 [-0.077, +0.035] |
| touch | 17 | 0.706 | 0.750 | +0.044 [-0.088, +0.162] |
| grasp_lift | 15 | 0.317 | 0.425 | +0.108 [+0.008, +0.217] |
| full | 42 | 0.116 | 0.155 | +0.039 [+0.006, +0.077] |

| wrist use, deploy cap 20 | adapter | trajectories | closing turns | of them after a wrist look | pre-close wrist decisions | called negative | called positive | after a negative call | closes after a positive call: came back empty | after an empty close |
|---|---|---|---|---|---|---|---|---|---|---|
| full tasks | start | 212 | 355 | 338 (0.95) | 472 | 133 (0.28) | 324 | rises and re-reads 122, other 11 | 174 (0.54) of 324 | other 135, re-reads the target 42, episode ended 5, calls done() 2 |
| full tasks | ckpt | 220 | 372 | 351 (0.94) | 494 | 140 (0.28) | 344 | rises and re-reads 124, other 16 | 191 (0.56) of 344 | other 149, re-reads the target 35, episode ended 13 |
| grasp_lift | start | 82 | 122 | 119 (0.98) | 147 | 25 (0.17) | 121 | rises and re-reads 24, other 1 | 50 (0.42) of 118 | other 43, re-reads the target 5, episode ended 3 |
| grasp_lift | ckpt | 83 | 109 | 108 (0.99) | 135 | 26 (0.19) | 108 | rises and re-reads 23, other 3 | 36 (0.33) of 108 | other 29, re-reads the target 5, episode ended 2 |

## step 70 vs step 30

| deploy20 | rows | start pass | long12-step70 pass | Δ paired [95 %] |
|---|---|---|---|---|
| reach | 50 | 0.605 | 0.647 | +0.043 [-0.005, +0.095] |
| reach_above | 50 | 0.637 | 0.632 | -0.005 [-0.058, +0.043] |
| touch | 17 | 0.691 | 0.750 | +0.059 [-0.022, +0.147] |
| grasp_lift | 15 | 0.458 | 0.425 | -0.033 [-0.117, +0.042] |
| full | 42 | 0.158 | 0.155 | -0.003 [-0.033, +0.024] |

