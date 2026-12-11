| metric | paired on | w1 | v6e | one | one − w1 | one − v6e |
|---|---|---|---|---|---|---|
| reach: final pass, cap 20 deploy | 100 rows | 0.497 [0.426, 0.571] | 0.589 [0.519, 0.656] | 0.624 [0.554, 0.693] | +0.126 [+0.061, +0.193] | +0.035 [-0.027, +0.096] |
| reach: final pass, cap 7 deploy | 100 rows | 0.575 [0.497, 0.642] | 0.576 [0.497, 0.646] | 0.621 [0.551, 0.688] | +0.046 [-0.010, +0.101] | +0.045 [-0.014, +0.104] |
| reach: final pass, cap 7 standard | 100 rows | 0.619 [0.546, 0.689] | 0.562 [0.490, 0.631] | 0.579 [0.514, 0.642] | -0.040 [-0.099, +0.020] | +0.016 [-0.044, +0.078] |
| reach: claim precision, cap 20 deploy | 100 rows | 0.565 [0.449, 0.675] | 0.593 [0.528, 0.659] | 0.625 [0.559, 0.688] | +0.060 [-0.046, +0.175] | +0.032 [-0.028, +0.090] |
| reach: claim precision, cap 7 deploy | 100 rows | 0.561 [0.455, 0.664] | 0.598 [0.528, 0.667] | 0.635 [0.571, 0.702] | +0.074 [-0.027, +0.176] | +0.037 [-0.022, +0.097] |
| touch + grasp_lift: final pass, cap 20 deploy | 32 rows | 0.574 [0.457, 0.692] | 0.582 [0.457, 0.711] | 0.543 [0.406, 0.676] | -0.031 [-0.129, +0.070] | -0.039 [-0.149, +0.063] |
| touch + grasp_lift: final pass, cap 7 deploy | 32 rows | 0.539 [0.406, 0.672] | 0.461 [0.336, 0.586] | 0.492 [0.359, 0.617] | -0.047 [-0.141, +0.047] | +0.031 [-0.023, +0.086] |
| touch + grasp_lift: final pass, cap 7 standard | 32 rows | 0.570 [0.430, 0.707] | 0.539 [0.406, 0.672] | 0.523 [0.391, 0.668] | -0.047 [-0.129, +0.031] | -0.016 [-0.070, +0.035] |
| touch + grasp_lift: claim precision, cap 20 deploy | 32 rows | 0.733 [0.429, 1.000] | 0.716 [0.580, 0.831] | 0.698 [0.552, 0.812] | -0.035 [-0.281, +0.253] | -0.018 [-0.132, +0.094] |
| touch + grasp_lift: claim precision, cap 7 deploy | 32 rows | 0.800 [0.000, 1.000] | 0.808 [0.683, 0.899] | 0.782 [0.643, 0.892] | -0.018 [-0.321, +0.694] | -0.025 [-0.109, +0.053] |
| full tasks: final pass, cap 20 deploy | 42 rows | 0.057 [0.027, 0.092] | 0.137 [0.068, 0.217] | 0.113 [0.048, 0.185] | +0.057 [+0.006, +0.118] | -0.023 [-0.086, +0.039] |
| full tasks: final pass, cap 7 deploy | 42 rows | 0.060 [0.021, 0.107] | 0.074 [0.033, 0.128] | 0.062 [0.024, 0.113] | +0.003 [-0.033, +0.042] | -0.012 [-0.048, +0.030] |
| full tasks: final pass, cap 7 standard | 42 rows | 0.051 [0.018, 0.095] | 0.071 [0.033, 0.116] | 0.045 [0.015, 0.083] | -0.006 [-0.030, +0.015] | -0.027 [-0.065, +0.009] |
| full tasks: claim precision, cap 20 deploy | 42 rows | 0.140 [0.059, 0.230] | 0.272 [0.133, 0.432] | 0.277 [0.138, 0.426] | +0.137 [-0.013, +0.305] | +0.005 [-0.141, +0.157] |
| full tasks: claim precision, cap 7 deploy | 42 rows | 0.136 [0.000, 0.283] | 0.222 [0.000, 0.571] | nan [nan, nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| judged eval (cap-20 contract), all 200 items | 200 items | 0.550 [0.480, 0.620] | 0.520 [0.445, 0.590] | 0.570 [0.505, 0.635] | +0.020 [-0.055, +0.100] | +0.050 [-0.030, +0.140] |
| judged eval (cap-20 contract), held-out items | 50 items | 0.340 [0.220, 0.480] | 0.380 [0.240, 0.520] | 0.440 [0.300, 0.580] | +0.100 [-0.060, +0.260] | +0.060 [-0.121, +0.260] |

| deploy cap 20, by task | adapter | episodes | settled pass | done() claims | false claims | bare done('Holding …') | ran all 20 turns |
|---|---|---|---|---|---|---|---|
| bottle_placement | w1 | 48 | 0.000 | 8 | 8 | 3 | 23 |
| bottle_placement | v6e | 48 | 0.000 | 11 | 11 | 0 | 13 |
| bottle_placement | one | 47 | 0.000 | 9 | 9 | 0 | 24 |
| bottle_placement.grasp_lift | w1 | 16 | 0.562 | 3 | 1 | 3 | 1 |
| bottle_placement.grasp_lift | v6e | 16 | 0.375 | 13 | 7 | 13 | 3 |
| bottle_placement.grasp_lift | one | 16 | 0.125 | 11 | 9 | 11 | 4 |
| bottle_placement.reach | w1 | 40 | 0.300 | 0 | 0 | 0 | 0 |
| bottle_placement.reach | v6e | 40 | 0.350 | 40 | 26 | 0 | 0 |
| bottle_placement.reach | one | 40 | 0.400 | 40 | 24 | 0 | 0 |
| bottle_placement.reach_above | w1 | 40 | 0.725 | 39 | 10 | 0 | 0 |
| bottle_placement.reach_above | v6e | 40 | 0.500 | 40 | 20 | 0 | 0 |
| bottle_placement.reach_above | one | 40 | 0.800 | 40 | 8 | 0 | 0 |
| bottle_placement.touch | w1 | 16 | 0.375 | 0 | 0 | 0 | 2 |
| bottle_placement.touch | v6e | 16 | 0.188 | 14 | 11 | 0 | 2 |
| bottle_placement.touch | one | 16 | 0.688 | 15 | 4 | 0 | 1 |
| bottle_throw | w1 | 48 | 0.000 | 5 | 5 | 3 | 12 |
| bottle_throw | v6e | 48 | 0.000 | 3 | 3 | 0 | 28 |
| bottle_throw | one | 48 | 0.000 | 2 | 2 | 2 | 37 |
| bottle_throw.grasp_lift | w1 | 8 | 0.000 | 0 | 0 | 0 | 5 |
| bottle_throw.grasp_lift | v6e | 8 | 0.125 | 2 | 1 | 2 | 6 |
| bottle_throw.grasp_lift | one | 8 | 0.000 | 1 | 1 | 1 | 7 |
| bottle_throw.reach | w1 | 40 | 0.600 | 0 | 0 | 0 | 1 |
| bottle_throw.reach | v6e | 40 | 0.575 | 40 | 17 | 0 | 0 |
| bottle_throw.reach | one | 40 | 0.750 | 40 | 10 | 0 | 0 |
| bottle_throw.reach_above | w1 | 40 | 0.275 | 40 | 29 | 0 | 0 |
| bottle_throw.reach_above | v6e | 40 | 0.350 | 37 | 23 | 0 | 3 |
| bottle_throw.reach_above | one | 40 | 0.225 | 39 | 30 | 0 | 1 |
| bottle_throw.touch | w1 | 16 | 0.438 | 0 | 0 | 0 | 7 |
| bottle_throw.touch | v6e | 16 | 0.688 | 14 | 3 | 0 | 2 |
| bottle_throw.touch | one | 16 | 0.812 | 14 | 1 | 0 | 2 |
| grab_from_clutter | w1 | 80 | 0.100 | 26 | 21 | 0 | 24 |
| grab_from_clutter | v6e | 80 | 0.188 | 8 | 4 | 0 | 39 |
| grab_from_clutter | one | 80 | 0.300 | 15 | 5 | 0 | 46 |
| grab_from_clutter.grasp_lift | w1 | 24 | 0.625 | 3 | 0 | 3 | 2 |
| grab_from_clutter.grasp_lift | v6e | 24 | 0.583 | 22 | 8 | 22 | 2 |
| grab_from_clutter.grasp_lift | one | 24 | 0.417 | 17 | 7 | 17 | 7 |
| grab_from_clutter.reach | w1 | 80 | 0.500 | 0 | 0 | 0 | 8 |
| grab_from_clutter.reach | v6e | 80 | 0.725 | 79 | 22 | 0 | 0 |
| grab_from_clutter.reach | one | 80 | 0.675 | 80 | 26 | 0 | 0 |
| grab_from_clutter.reach_above | w1 | 80 | 0.625 | 80 | 30 | 0 | 0 |
| grab_from_clutter.reach_above | v6e | 80 | 0.738 | 79 | 21 | 0 | 0 |
| grab_from_clutter.reach_above | one | 80 | 0.787 | 80 | 17 | 0 | 0 |
| grab_from_clutter.touch | w1 | 24 | 1.000 | 0 | 0 | 0 | 0 |
| grab_from_clutter.touch | v6e | 24 | 0.917 | 24 | 2 | 0 | 0 |
| grab_from_clutter.touch | one | 24 | 1.000 | 24 | 0 | 0 | 0 |
| handover | w1 | 80 | 0.037 | 18 | 17 | 0 | 23 |
| handover | v6e | 80 | 0.013 | 26 | 25 | 1 | 29 |
| handover | one | 80 | 0.050 | 7 | 7 | 0 | 42 |
| handover.grasp_lift | w1 | 24 | 0.458 | 3 | 0 | 3 | 9 |
| handover.grasp_lift | v6e | 24 | 0.583 | 14 | 0 | 14 | 9 |
| handover.grasp_lift | one | 24 | 0.458 | 11 | 0 | 11 | 13 |
| handover.reach | w1 | 80 | 0.562 | 0 | 0 | 0 | 2 |
| handover.reach | v6e | 80 | 0.825 | 80 | 14 | 0 | 0 |
| handover.reach | one | 80 | 0.750 | 80 | 20 | 0 | 0 |
| handover.reach_above | w1 | 80 | 0.500 | 80 | 40 | 0 | 0 |
| handover.reach_above | v6e | 80 | 0.562 | 80 | 35 | 0 | 0 |
| handover.reach_above | one | 80 | 0.550 | 80 | 36 | 0 | 0 |
| handover.touch | w1 | 32 | 0.812 | 0 | 0 | 0 | 5 |
| handover.touch | v6e | 32 | 0.844 | 27 | 0 | 0 | 3 |
| handover.touch | one | 32 | 0.844 | 27 | 0 | 0 | 5 |
| put_relative | w1 | 80 | 0.100 | 43 | 35 | 0 | 16 |
| put_relative | v6e | 80 | 0.375 | 33 | 16 | 1 | 14 |
| put_relative | one | 80 | 0.125 | 32 | 24 | 0 | 21 |
| put_relative.grasp_lift | w1 | 24 | 0.708 | 3 | 0 | 3 | 5 |
| put_relative.grasp_lift | v6e | 24 | 0.583 | 16 | 2 | 16 | 8 |
| put_relative.grasp_lift | one | 24 | 0.500 | 16 | 4 | 16 | 7 |
| put_relative.reach | w1 | 80 | 0.425 | 1 | 1 | 0 | 7 |
| put_relative.reach | v6e | 80 | 0.812 | 80 | 15 | 0 | 0 |
| put_relative.reach | one | 80 | 0.775 | 80 | 18 | 0 | 0 |
| put_relative.reach_above | w1 | 80 | 0.688 | 80 | 25 | 0 | 0 |
| put_relative.reach_above | v6e | 80 | 0.613 | 80 | 31 | 0 | 0 |
| put_relative.reach_above | one | 80 | 0.775 | 80 | 18 | 0 | 0 |
| put_relative.touch | w1 | 24 | 0.833 | 0 | 0 | 0 | 1 |
| put_relative.touch | v6e | 24 | 1.000 | 24 | 0 | 0 | 0 |
| put_relative.touch | one | 24 | 0.958 | 24 | 1 | 0 | 0 |
| spell.grasp_lift | w1 | 24 | 0.083 | 3 | 3 | 3 | 3 |
| spell.grasp_lift | v6e | 24 | 0.125 | 17 | 14 | 17 | 6 |
| spell.grasp_lift | one | 24 | 0.167 | 21 | 17 | 21 | 3 |
| spell.reach | w1 | 80 | 0.212 | 1 | 1 | 0 | 7 |
| spell.reach | v6e | 80 | 0.225 | 77 | 59 | 0 | 3 |
| spell.reach | one | 80 | 0.275 | 80 | 58 | 0 | 0 |
| spell.reach_above | w1 | 80 | 0.512 | 79 | 38 | 0 | 0 |
| spell.reach_above | v6e | 80 | 0.500 | 79 | 39 | 0 | 1 |
| spell.reach_above | one | 80 | 0.562 | 80 | 35 | 0 | 0 |
| spell.touch | w1 | 24 | 0.417 | 0 | 0 | 0 | 0 |
| spell.touch | v6e | 24 | 0.417 | 21 | 11 | 0 | 3 |
| spell.touch | one | 24 | 0.083 | 18 | 16 | 0 | 6 |

| AssertionError turns (trajectory files) | adapter | trajectories | assistant turns | AssertionError turns (share) | the next turn |
|---|---|---|---|---|---|
| cap 20 deploy | w1 | 1142 | 9650 | 0 (0.000) | - |
| cap 20 deploy | v6e | 1169 | 9140 | 0 (0.000) | - |
| cap 20 deploy | one | 1149 | 9456 | 0 (0.000) | - |
| cap 7 deploy | w1 | 1138 | 6902 | 0 (0.000) | - |
| cap 7 deploy | v6e | 1137 | 6884 | 0 (0.000) | - |
| cap 7 deploy | one | 1143 | 6981 | 0 (0.000) | - |

| wrist use, deploy cap 20 | adapter | trajectories | closing turns | of them after a wrist look | pre-close wrist decisions | called negative | called positive | after a negative call | closes after a positive call: came back empty | after an empty close |
|---|---|---|---|---|---|---|---|---|---|---|
| full tasks | w1 | 210 | 305 | 0 (0.00) | 0 | 0 | 0 | - | 0 of 0 | retries at the stored target reading 125, calls done() 29, other 11, re-reads the target 1, episode ended 1 |
| full tasks | v6e | 236 | 499 | 220 (0.44) | 221 | 1 (0.00) | 218 | rises and re-reads 1 | 124 (0.57) of 218 | retries at the stored target reading 211, other 77, episode ended 8, calls done() 6, re-reads the target 1 |
| full tasks | one | 211 | 385 | 366 (0.95) | 532 | 165 (0.31) | 352 | rises and re-reads 147, other 18 | 212 (0.60) of 351 | other 166, re-reads the target 50, episode ended 10, calls done() 1, retries at the stored target reading 1 |
| grasp_lift | w1 | 88 | 108 | 0 (0.00) | 0 | 0 | 0 | - | 0 of 0 | retries at the stored target reading 19, other 5, calls done() 1 |
| grasp_lift | v6e | 92 | 140 | 83 (0.59) | 83 | 0 (0.00) | 83 | - | 22 (0.27) of 83 | retries at the stored target reading 43, other 11, episode ended 2 |
| grasp_lift | one | 83 | 108 | 104 (0.96) | 128 | 23 (0.18) | 105 | rises and re-reads 17, other 6 | 33 (0.32) of 104 | other 31, episode ended 1, re-reads the target 1 |

**General check (published template), paired to base:** base, w1, v6e, one

| category | items | base-hub | step2678-hub | step3462-hub | step3980-hub | step2678-hub − base-hub | step3462-hub − base-hub | step3980-hub − base-hub |
|---|---|---|---|---|---|---|---|---|
| instruction | 100 | 0.88 [0.81, 0.94] | 0.88 [0.81, 0.94] | 0.89 [0.83, 0.95] | 0.88 [0.81, 0.94] | +0.00 [-0.05, +0.05] | +0.01 [-0.04, +0.06] | +0.00 [-0.06, +0.05] |
| knowledge | 100 | 0.82 [0.75, 0.89] | 0.80 [0.72, 0.88] | 0.82 [0.74, 0.89] | 0.84 [0.77, 0.91] | -0.02 [-0.06, +0.02] | +0.00 [-0.05, +0.05] | +0.02 [-0.03, +0.07] |
| math | 100 | 0.93 [0.88, 0.97] | 0.93 [0.88, 0.98] | 0.94 [0.89, 0.98] | 0.95 [0.90, 0.99] | +0.00 [-0.03, +0.03] | +0.01 [+0.00, +0.03] | +0.02 [-0.02, +0.06] |
| tool | 100 | 0.94 [0.89, 0.98] | 0.93 [0.88, 0.97] | 0.93 [0.88, 0.98] | 0.93 [0.88, 0.98] | -0.01 [-0.03, +0.00] | -0.01 [-0.03, +0.00] | -0.01 [-0.03, +0.00] |

worst drop, step2678-hub − base-hub: knowledge -0.02 [-0.06, +0.02]

worst drop, step3462-hub − base-hub: tool -0.01 [-0.03, +0.00]

worst drop, step3980-hub − base-hub: tool -0.01 [-0.03, +0.00]

