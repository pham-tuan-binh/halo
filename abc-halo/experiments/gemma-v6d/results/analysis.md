| metric | paired on | w1 (step 2678) | v6c | v6d | v6d − v6c | v6d − w1 |
|---|---|---|---|---|---|---|
| reach: final pass, cap 20 deploy | 100 rows | 0.497 [0.426, 0.571] | 0.550 [0.477, 0.623] | 0.328 [0.272, 0.384] | -0.223 [-0.285, -0.161] | -0.170 [-0.239, -0.105] |
| reach: final pass, cap 7 deploy | 100 rows | 0.575 [0.497, 0.642] | 0.551 [0.474, 0.623] | 0.325 [0.271, 0.380] | -0.226 [-0.286, -0.165] | -0.250 [-0.312, -0.189] |
| reach: final pass, cap 7 standard | 100 rows | 0.619 [0.546, 0.689] | 0.522 [0.451, 0.596] | 0.323 [0.270, 0.375] | -0.200 [-0.255, -0.141] | -0.296 [-0.356, -0.230] |
| reach: claim precision, cap 20 deploy | 100 rows | 0.565 [0.449, 0.675] | 0.551 [0.481, 0.627] | 0.328 [0.272, 0.383] | -0.223 [-0.284, -0.158] | -0.237 [-0.345, -0.125] |
| reach: claim precision, cap 7 deploy | 100 rows | 0.561 [0.455, 0.664] | 0.561 [0.486, 0.632] | 0.326 [0.272, 0.380] | -0.235 [-0.291, -0.172] | -0.235 [-0.337, -0.128] |
| touch + grasp_lift: final pass, cap 20 deploy | 32 rows | 0.574 [0.457, 0.692] | 0.605 [0.477, 0.723] | 0.387 [0.301, 0.477] | -0.219 [-0.324, -0.109] | -0.188 [-0.270, -0.102] |
| touch + grasp_lift: final pass, cap 7 deploy | 32 rows | 0.539 [0.406, 0.672] | 0.535 [0.406, 0.660] | 0.363 [0.254, 0.469] | -0.172 [-0.262, -0.074] | -0.176 [-0.270, -0.078] |
| touch + grasp_lift: final pass, cap 7 standard | 32 rows | 0.570 [0.430, 0.707] | 0.531 [0.406, 0.656] | 0.359 [0.262, 0.461] | -0.172 [-0.262, -0.078] | -0.211 [-0.316, -0.113] |
| touch + grasp_lift: claim precision, cap 20 deploy | 32 rows | 0.733 [0.429, 1.000] | 0.708 [0.570, 0.825] | 0.469 [0.367, 0.564] | -0.239 [-0.348, -0.120] | -0.264 [-0.522, +0.022] |
| touch + grasp_lift: claim precision, cap 7 deploy | 32 rows | 0.800 [0.000, 1.000] | 0.767 [0.639, 0.876] | 0.526 [0.402, 0.643] | -0.241 [-0.361, -0.114] | -0.274 [-0.551, +0.438] |
| full tasks: final pass, cap 20 deploy | 42 rows | 0.057 [0.027, 0.092] | 0.051 [0.027, 0.079] | 0.039 [0.021, 0.060] | -0.012 [-0.042, +0.017] | -0.018 [-0.060, +0.021] |
| full tasks: final pass, cap 7 deploy | 42 rows | 0.060 [0.021, 0.107] | 0.057 [0.021, 0.095] | 0.033 [0.015, 0.057] | -0.024 [-0.062, +0.012] | -0.027 [-0.068, +0.006] |
| full tasks: final pass, cap 7 standard | 42 rows | 0.051 [0.018, 0.095] | 0.042 [0.021, 0.068] | 0.027 [0.012, 0.045] | -0.015 [-0.039, +0.006] | -0.024 [-0.060, +0.006] |
| full tasks: claim precision, cap 20 deploy | 42 rows | 0.140 [0.059, 0.230] | 0.178 [0.089, 0.282] | 0.087 [0.043, 0.134] | -0.091 [-0.209, +0.004] | -0.053 [-0.163, +0.048] |
| full tasks: claim precision, cap 7 deploy | 42 rows | 0.136 [0.000, 0.283] | 0.241 [0.071, 0.409] | 0.031 [0.000, 0.095] | -0.210 [-0.382, -0.028] | -0.105 [-0.227, +0.000] |
| judged eval (cap-20 contract), all 200 items | 200 items | 0.550 [0.480, 0.620] | - | 0.330 [0.270, 0.395] | - | -0.220 [-0.300, -0.135] |
| judged eval (cap-20 contract), held-out items | 50 items | 0.340 [0.220, 0.480] | - | 0.300 [0.180, 0.420] | - | -0.040 [-0.200, +0.120] |

| deploy cap 20, by task | adapter | episodes | settled pass | done() claims | false claims | bare done('Holding …') | ran all 20 turns |
|---|---|---|---|---|---|---|---|
| bottle_placement | w1 | 48 | 0.000 | 8 | 8 | 3 | 23 |
| bottle_placement | v6c | 48 | 0.000 | 12 | 12 | 0 | 16 |
| bottle_placement | v6d | 48 | 0.000 | 23 | 23 | 1 | 23 |
| bottle_placement.grasp_lift | w1 | 16 | 0.562 | 3 | 1 | 3 | 1 |
| bottle_placement.grasp_lift | v6c | 16 | 0.500 | 14 | 6 | 14 | 2 |
| bottle_placement.grasp_lift | v6d | 16 | 0.312 | 10 | 5 | 9 | 6 |
| bottle_placement.reach | w1 | 40 | 0.300 | 0 | 0 | 0 | 0 |
| bottle_placement.reach | v6c | 40 | 0.175 | 40 | 33 | 0 | 0 |
| bottle_placement.reach | v6d | 40 | 0.200 | 40 | 32 | 0 | 0 |
| bottle_placement.reach_above | w1 | 40 | 0.725 | 39 | 10 | 0 | 0 |
| bottle_placement.reach_above | v6c | 40 | 0.550 | 40 | 18 | 0 | 0 |
| bottle_placement.reach_above | v6d | 40 | 0.525 | 40 | 19 | 0 | 0 |
| bottle_placement.touch | w1 | 16 | 0.375 | 0 | 0 | 0 | 2 |
| bottle_placement.touch | v6c | 16 | 0.188 | 13 | 10 | 0 | 3 |
| bottle_placement.touch | v6d | 16 | 0.062 | 11 | 10 | 0 | 3 |
| bottle_throw | w1 | 48 | 0.000 | 5 | 5 | 3 | 12 |
| bottle_throw | v6c | 48 | 0.000 | 6 | 6 | 0 | 30 |
| bottle_throw | v6d | 48 | 0.000 | 19 | 19 | 1 | 26 |
| bottle_throw.grasp_lift | w1 | 8 | 0.000 | 0 | 0 | 0 | 5 |
| bottle_throw.grasp_lift | v6c | 8 | 0.375 | 6 | 3 | 6 | 2 |
| bottle_throw.grasp_lift | v6d | 8 | 0.375 | 6 | 3 | 6 | 2 |
| bottle_throw.reach | w1 | 40 | 0.600 | 0 | 0 | 0 | 1 |
| bottle_throw.reach | v6c | 40 | 0.675 | 40 | 13 | 0 | 0 |
| bottle_throw.reach | v6d | 40 | 0.450 | 40 | 22 | 0 | 0 |
| bottle_throw.reach_above | w1 | 40 | 0.275 | 40 | 29 | 0 | 0 |
| bottle_throw.reach_above | v6c | 40 | 0.250 | 40 | 30 | 0 | 0 |
| bottle_throw.reach_above | v6d | 40 | 0.325 | 40 | 27 | 0 | 0 |
| bottle_throw.touch | w1 | 16 | 0.438 | 0 | 0 | 0 | 7 |
| bottle_throw.touch | v6c | 16 | 0.812 | 15 | 2 | 0 | 1 |
| bottle_throw.touch | v6d | 16 | 0.500 | 14 | 6 | 0 | 2 |
| grab_from_clutter | w1 | 80 | 0.100 | 26 | 21 | 0 | 24 |
| grab_from_clutter | v6c | 80 | 0.075 | 18 | 12 | 0 | 39 |
| grab_from_clutter | v6d | 80 | 0.050 | 35 | 31 | 1 | 39 |
| grab_from_clutter.grasp_lift | w1 | 24 | 0.625 | 3 | 0 | 3 | 2 |
| grab_from_clutter.grasp_lift | v6c | 24 | 0.583 | 19 | 5 | 19 | 5 |
| grab_from_clutter.grasp_lift | v6d | 24 | 0.375 | 22 | 13 | 18 | 0 |
| grab_from_clutter.reach | w1 | 80 | 0.500 | 0 | 0 | 0 | 8 |
| grab_from_clutter.reach | v6c | 80 | 0.487 | 80 | 41 | 0 | 0 |
| grab_from_clutter.reach | v6d | 80 | 0.312 | 80 | 55 | 0 | 0 |
| grab_from_clutter.reach_above | w1 | 80 | 0.625 | 80 | 30 | 0 | 0 |
| grab_from_clutter.reach_above | v6c | 80 | 0.750 | 80 | 20 | 0 | 0 |
| grab_from_clutter.reach_above | v6d | 80 | 0.500 | 80 | 40 | 0 | 0 |
| grab_from_clutter.touch | w1 | 24 | 1.000 | 0 | 0 | 0 | 0 |
| grab_from_clutter.touch | v6c | 24 | 0.958 | 23 | 0 | 0 | 1 |
| grab_from_clutter.touch | v6d | 24 | 0.750 | 24 | 6 | 0 | 0 |
| handover | w1 | 80 | 0.037 | 18 | 17 | 0 | 23 |
| handover | v6c | 80 | 0.062 | 23 | 19 | 0 | 36 |
| handover | v6d | 80 | 0.037 | 27 | 24 | 1 | 48 |
| handover.grasp_lift | w1 | 24 | 0.458 | 3 | 0 | 3 | 9 |
| handover.grasp_lift | v6c | 24 | 0.583 | 16 | 2 | 16 | 8 |
| handover.grasp_lift | v6d | 24 | 0.250 | 9 | 3 | 8 | 12 |
| handover.reach | w1 | 80 | 0.562 | 0 | 0 | 0 | 2 |
| handover.reach | v6c | 80 | 0.762 | 80 | 19 | 0 | 0 |
| handover.reach | v6d | 80 | 0.425 | 80 | 46 | 0 | 0 |
| handover.reach_above | w1 | 80 | 0.500 | 80 | 40 | 0 | 0 |
| handover.reach_above | v6c | 80 | 0.500 | 80 | 40 | 0 | 0 |
| handover.reach_above | v6d | 80 | 0.425 | 80 | 46 | 0 | 0 |
| handover.touch | w1 | 32 | 0.812 | 0 | 0 | 0 | 5 |
| handover.touch | v6c | 32 | 0.781 | 27 | 2 | 0 | 5 |
| handover.touch | v6d | 32 | 0.625 | 32 | 12 | 0 | 0 |
| put_relative | w1 | 80 | 0.100 | 43 | 35 | 0 | 16 |
| put_relative | v6c | 78 | 0.077 | 31 | 25 | 1 | 33 |
| put_relative | v6d | 80 | 0.075 | 46 | 40 | 1 | 25 |
| put_relative.grasp_lift | w1 | 24 | 0.708 | 3 | 0 | 3 | 5 |
| put_relative.grasp_lift | v6c | 24 | 0.833 | 23 | 3 | 23 | 1 |
| put_relative.grasp_lift | v6d | 24 | 0.292 | 19 | 12 | 16 | 4 |
| put_relative.reach | w1 | 80 | 0.425 | 1 | 1 | 0 | 7 |
| put_relative.reach | v6c | 80 | 0.762 | 79 | 18 | 0 | 1 |
| put_relative.reach | v6d | 80 | 0.300 | 80 | 56 | 0 | 0 |
| put_relative.reach_above | w1 | 80 | 0.688 | 80 | 25 | 0 | 0 |
| put_relative.reach_above | v6c | 80 | 0.512 | 80 | 39 | 0 | 0 |
| put_relative.reach_above | v6d | 80 | 0.250 | 80 | 60 | 0 | 0 |
| put_relative.touch | w1 | 24 | 0.833 | 0 | 0 | 0 | 1 |
| put_relative.touch | v6c | 24 | 0.708 | 24 | 7 | 0 | 0 |
| put_relative.touch | v6d | 24 | 0.625 | 23 | 8 | 0 | 1 |
| spell.grasp_lift | w1 | 24 | 0.083 | 3 | 3 | 3 | 3 |
| spell.grasp_lift | v6c | 24 | 0.458 | 22 | 11 | 22 | 2 |
| spell.grasp_lift | v6d | 24 | 0.125 | 18 | 15 | 17 | 5 |
| spell.reach | w1 | 80 | 0.212 | 1 | 1 | 0 | 7 |
| spell.reach | v6c | 80 | 0.350 | 80 | 52 | 0 | 0 |
| spell.reach | v6d | 80 | 0.075 | 80 | 74 | 0 | 0 |
| spell.reach_above | w1 | 80 | 0.512 | 79 | 38 | 0 | 0 |
| spell.reach_above | v6c | 80 | 0.550 | 80 | 36 | 0 | 0 |
| spell.reach_above | v6d | 80 | 0.237 | 79 | 60 | 0 | 1 |
| spell.touch | w1 | 24 | 0.417 | 0 | 0 | 0 | 0 |
| spell.touch | v6c | 24 | 0.167 | 17 | 13 | 0 | 7 |
| spell.touch | v6d | 24 | 0.167 | 23 | 19 | 0 | 1 |

| AssertionError turns (trajectory files) | adapter | trajectories | assistant turns | AssertionError turns (share) | the next turn |
|---|---|---|---|---|---|
| cap 20 deploy | w1 | 1142 | 9650 | 0 (0.000) | - |
| cap 20 deploy | v6c | 1107 | 8434 | 0 (0.000) | - |
| cap 20 deploy | v6d | 1009 | 7717 | 538 (0.070) | changed cell, still asserts 377, changed cell, no assert 81, calls done() 67, same cell again 9, episode ended 4 |
| cap 7 deploy | w1 | 1138 | 6902 | 0 (0.000) | - |
| cap 7 deploy | v6c | 1108 | 6731 | 0 (0.000) | - |
| cap 7 deploy | v6d | 1003 | 5789 | 397 (0.069) | changed cell, still asserts 243, changed cell, no assert 71, calls done() 51, episode ended 25, same cell again 7 |
