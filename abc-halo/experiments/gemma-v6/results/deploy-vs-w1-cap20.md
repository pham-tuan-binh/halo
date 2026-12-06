| suite | run | episodes | final pass [95 %] | pass at any point [95 %] | done() rate | stop precision | success-claim precision | reached then left (of all / of reached) | mean turns | ended by |
|---|---|---|---|---|---|---|---|---|---|---|
| main | w1-step2678-deploy20 | 800 | 0.497 [0.426, 0.571] | 0.711 [0.636, 0.784] | 0.97 | 0.51 | 0.56 | 0.21 / 0.30 | 7.3 | agent_done 775, turn_budget 25 |
| main | v6-step2644-deploy20 | 800 | 0.620 [0.546, 0.691] | 0.726 [0.650, 0.795] | 1.00 | 0.62 | 0.62 | 0.11 / 0.15 | 6.0 | agent_done 798, turn_budget 2 |
| main | v6-step2644-deploy20 − w1-step2678-deploy20 (paired, 100 rows) | | +0.122 [+0.061, +0.185] | +0.015 [-0.030, +0.064] | +0.03 | | | | | |
| rungs2 | w1-step2678-deploy20 | 256 | 0.574 [0.457, 0.695] | 0.668 [0.551, 0.789] | 0.82 | 0.68 | 0.73 | 0.09 / 0.14 | 9.4 | agent_done 212, turn_budget 40, success 2, physics_budget 2 |
| rungs2 | v6-step2644-deploy20 | 256 | 0.594 [0.469, 0.711] | 0.664 [0.543, 0.773] | 0.85 | 0.69 | 0.71 | 0.07 / 0.11 | 8.8 | agent_done 218, turn_budget 36, physics_budget 2 |
| rungs2 | v6-step2644-deploy20 − w1-step2678-deploy20 (paired, 32 rows) | | +0.020 [-0.062, +0.102] | -0.004 [-0.082, +0.086] | +0.03 | | | | | |
| full | w1-step2678-deploy20 | 336 | 0.057 [0.024, 0.092] | 0.098 [0.048, 0.158] | 0.71 | 0.08 | 0.14 | 0.04 / 0.42 | 12.1 | agent_done 238, turn_budget 98 |
| full | v6-step2644-deploy20 | 336 | 0.021 [0.006, 0.042] | 0.021 [0.006, 0.042] | 0.50 | 0.04 | 0.11 | 0.00 / 0.00 | 14.9 | agent_done 170, turn_budget 165, physics_budget 1 |
| full | v6-step2644-deploy20 − w1-step2678-deploy20 (paired, 42 rows) | | -0.036 [-0.068, -0.006] | -0.077 [-0.125, -0.033] | -0.21 | | | | | |
