| suite | run | episodes | final pass [95 %] | pass at any point [95 %] | done() rate | stop precision | success-claim precision | reached then left (of all / of reached) | mean turns | ended by |
|---|---|---|---|---|---|---|---|---|---|---|
| main | v6-step2644 | 800 | 0.609 [0.536, 0.675] | 0.713 [0.636, 0.778] | 0.30 | 0.05 | 0.05 | 0.10 / 0.15 | 4.2 | success 526, agent_done 244, turn_budget 30 |
| main | v6-step2644-deploy7 | 800 | 0.603 [0.527, 0.672] | 0.701 [0.623, 0.771] | 0.92 | 0.62 | 0.62 | 0.10 / 0.14 | 5.9 | agent_done 738, turn_budget 62 |
| main | v6-step2644-deploy20 | 800 | 0.620 [0.550, 0.694] | 0.726 [0.656, 0.794] | 1.00 | 0.62 | 0.62 | 0.11 / 0.15 | 6.0 | agent_done 798, turn_budget 2 |
| main | v6-step2644-deploy7 − v6-step2644 (paired, 100 rows) | | -0.006 [-0.051, +0.040] | | | | | | | |
| main | v6-step2644-deploy20 − v6-step2644-deploy7 (paired, 100 rows) | | +0.017 [-0.019, +0.052] | +0.025 [-0.005, +0.055] | +0.08 | | | | | |
| rungs2 | v6-step2644 | 256 | 0.523 [0.387, 0.656] | 0.559 [0.426, 0.680] | 0.14 | 0.03 | 0.03 | 0.04 / 0.06 | 5.8 | success 137, turn_budget 83, agent_done 36 |
| rungs2 | v6-step2644-deploy7 | 256 | 0.520 [0.387, 0.645] | 0.566 [0.430, 0.688] | 0.64 | 0.74 | 0.74 | 0.05 / 0.08 | 6.3 | agent_done 165, turn_budget 91 |
| rungs2 | v6-step2644-deploy20 | 256 | 0.594 [0.473, 0.707] | 0.664 [0.547, 0.773] | 0.85 | 0.69 | 0.71 | 0.07 / 0.11 | 8.8 | agent_done 218, turn_budget 36, physics_budget 2 |
| rungs2 | v6-step2644-deploy7 − v6-step2644 (paired, 32 rows) | | -0.004 [-0.062, +0.055] | | | | | | | |
| rungs2 | v6-step2644-deploy20 − v6-step2644-deploy7 (paired, 32 rows) | | +0.074 [-0.004, +0.152] | +0.098 [+0.031, +0.168] | +0.21 | | | | | |
| full | v6-step2644 | 336 | 0.009 [0.000, 0.021] | 0.009 [0.000, 0.021] | 0.20 | 0.00 | 0.00 | 0.00 / 0.00 | 6.7 | turn_budget 265, agent_done 68, success 3 |
| full | v6-step2644-deploy7 | 336 | 0.009 [0.000, 0.021] | 0.012 [0.003, 0.024] | 0.23 | 0.01 | 0.05 | 0.00 / 0.25 | 6.7 | turn_budget 258, agent_done 78 |
| full | v6-step2644-deploy20 | 336 | 0.021 [0.006, 0.042] | 0.021 [0.006, 0.042] | 0.50 | 0.04 | 0.11 | 0.00 / 0.00 | 14.9 | agent_done 170, turn_budget 165, physics_budget 1 |
| full | v6-step2644-deploy7 − v6-step2644 (paired, 42 rows) | | +0.000 [-0.012, +0.012] | | | | | | | |
| full | v6-step2644-deploy20 − v6-step2644-deploy7 (paired, 42 rows) | | +0.012 [-0.006, +0.030] | +0.009 [-0.006, +0.024] | +0.27 | | | | | |
