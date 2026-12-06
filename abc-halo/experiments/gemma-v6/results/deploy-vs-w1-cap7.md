| suite | run | episodes | final pass [95 %] | pass at any point [95 %] | done() rate | stop precision | success-claim precision | reached then left (of all / of reached) | mean turns | ended by |
|---|---|---|---|---|---|---|---|---|---|---|
| main | w1-step2678-deploy7 | 800 | 0.575 [0.501, 0.649] | 0.711 [0.635, 0.781] | 0.55 | 0.57 | 0.56 | 0.14 / 0.19 | 5.7 | agent_done 440, turn_budget 360 |
| main | v6-step2644-deploy7 | 800 | 0.603 [0.527, 0.672] | 0.701 [0.623, 0.771] | 0.92 | 0.62 | 0.62 | 0.10 / 0.14 | 5.9 | agent_done 738, turn_budget 62 |
| main | v6-step2644-deploy7 − w1-step2678-deploy7 (paired, 100 rows) | | +0.028 [-0.028, +0.085] | -0.010 [-0.062, +0.042] | +0.37 | | | | | |
| rungs2 | w1-step2678-deploy7 | 256 | 0.539 [0.410, 0.676] | 0.602 [0.469, 0.734] | 0.60 | 0.78 | 0.80 | 0.06 / 0.10 | 6.4 | agent_done 153, turn_budget 101, success 2 |
| rungs2 | v6-step2644-deploy7 | 256 | 0.520 [0.391, 0.645] | 0.566 [0.438, 0.691] | 0.64 | 0.74 | 0.74 | 0.05 / 0.08 | 6.3 | agent_done 165, turn_budget 91 |
| rungs2 | v6-step2644-deploy7 − w1-step2678-deploy7 (paired, 32 rows) | | -0.020 [-0.102, +0.059] | -0.035 [-0.109, +0.035] | +0.04 | | | | | |
| full | w1-step2678-deploy7 | 336 | 0.060 [0.021, 0.107] | 0.092 [0.039, 0.155] | 0.31 | 0.07 | 0.14 | 0.03 / 0.35 | 6.8 | turn_budget 230, agent_done 106 |
| full | v6-step2644-deploy7 | 336 | 0.009 [0.000, 0.018] | 0.012 [0.003, 0.024] | 0.23 | 0.01 | 0.05 | 0.00 / 0.25 | 6.7 | turn_budget 258, agent_done 78 |
| full | v6-step2644-deploy7 − w1-step2678-deploy7 (paired, 42 rows) | | -0.051 [-0.098, -0.012] | -0.080 [-0.137, -0.030] | -0.09 | | | | | |
