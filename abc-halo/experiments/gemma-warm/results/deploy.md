| suite | run | episodes | final pass [95 %] | pass at any point [95 %] | done() rate | stop precision | success-claim precision | reached then left (of all / of reached) | mean turns | ended by |
|---|---|---|---|---|---|---|---|---|---|---|
| main | step2678 | 800 | 0.619 [0.549, 0.688] | 0.619 [0.549, 0.688] | 0.17 | 0.01 | 0.01 | 0.00 / 0.00 | 4.1 | success 559, agent_done 135, turn_budget 106 |
| main | step2678-deploy7 | 800 | 0.575 [0.497, 0.642] | 0.711 [0.632, 0.780] | 0.55 | 0.57 | 0.56 | 0.14 / 0.19 | 5.7 | agent_done 440, turn_budget 360 |
| main | step2678-deploy20 | 800 | 0.497 [0.425, 0.565] | 0.711 [0.632, 0.779] | 0.97 | 0.51 | 0.56 | 0.21 / 0.30 | 7.3 | agent_done 775, turn_budget 25 |
| main | step2678-deploy7 − step2678 (paired, 100 rows) | | -0.044 [-0.094, +0.003] | | | | | | | |
| main | step2678-deploy20 − step2678-deploy7 (paired, 100 rows) | | -0.077 [-0.122, -0.034] | +0.000 [-0.031, +0.032] | +0.42 | | | | | |
| rungs2 | step2678 | 256 | 0.570 [0.433, 0.703] | 0.570 [0.433, 0.703] | 0.11 | 0.00 | 0.00 | 0.00 / 0.00 | 5.9 | success 146, turn_budget 83, agent_done 27 |
| rungs2 | step2678-deploy7 | 256 | 0.539 [0.406, 0.672] | 0.602 [0.469, 0.727] | 0.60 | 0.78 | 0.80 | 0.06 / 0.10 | 6.4 | agent_done 153, turn_budget 101, success 2 |
| rungs2 | step2678-deploy20 | 256 | 0.574 [0.453, 0.695] | 0.668 [0.543, 0.789] | 0.82 | 0.68 | 0.71 | 0.09 / 0.14 | 9.4 | agent_done 212, turn_budget 40, success 2, physics_budget 2 |
| rungs2 | step2678-deploy7 − step2678 (paired, 32 rows) | | -0.031 [-0.102, +0.043] | | | | | | | |
| rungs2 | step2678-deploy20 − step2678-deploy7 (paired, 32 rows) | | +0.035 [-0.031, +0.098] | +0.066 [+0.020, +0.113] | +0.23 | | | | | |
| full | step2678 | 336 | 0.051 [0.015, 0.095] | 0.051 [0.015, 0.095] | 0.32 | 0.00 | 0.00 | 0.00 / 0.00 | 6.8 | turn_budget 213, agent_done 106, success 17 |
| full | step2678-deploy7 | 336 | 0.060 [0.021, 0.107] | 0.092 [0.039, 0.158] | 0.31 | 0.07 | 0.07 | 0.03 / 0.35 | 6.8 | turn_budget 230, agent_done 106 |
| full | step2678-deploy20 | 336 | 0.057 [0.027, 0.092] | 0.098 [0.048, 0.158] | 0.71 | 0.08 | 0.08 | 0.04 / 0.42 | 12.1 | agent_done 238, turn_budget 98 |
| full | step2678-deploy7 − step2678 (paired, 42 rows) | | +0.009 [-0.024, +0.042] | | | | | | | |
| full | step2678-deploy20 − step2678-deploy7 (paired, 42 rows) | | -0.003 [-0.051, +0.045] | +0.006 [-0.042, +0.051] | +0.39 | | | | | |
