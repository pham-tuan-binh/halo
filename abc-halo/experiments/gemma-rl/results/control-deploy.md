| suite | run | episodes | final pass [95 %] | pass at any point [95 %] | done() rate | stop precision | success-claim precision | reached then left (of all / of reached) | mean turns | ended by |
|---|---|---|---|---|---|---|---|---|---|---|
| rungs2 | start-deploy7s16 | 512 | 0.498 [0.359, 0.633] | 0.568 [0.426, 0.703] | 0.60 | 0.71 | 0.63 | 0.07 / 0.12 | 6.4 | agent_done 306, turn_budget 201, success 5 |
| rungs2 | start-deploy7s16 | 512 | 0.498 [0.365, 0.639] | 0.568 [0.430, 0.709] | 0.60 | 0.71 | 0.63 | 0.07 / 0.12 | 6.4 | agent_done 306, turn_budget 201, success 5 |
| rungs2 | ctl-step40-deploy7s16 | 512 | 0.559 [0.434, 0.686] | 0.592 [0.463, 0.721] | 0.60 | 0.77 | 0.86 | 0.03 / 0.06 | 6.4 | agent_done 312, turn_budget 195, success 5 |
| rungs2 | start-deploy7s16 − start-deploy7s16 (paired, 32 rows) | | +0.000 [+0.000, +0.000] | | | | | | | |
| rungs2 | ctl-step40-deploy7s16 − start-deploy7s16 (paired, 32 rows) | | +0.061 [+0.021, +0.104] | +0.023 [-0.008, +0.057] | +0.00 | | | | | |
