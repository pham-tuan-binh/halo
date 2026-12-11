# General check, RL step 70 (long12/checkpoint-70) against base and one-3980

Merged and served: the RL adapter `gs://abc-ggrpo-ckpt-0/long12/checkpoint-70` (LoRA r64 on q/k/v/o) folded by Halo's streaming merge onto the merged start, rebuilt on the VM exactly as gemma-rl's `run.sh start` builds it (`gs://abc-one-ckpt-0/checkpoint-3980` folded onto google/gemma-4-26B-A4B-it@4d7ae498, the hub processor beside it; the bucket copy `merged/one-3980` held 2 of 11 shards). Served by gemma-warm/run.sh's `general` stage with HUB_TEMPLATE=1: Halo's vLLM 0.32.0 image, the model's own (hub) chat template, temperature 0, the same 400 items as base, w1, v6e and one. Run record: `gs://abc-one-ckpt-0/judged3/rl-long12-70/general/rl-long12-70-hub` (job 30, europe-west2-b).

## Against base
| category | items | base-hub | step3980-hub | rl-long12-70-hub | step3980-hub − base-hub | rl-long12-70-hub − base-hub |
|---|---|---|---|---|---|---|
| instruction | 100 | 0.88 [0.81, 0.94] | 0.88 [0.81, 0.94] | 0.89 [0.82, 0.95] | +0.00 [-0.06, +0.05] | +0.01 [-0.03, +0.06] |
| knowledge | 100 | 0.82 [0.75, 0.89] | 0.84 [0.77, 0.91] | 0.83 [0.76, 0.90] | +0.02 [-0.03, +0.07] | +0.01 [-0.04, +0.05] |
| math | 100 | 0.93 [0.88, 0.97] | 0.95 [0.90, 0.99] | 0.95 [0.90, 0.99] | +0.02 [-0.02, +0.06] | +0.02 [-0.02, +0.06] |
| tool | 100 | 0.94 [0.89, 0.98] | 0.93 [0.88, 0.98] | 0.93 [0.88, 0.98] | -0.01 [-0.03, +0.00] | -0.01 [-0.03, +0.00] |

worst drop, step3980-hub − base-hub: tool -0.01 [-0.03, +0.00]

worst drop, rl-long12-70-hub − base-hub: tool -0.01 [-0.03, +0.00]

## Against one-3980
| category | items | step3980-hub | rl-long12-70-hub | rl-long12-70-hub − step3980-hub |
|---|---|---|---|---|
| instruction | 100 | 0.88 [0.81, 0.94] | 0.89 [0.82, 0.95] | +0.01 [-0.04, +0.06] |
| knowledge | 100 | 0.84 [0.77, 0.91] | 0.83 [0.76, 0.90] | -0.01 [-0.03, +0.00] |
| math | 100 | 0.95 [0.90, 0.99] | 0.95 [0.90, 0.99] | +0.00 [+0.00, +0.00] |
| tool | 100 | 0.93 [0.88, 0.98] | 0.93 [0.88, 0.98] | +0.00 [+0.00, +0.00] |

worst drop, rl-long12-70-hub − step3980-hub: knowledge -0.01 [-0.03, +0.00]
