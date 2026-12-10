# Image GRPO smoke on Gemma-4-26B-A4B (agent gemma-grpo)

Question: does environmental GRPO train Gemma 4 on `abc_code` image rows once `turn_images.py` admits the family
(halo-private `3ddbb4f0`)? Do the images reach the model, and does the weight sync reach the server? What memory,
step time and GPU layout does it need?

Setup: one a3-highgpu-4g spot VM (asia-south2-b, $16.80/h catalogue), Halo 1.3.0 image + `halo:vllm-0.32.0`.
Base Gemma at `4d7ae498`, our image template (`abc-halo/templates/gemma4-image-nothink.jinja`) for trainer and server.
Contract v3 (`signal-v3.yaml`: 7 turns, every image kept, 1,536 tokens a turn, 15k an episode, T 0.7).
Config `configs/grpo-gemma4-image-smoke.yaml`: attention LoRA r32 (q/k/v/o), ep1 with grouped GEMM, lr 1e-4, 2 groups
of 8 episodes per step, 3 steps. Rows: 48 reach_above/reach rows, generator seed 1631. Commands in `run.sh`; small
results in `results/`. Logs, sync polls, GPU samples and the step-3 adapter are on the lead's host under
`abc-halo/runs/gemma-grpo/` (not committed).

## Results

### Images reach the model (`image_probe.py`, 8 reset frames, `results/probe.json`)

- The engine's prompt ids carry 266 expanded placeholders per 640x480 frame.
- Halo's count check passed on all 8 rows.

Mean |trainer − engine| log-prob per sampled token (256 tokens a row, T 1). The trainer here is plain HF bf16 SDPA on
one H100.

| variant | real images | real, causal mask | black frames | no image keys |
|---|---|---|---|---|
| token-weighted gap | **0.058** | 0.081 | 0.277 | 0.237 |

- Real images are closest to the engine on every row.
- The causal-mask variant is farther on 8/8 rows, so the engine attends bidirectionally over image tokens, as our
  rows do through `mm_token_type_ids`.

### Training (`results/steps.json`)

| layout | step | loss | grad norm | step s | rollout / no-grad / micro-step s | sync s | log-ratio mean | longest episode gen tokens | peak MiB per GPU (nvidia-smi) |
|---|---|---|---|---|---|---|---|---|---|
| 1 trainer + 1 server | 1 | 0.0827 | 0.575 | 426.9 | 77 / 67 / 235 | 1.27 | −0.068 | 3,492 | trainer 80,239 |
| | 2 | **OOM** in `training_step` (76.3 GiB allocated) | | | | | | | |
| 2 trainers (ZeRO-3) + 1 server | 1 | 0.1325 | 1.063 | 338.8 | 93 / 45 / 153 | 2.02 | −0.067 | 4,275 | 70,929 / 70,609 |
| | 2 | −0.0274 | 0.322 | 342.5 | 71 / 45 / 161 | 1.65 | −0.060 | 5,247 | |
| | 3 | −0.0207 | 0.662 | 252.3 | 54 / 33 / 117 | 1.64 | −0.066 | 4,058 | |

- The server GPU held 80,525 MiB at `VLLM_GPU_MEM=0.90`.
- No invalid episodes, no fence raise.
- The parity probe at start: 0.009 nats (the family doc's value).
- IS ratio mean 0.976-0.981.
- Longest episode, estimated from the completions log (text tokens + 268 per image): ~11.9k tokens (2-trainer run),
  ~9.8k (1-trainer step 1).

### Weight sync reaches the server (`sync_watch.py`, `results/*.sync-report.jsonl`)

The served prompt log-prob sum of one fixed text, polled every 10 s:

| 2-trainer run, served answer | when | answers | sum |
|---|---|---|---|
| base | before training | 44 | −517.6911 |
| base, alternate value while rollouts ran | at random | 2 | −529.0439 |
| after sync 1 | from 23:02:00 (end of step 1) | 35 | −530.8050 |
| after sync 2 | from 23:07:52 (end of step 2) | 26 | −521.5390 / −515.3711 once |

Each sync changed the served model at the step boundary, and the new value held until the next one. The 1-trainer run
showed the same after its step 1 (−521.3914, 19 answers).

### Smallest layout that works

- **2 trainer H100s (ZeRO-3, `--fsdp_reshard_after_forward=true`) + 1 server H100.** On GCP that is a3-highgpu-4g,
  with one GPU idle.
- One trainer H100 runs out of memory by step 2 at contract-v3 row lengths.

### Cost

- **VM:** 1 h 23 min, $23.23 at catalogue (`sky cost-report`); no preemption.
- **Per step (2-trainer layout, 16 episodes):** mean 311 s → $1.45 at $16.80/h.
- **200 steps:** ~17.3 h of steps. That is ~$290 at $16.80/h, $203 at $11.72/h (europe-west2 catalogue) and $75 at
  $4.35/h (europe-north1, no capacity today). Add ~25 min of setup, weight download and server start.

## Not measured

- Rows near the contract's 15k cap on 2 trainers: the longest here was ~11.9k (estimate).
- More than 3 steps, learning, and starting from smoke27's step-2678 weights.
- More episodes per step.

## Fixed on the way

The GCP image exports `NCCL_NET=gIB`, and `sudo -E` carried it into the server container past the compose file's
`Socket` default. The server then refused the trainer's weight-sync group ("NCCL error: invalid usage"). `run.sh`
now serves with `NCCL_NET=Socket`.
