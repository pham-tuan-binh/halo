# gemma-warm: the first real Gemma-4-26B-A4B warm start (contract c3)

Agent `smoke27`, 2026-12-05. `google/gemma-4-26B-A4B-it` @ `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` (track `ft-gemma`),
LoRA image SFT on teacher-v5/v4 rows and perception rows, all rendered under rollout contract v3 (every image kept,
no turn counts), then the team's fixed-row unaided evals. The layout and the per-model settings come from the smoke
test (`../smoke27/README.md`).

## Commands (one per stage, from the checkout root)

```bash
UPLOAD=1 bash abc-halo/experiments/gemma-warm/build.sh       # CPU, this host: mix, exact token counts, data bucket
sky launch -c abc-smoke27 abc-halo/experiments/gemma-warm/gemma-warm.sky.yaml --use-spot -i 20 --down -y --env STEP=stress
sky exec   abc-smoke27 abc-halo/experiments/gemma-warm/gemma-warm.sky.yaml --env STEP=train   # resumes after preemption
sky exec   abc-smoke27 abc-halo/experiments/gemma-warm/gemma-warm.sky.yaml --env STEP="eval step2678 main rungs2 full"
# a 1x H100 VM for base, mid-checkpoint, percept and judged runs (queued evals wait for their checkpoint):
sky launch -c abc-smoke27-eval abc-halo/experiments/gemma-warm/gemma-warm.sky.yaml --use-spot -i 20 --down -y \
    --instance-type a3-highgpu-1g --gpus H100:1 --env NGPU=1 --env STEP="eval base main rungs2 full"
sky exec abc-smoke27-eval ... --env STEP="eval step1250 main rungs2 full"     # also: "percept step2678", "judged step2678"
while sleep 300; do bash abc-halo/experiments/gemma-warm/pull.sh abc-smoke27; done   # logs, episodes, adapters here
bash abc-halo/experiments/gemma-warm/analyze.sh             # tables -> results/{main,rungs2,full}.{md,json}
```

Recorded per run: `record.jsonl` (stage, commit, start, seconds, exit code), `train.yaml` (the rendered config),
`tokens.json` / `select.log` (the mix), `split/split.json` (held-out episodes), GPU memory samples (`*.gpu.csv`).

## Mix (seed 0; teacher's "teacher-v5 DONE" one-run recommendation)

| source | filter | rows | exact tokens median / p95 / max |
|---|---|---|---|
| v5 scratch episodes | `target_mode=carried` | 3,117 | 10,495 / 13,491 / 15,043 |
| v5 student-state episodes | carried set: one target mode per state, the reread twins left out | 4,194 | 8,779 / 11,583 / 14,130 |
| teacher-v4-c3 episodes | all (reread by construction) | 3,231 | 7,673 / 11,626 / 12,971 |
| perception, v5 scratch (carried episodes) | `question` target/grippers at `phase` check/low/carry_check: 4,000; held/absent/moved/object/half: 2,000 | 6,000 | 3,803 / 4,398 / 4,475 |
| perception, v5 carried student states | same, 4,000 + 2,000 | 6,000 | 3,800 / 4,414 / 4,688 |
| **total** | | **22,542** | 4,379 / 11,798 / **15,043** |

v5 perception has no offset questions. Held out: 5 % of episodes with their perception rows (`split_rows.py`, seed 0):
21,420 train / 1,122 validation rows. No row dropped. Token counts are exact (`link_rows.py`: the model's tokenizer,
our template, the processor's own image expansion, 267 tokens per 640x480 frame; within 1 token of the VM collator on
a check row), hence `max_length: 16384`; the rows' `tokens_est` gave max 11.1k.

## Training

`configs/sft-image-lora.yaml` rendered for `gemma4-26b` (`../smoke27/models.sh`): LoRA r32/a64 on q/k/v/o (PEFT) and
native grouped expert LoRA on the 128 experts' gate/up/down (974.6M trainable), lr 1e-4 cosine, warmup 10, 8 rows per
optimizer step (per-device batch 1 x 2 GPUs x accumulation 4), one epoch = 2,678 steps, gradient checkpointing,
`torchrun --nproc_per_node=2`, ep1 with ZeRO-3 (`--fsdp_reshard_after_forward=true`), a full checkpoint (adapter +
optimizer, 5.5 GB) every 250 steps copied to a persistent GCS bucket.

- Memory ceiling, measured first (`stress`: the 16 longest rows, 14.3k-15.0k tokens, 6 steps): peak 73.8 / 73.4 GB.
