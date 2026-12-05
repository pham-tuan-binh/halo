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
- Run (job `train`, no preemption): 2,678 steps, trainer runtime 22,290 s (job 22,993 s with load and 11 eval
  passes), ~6.3-7.6 s/step (perception rows are short), **peak 74.1 / 73.3 GB** per GPU. Train loss (mean per 250
  steps) 0.282 → 0.167 → 0.159 → 0.148 → 0.151 → 0.143 → 0.141 → 0.137 → 0.129 → 0.130 → 0.125; eval loss on the
  1,122 held-out rows 0.1709 (250) → 0.1597 → 0.1531 → 0.1485 → 0.1448 → 0.1420 → 0.1353 → 0.1324 → 0.1304 → 0.1281
  (2,500) → 0.1283 (2,678): flat over the last ~500 steps.
- Checkpoints: `gs://abc-gwarm-ckpt-0/checkpoint-{250..2678}` (adapter 1.9 GB + optimizer 3.6 GB each). The copy to the
  bucket first renamed a `.part` directory on the rclone mount, which left `optimizer_meta.pt` behind in every
  `.part` (moved into place afterwards; run.sh now copies in place, `trainer_state.json` last). Resume was never needed.
- Bugs hit and fixed on the way (run.sh): an orphaned `nvidia-smi` sampler kept a job alive; an empty glob under
  `pipefail` killed `train`; a queued eval merged a checkpoint the bucket was still writing (now waits for the adapter
  files and copies them locally); vLLM data parallelism over 2 GPUs crash-looped for Gemma (`NCCL error: invalid
  usage`), so evals serve on one GPU. Every stage ends with exit 141 (SIGPIPE at script exit) after its outputs and
  `record.jsonl` (rc 0) are written: sky shows FAILED; cosmetic, not chased.

## Results

Fixed rows of the warm-start study (sha256 = bigbase's), 8 samples, unaided, contract c3, our template for every model,
merged adapters served by `halo:vllm-0.32.0` on one H100. `results/{main,rungs2,full}.md` (analyze.sh) hold every slice.

| suite / slice | base Gemma | step1250 | step2678 [95 %] | Δ vs base, paired [95 %] |
|---|---|---|---|---|
| reach pooled (100 rows x 8) | 0.046 | 0.492 | **0.619** [0.547, 0.684] | +0.573 [+0.504, +0.640] |
| reach / reach_above | 0.035 / 0.058 | 0.453 / 0.532 | 0.585 / 0.652 | +0.550 / +0.595 |
| touch (17 rows x 8) | 0.154 | 0.654 | **0.743** [0.574, 0.882] | +0.588 [+0.441, +0.735] |
| grasp_lift (15 rows x 8) | 0.008 | 0.300 | **0.375** [0.183, 0.575] | +0.367 [+0.167, +0.583] |
| full tasks (42 rows x 8) | 0.000 | 0.027 | **0.051** [0.015, 0.092] | +0.051 [+0.015, +0.095] |

- Full tasks by family (step2678): grab_from_clutter 0.175, handover 0.025, put_relative 0.013, bottle_placement 0,
  bottle_throw 0 (objective 0.14-0.19 on handover and put_relative). The mix's episode rows by rung: reach_above 1,292, reach
  2,105, touch 2,976, grasp_lift 3,353, carry_to 716, **full 100** (grab_from_clutter 45, put_relative 55; none of
  handover, bottle placement or bottle throw).
- Base Gemma with the hub template (bigbase's c3 reach run): 0.050; paired against ours +0.004 [−0.013, +0.021]: the
  template does not change the base model.
- Mean final distance on reach 18.2 → 6.3 cm; valid-cell rate 0.99 → 1.00; the model ends 17 % of reach episodes with
  done() (base 88 %), because the success check ends most of them first (see "Deployment mode").
- **Judged eval** (`run.py judged-eval --seed 1`, 200 episodes, 0 invalid): base 0.04 (mean reward 0.093) → merged
  step2678 **0.535** (0.693); fixed eval set 0.04 → 0.61, fresh eval 0.06 → 0.58, fresh held-out 0.02 → 0.34. 995 s
  on one H100.
- **The adapter cannot be served as an adapter.** vLLM 0.32 refuses Halo's native expert LoRA
  (`…experts.experts.down_proj.lora_A is unsupported LoRA weight`), and `scripts/after_training/export_engine_adapter.py`
  refuses Gemma by design (merged weights are the supported path). A submission's judged eval must serve the merged
  checkpoint (~52 GB): `judged_eval.py --model <merged> --chat-template abc-halo/templates/gemma4-image-nothink.jinja
  --reasoning-parser ''`. An attention-only LoRA would be servable as an adapter.

### percept's check-turn probe (step2678)

`run.sh percept step2678` with all nine variants, the 470 states of bigbase's matched set (64 scene draws), one reply
per state and variant. percept's prompts use the 9B pilot contract, not c3. Grid units of the 0-1000 image.

| | base Gemma (bigbase) | arm (b) 9B | Gemma step2678 |
|---|---|---|---|
| grasp-point error, single turn / in history | 81 / 96 | 58 / 74 | **9.1 / 9.4** |
| target error, single turn / in history | 93 / 15 | 43 / 0 | 19 / 3 |
| check cell offset (h-full): rank / right direction / error (parsed) | 0.13 / 0.41 / 139 (406) | 0.00 / 0.65 / 50 (470) | **0.54 / 0.74 / 13** (354) |
| swap: answer moves with the previous turn's / another scene's image | 74 / 94 | 16 / 16 | 93 / 134 |
| swap: answer nearer the donor scene's truth | 0.48 | 0.47 | 0.59 |

The check reading is accurate and follows the current image. Caveats: 116 of 470 check replies did not parse as
offsets; the probe's states come from train-split scenes, which v5's rows may share (the eval rows are eval-split, with
0 shared pairs in teacher's contamination check).

## Time and cost (catalogue, spot)

| stage | where | time | cost |
|---|---|---|---|
| build.sh (mix, exact counts) + bucket upload | this host | 2 min + ~20 min upload | - |
| stress (16 longest rows) | a3-highgpu-2g, $6.45/h | ~5 min incl. load | ~$0.5 |
| train, one epoch, 2,678 steps | a3-highgpu-2g | 6 h 23 min | ~$41 |
| merge (streaming, expert LoRA folded) | either VM | 7-8 min | - |
| eval, 3 suites (1,392 episodes) | 1x H100 | ~75 min (base) to ~85 min (adapter) | ~$4.5 on a3-highgpu-1g |
| percept probe (470 states x 9 variants) | 1x H100 | ~25 min | ~$1.5 |
| judged eval (200 episodes) | 1x H100 | 17 min | ~$1 |

## Deployment mode (owner's question: no success detector, no visible turn count)

`end_on_success: false` (`abc_rl` `EnvConfig`, the `abc_code` environment kwarg; default `true`, so the standard eval
is unchanged): the success check no longer ends an episode; it ends on done(), the silent turn cap, or the visible
physics budget. Contract v3 (`show_turn_budget: false`) already emits no "This is your last turn" tail and no turn
count, so nothing else had to change. Commands (merged step2678, both caps in parallel on the 2-GPU VM):

```bash
sky exec abc-smoke27 abc-halo/experiments/gemma-warm/gemma-warm.sky.yaml --gpus H100:1 --env GPU=0 --env PORT=8000 \
    --env TAG=-deploy7 --env DEPLOY=1 --env MAX_TURNS=7 --env STEP="eval step2678 main rungs2 full"
sky exec abc-smoke27 abc-halo/experiments/gemma-warm/gemma-warm.sky.yaml --gpus H100:1 --env GPU=1 --env PORT=8001 \
    --env MAXLEN=65536 --env TAG=-deploy20 --env DEPLOY=1 --env MAX_TURNS=20 --env STEP="eval step2678 main rungs2 full"
python3 abc-halo/experiments/gemma-warm/deploy_table.py abc-halo/runs/gemma-warm/eval \
    --runs step2678-deploy7 step2678-deploy20 --standard step2678 \
    --alias step2678-deploy20/full=abc-halo/runs/gemma-warm/eval/step2678-deploy20b/full   # results/deploy.{md,json}
```

(Cap 20's full suite ran as `-deploy20b` on the other GPU to finish sooner: same settings.) Full table:
`results/deploy.md`. Summary:

| suite | standard final pass | deploy cap 7 final / any point | deploy cap 20 final / any point | cap 20 − cap 7 final (paired) | stop precision cap 7 / 20 (success claims) |
|---|---|---|---|---|---|
| reach | 0.619 | 0.575 / 0.711 | 0.497 / 0.711 | **−0.077 [−0.122, −0.034]** | 0.56 / 0.56 |
| touch + grasp_lift | 0.570 | 0.539 / 0.602 | 0.574 / 0.668 | +0.035 [−0.031, +0.098] | 0.80 / 0.71 |
| full | 0.051 | 0.060 / 0.092 | 0.057 / 0.098 | −0.003 [−0.051, +0.045] | 0.07 / 0.08 |

- The detector's share: deploy cap 7 − standard = reach −0.044 [−0.094, +0.003], touch/grasp −0.031 [−0.102, +0.043],
  full +0.009: small.
- More turns do not help: on reach the goal is reached as often (0.711) but left more (30 % vs 19 % of goal-reaching
  episodes; median final distance of those 3.8-4.0 cm). Cap-20 prompts reach 35.8k-41.3k tokens (65k context needed),
  ~2.7x the longest training row: a confound.
- The stop: done() rate 0.55 (cap 7) / 0.97 (cap 20) on reach; success claims are right 56 % of the time. At cap 20,
  375 of 775 reach stops are "Not completed: Two corrections at the object did not complete the rung." (a phrase in
  499 training rows), 170 of which end in a passing state.
