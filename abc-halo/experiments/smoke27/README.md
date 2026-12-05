# smoke27: does our image SFT → serve → eval chain run on a bigger base model?

Agent `smoke27`, 2026-12-05. Question: before the final run, does the exact pipeline the 9B used (LoRA image SFT
through Halo, adapter merge, Halo's vLLM image, the unaided rollout contract, the judged eval) work on
`google/gemma-4-26B-A4B-it` (track `ft-gemma`, the owner's primary since the lead's priority change) and
`Qwen/Qwen3.8-27B` (`ft-hf`, fallback), what does it need, and what does it cost? Plumbing checks, not results:
the smoke adapters train 40 steps on 480 rows.

Pinned revisions: Gemma `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, Qwen3.8-27B
`37561816e66b5b9153b1b64c10968c18c1e6f4a0` (the same as `baseline-sample/bigbase/run.sh`).

## Commands

From the checkout root. Model-specific settings live in one table, `models.sh` (`model_spec KEY`); the SFT recipe is
`abc-halo/configs/sft-image-lora.yaml` (the warm-start recipe, model-agnostic), rendered per model by
`model_config KEY BASE OUT [key=value ...]`.

```bash
# CPU, this host (abc-halo/.venv-halo)
python3 abc-halo/experiments/smoke27/make_rows.py --rows abc-halo/data/teacher-v4-c3/train.jsonl --out abc-halo/data/smoke27
python3 abc-halo/experiments/smoke27/make_rows.py --rows abc-halo/data/teacher-v4-c3/train.jsonl --out <tmp> \
    --stress 16 --stress-est 14800,15400 --stress-name stress16          # 16.8-17.9k-token rows (exact)
source abc-halo/experiments/smoke27/models.sh && model_config gemma4-26b abc-halo/configs/sft-image-lora.yaml /tmp/g.yaml
abc-halo/.venv-halo/bin/python abc-halo/infra/sft/check_sft_config.py /tmp/g.yaml                     # config_ok
abc-halo/.venv-halo/bin/python abc-halo/infra/sft/inspect_labels.py abc-halo/data/smoke27/train.jsonl 0 \
    --model google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \
    --template abc-halo/templates/gemma4-image-nothink.jinja --marker $'<|turn>model\n' --eos '<turn|>'   # labels_ok

# GPU (2x H100 for Gemma; NGPU=2 adds torchrun, ZeRO-3 via TRAIN_ARGS)
sky launch -c abc-smoke27 abc-halo/experiments/smoke27/smoke27.sky.yaml --use-spot -i 20 --down -y \
    --instance-type a3-highgpu-2g --gpus H100:2 --env NGPU=2
X="--gpus H100:2 --instance-type a3-highgpu-2g --env NGPU=2 --env TRAIN_ARGS=--fsdp_reshard_after_forward=true"
sky exec abc-smoke27 abc-halo/experiments/smoke27/smoke27.sky.yaml $X --env STEP="sft gemma4-26b 40"
sky exec abc-smoke27 abc-halo/experiments/smoke27/smoke27.sky.yaml $X --env STEP="eval gemma4-26b tuned"   # merge, serve, 10x4
sky exec abc-smoke27 abc-halo/experiments/smoke27/smoke27.sky.yaml $X --env STEP="eval gemma4-26b base"
sky exec abc-smoke27 abc-halo/experiments/smoke27/smoke27.sky.yaml $X --env STEP="judged gemma4-26b base"
bash abc-halo/experiments/smoke27/pull.sh            # records, logs, episodes -> abc-halo/runs/smoke27 (no weights)
```

## Gemma-4-26B-A4B

### CPU checks

- **Image SFT config: admitted** (`check_sft_config.py` config_ok). Halo's own VLM row map and collator
  (`inspect_labels.py`, which now takes `--model/--revision/--template/--marker/--eos`; defaults unchanged) render a
  4-image teacher row and train exactly the 2 assistant replies, 0 image tokens trained: `labels_ok`.
- **Template: our own copy needed.** With thinking off, the hub template's generation prompt is
  `<|turn>model\n<|channel>thought\n<channel|>`, while history and trained turns render `<|turn>model\n<reply>`
  with no thought block: trained and served renders differ. `abc-halo/templates/gemma4-image-nothink.jinja` = the hub
  template + the empty thought block on every model turn when thinking is off. On 140 assistant turns of the smoke
  rows, generation prompt + reply is an exact prefix of the trained render (0 mismatches), and the first-turn prompt
  is identical to the hub's. Halo's `gemma4-reasoning-effort.jinja` drops the image placeholders, so it cannot serve
  image rows. vLLM reads the template from a copy on scratch (the compose file mounts `$HALO_SCRATCH`).
- **Image cost:** 640x480 frame = 266 placeholder tokens in the collator (`max_soft_tokens` 280, `pixel_values
  [1, 2520, 768]`); the processor adds 267 tokens per frame over the rendered placeholder (measured in
  `gemma-warm/link_rows.py`). Qwen: 300 (+2). Contract c3's cap (`max_prompt_images: 24`) is ~6.4k image tokens on
  Gemma, ~7.2k on Qwen.
- **Row lengths (exact, 480 smoke rows of teacher-v4-c3):** Gemma median 8,595, p95 12,356, max 12,955; Qwen3.8-27B
  8,617 / 12,258 / 12,961. The rows' `tokens_est` (chars/4 + 300 per image) is ~30 % low (median 6.5k, max 9.6k on
  the same rows).
- **LoRA on the MoE:** `gate_proj/up_proj/down_proj` in `lora_target_modules` are peeled by Halo into native grouped
  expert LoRA (`EPGemma4MoELayer`, also at ep1 on one node); `q/k/v/o_proj` stay PEFT; the vision tower's
  `Gemma4ClippableLinear` are skipped. Trainable 974.6M of 26.78B (3.64 %), 950M of it expert LoRA; adapter 1.9 GB.
- **Environmental GRPO on images: refused** by our image-observation patch at trainer construction
  (`resolve_image_row_family`: "model_type 'gemma4' has no image-row builder"), reproduced on CPU against the hub
  config. Gemma's processor returns `pixel_values [n,2520,768]`, `image_position_ids [n,2520,2]` and
  `num_soft_tokens_per_image`, no `image_grid_thw`, and its forward takes `mm_token_type_ids`. The patch's
  `TurnImages`, placeholder count, `_stack_rows`, TRL's grid-based pixel split and the per-chunk image slicing in
  `_full_logits_logps` all key on the grid, and image rounds force the full-logits scoring path where Gemma's 262k
  vocabulary needs `use_chunked_grpo_logprobs`. A `halo/trainers/**` change (sensitive paths), estimated 100-150
  lines + tests; not done. The plain config parse (`check_config.py`, pilot contract, model swapped) passes.

### GPU

| layout | result |
|---|---|
| 1x H100, LoRA r32 incl. expert LoRA | **OOM** at the loss: `ForCausalLMLoss` upcasts one 12k-token row's 262k-vocab logits to fp32 (11.9 GiB) with 66.4 GB already allocated. Halo forces Liger's fused linear CE off for the `gemma4` multimodal wrapper (agent-docs/optimization/liger-kernels.md, "Fused loss under a multimodal wrapper"), so the full logits plane is unavoidable on the image path. |
| 2x H100, ep1, ZeRO-2 (the ep1 default) | **OOM** (77 GB per rank): each rank holds the unsharded model after the forward. |
| **2x H100, ep1, ZeRO-3** (`fsdp_reshard_after_forward: true`), grad. accumulation 4 | **works** |
| same, rows of ~22k tokens (two episodes chained) | OOM at step 2 (fp32 logits 21.4 GiB) |

Smoke SFT, 2x H100 ZeRO-3, 40 steps x 8 rows (two runs on two VMs after a spot preemption):

| | run 1 | run 2 |
|---|---|---|
| loss steps 1-3 → step 40 | 1.741, 1.599, 1.689 → 0.123 | 1.741, 1.599, 1.695 → 0.123 |
| eval loss (24 held-out rows) | 0.1271 | 0.1247 |
| s/step (8 rows, ~69k tokens) | 9.05 | 9.05-9.30 (tqdm) |
| train runtime / job wall | 372 s / 442 s | 378 s / 614 s |
| peak GPU memory (nvidia-smi, per GPU) | 68.1 / 68.4 GB | 69.5 / 74.8 GB |

Merge (`merge_peft_adapters.py --streaming`, expert LoRA folded): 433 s. Halo's vLLM image (`halo:vllm-0.32.0`,
one H100, `--gpu-memory-utilization 0.90`, 32k context, 24 images per prompt, no reasoning parser) serves the merged
model in 201-211 s. Unaided eval slice, contract v3 (`signal-v3.yaml`), first 10 of the team's fixed reach rows
(seed 1602) x 4 samples on the merged smoke adapter: 40 episodes in 288 s, 0 invalid, 0 generation errors, replies
in the teacher's format and cells executing (trajectory read). Success 0/40 after 40 steps on 480 rows: a plumbing
check, not a result.

Spot VMs in europe-west2 were preempted twice in ~1.5 h (once mid-eval, once while serving the base model).

### Judged eval (`python abc-halo/run.py judged-eval`)

`judged_eval.py` had the 9B baked in, fixed (the 9B path is unchanged):
1. It passed the pilot contract (`model_name_or_path: Qwen/Qwen3.5-9B`, `model_revision: c2022…`) unchanged, and the
   episode side loads its stop-token tokenizer from those two keys (`halo/entrypoints/eval_contract.py`): a Gemma run
   would have asked the Gemma repo for the 9B's revision. Now a copy of the contract with the evaluated model's id and
   revision (`<out>/contract.yaml`); for the 9B the copy has the same keys and values (one comment line dropped).
2. The chat template and vLLM reasoning parser were Qwen's, hard-coded; now `MODEL_SERVING` (hub id → template,
   parser, extra vLLM flags) with `--chat-template` / `--reasoning-parser` overrides. A checkout-path template is
   copied to scratch for the server.
3. `--limit-mm-per-prompt.image 6` was fixed; now `--max-images` (6; contract v3 needs 24).
4. Qwen3.8-27B on one H100 needs `--max-num-seqs 256` (see below), in `MODEL_SERVING`.
5. The host side needs Python ≥ 3.11: on the VMs run it as `uv run --no-project --python 3.12 python abc-halo/run.py …`
   (README's `abc` alias), which `run.sh judged` does.

| model (seed 1, base) | episodes | invalid | success | mean reward | wall (1x H100, serving incl.) |
|---|---|---|---|---|---|
| Gemma-4-26B-A4B | 200 | 0 | 0.04 | 0.0926 | 1,079 s |
| Qwen3.8-27B | 200 | 0 | 0.085 | 0.1403 | 1,315 s |

The judges' rerun of this command needs one H100 for either model (`halo:vllm-0.32.0`, 0.90 / 0.92 of the GPU).

## Qwen3.8-27B (fallback)

- CPU: SFT config_ok, `labels_ok` with `qwen3.5-native.jinja`; dense `qwen3_5` is admitted by the image-observation
  GRPO patch (`resolve_image_row_family` ok, 300 placeholders per frame, count check matches).
- **SFT on one H100:** OOM at the default (fp32 logits of the 248k vocabulary, 11.2 GiB, 65.3 GB allocated). `qwen3_5`
  is not one of the wrappers Halo forces the fused loss off for, so one config line fixes it:
  `liger_kernel_config: {fused_linear_cross_entropy: true, cross_entropy: false}` (run.sh `CONFIG_APPEND`). 40 steps x 8
  rows: loss 0.930 → 0.086, eval loss 0.0860, **31.5 s/step**, **peak 68.9 GB**, 159.4M trainable (0.58 %).
- Merge 212 s; vLLM crash-looped first: `max_num_seqs (1024) exceeds available Mamba cache blocks (357)` at 0.92 of an
  H100 (linear-attention layers take one block per sequence). `--max-num-seqs 256` (models.sh `SERVE`,
  `MODEL_SERVING`) fixes it: served in 160-170 s.
- Eval slice (10 reach rows x 4, unaided, c3): tuned 40 episodes in 392 s, base 40 in 259 s; 0 invalid, 0 generation
  errors each; success 2/40 both (a plumbing check).
- **GRPO 2-step smoke: not run.** It needs a trainer GPU and a separate vLLM GPU (one a3-highgpu-2g). On one H100 the
  trainer would hold 51 GB of weights plus 15k-token image rows, where the 9B's image GRPO already sat at 79.5 GB
  (Q11), and GRPO's log-prob pass does not use the SFT fused loss: it would most likely need the trainer on 2 GPUs
  (FSDP2) + 1-2 for vLLM, i.e. a3-highgpu-4g. With Gemma primary and Gemma's image GRPO refused by our patch, I spent
  the budget on the Gemma warm start instead.

## Cost per optimizer step (8 rows of the smoke mix, catalogue spot, europe-west2)

| model | layout | s/step | $/h | $/step | 728 steps (9B exposure) | 1,823 steps (mix-v1) |
|---|---|---|---|---|---|---|
| Gemma-4-26B-A4B | 2x H100 ZeRO-3 | 9.05 | 6.45 | 0.016 | 1.8 h, $11.8 | 4.6 h, $29.6 |
| Qwen3.8-27B | 1x H100, fused loss | 31.5 | 3.22 | 0.028 | 6.4 h, $20.5 | 16.0 h, $51.4 |

Projections are step time x steps at the smoke rows' lengths (median 8.6k tokens); the real Gemma mix (median 4.4k,
perception rows included) ran at ~6.3-7.6 s/step (gemma-warm).

## Side by side (what works, what it needs)

| stage | Gemma-4-26B-A4B (`ft-gemma`, primary) | Qwen3.8-27B (`ft-hf`, fallback) |
|---|---|---|
| image SFT config (CPU) | works (our template, marker `<\|turn>model\n`, eos `<turn\|>`) | works (`qwen3.5-native.jinja`) |
| row rendering / label masking (CPU) | works (`labels_ok`); needs `abc-halo/templates/gemma4-image-nothink.jinja` | works |
| image tokens per 640x480 frame | 266 (+2) | 300 (+2) |
| LoRA SFT, 1x H100 | **fails** (fp32 logits OOM; fused loss forced off for the `gemma4` wrapper) | works with `liger_kernel_config: {fused_linear_cross_entropy: true, cross_entropy: false}`: 31.5 s/step, 68.9 GB |
| LoRA SFT, smallest working layout | 2x H100, ep1, ZeRO-3: 9.05 s/step (smoke rows), 68-75 GB; real mix 6.3-7.6 s/step, 74 GB | 1x H100 |
| LoRA targets | q/k/v/o (PEFT) + native expert LoRA (974.6M trainable) | q/k/v/o + MLP (159.4M) |
| merge | works, 433-497 s (streaming) | works, 212 s |
| serve (Halo vLLM, 1x H100) | works, 0.90, ~200 s | works with `--max-num-seqs 256` (Mamba cache blocks), 0.92, ~165 s |
| serve the LoRA adapter itself | **fails** (vLLM 0.32 refuses native expert LoRA; Halo's export refuses Gemma by design): serve merged | not tried (dense LoRA is the usual vLLM path) |
| unaided eval slice, contract c3 | works (0 invalid) | works (0 invalid) |
| judged eval (`run.py judged-eval`) | works on base (0.04) and merged step2678 (0.535); 17-18 min, 1x H100 | works on base (0.085); 22 min, 1x H100 |
| environmental image GRPO | **refused** by our patch (no `gemma4` image-row builder; ~100-150 lines in `halo/trainers/**` needed) | admitted (config + family check); not run (needs ≥ a3-highgpu-4g) |
| real warm start | done (`../gemma-warm/`): reach 0.046 → 0.619, full 0 → 0.051 | not run |
| cost per optimizer step (8 rows, smoke mix) | $0.016 | $0.028 |

**Final run hardware and cost (Gemma):** one epoch of the c3 mix (22.5k rows, 2,678 steps) on a3-highgpu-2g spot: 6 h
23 min, ~$41 at catalogue; evals of one adapter on 1x H100: ~85 min for the three suites (~$4.5), judged eval 17 min.
Judges' rerun: one H100, `halo:vllm-0.32.0`, the merged checkpoint.

**Pipeline changes made (all under `abc-halo/`, 9B path unchanged):** `pipeline/judged_eval.py` (contract copy with the
evaluated model's id and revision; per-model template, reasoning parser and vLLM flags; `--max-images`);
`infra/sft/inspect_labels.py` (`--model/--revision/--template/--marker/--eos`); `configs/sft-image-lora.yaml` +
`experiments/smoke27/models.sh` (one model-agnostic recipe and a per-model table); `templates/gemma4-image-nothink.jinja`;
`packages/abc-rl` `EnvConfig.end_on_success` + `abc_code`'s `end_on_success` kwarg and the episode records'
`ever_success`/`done_called` fields (deployment mode, default unchanged); `baseline-sample/rollouts/rollouts.py` (those
fields). Nothing under `halo/**` changed.
