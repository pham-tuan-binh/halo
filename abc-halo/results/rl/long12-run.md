# long12: the RL run that produced the final model (`checkpoint-70`)

Image GRPO on Gemma-4-26B-A4B, starting from the SFT adapter `one-3980`. Config `abc-halo/configs/grpo-gemma4-rl-cap12.yaml`
(cap 12, 96 episodes a step, LoRA r64/a128 on the language model's q/k/v/o, lr 3e-6 cosine over 90 steps with 10 warmup).
Layout: 8x H100 spot (`gemma-rl-8x.sky.yaml`), 6 trainer ranks (ZeRO-3) and 2 vLLM rollout servers. Images: Halo 1.3.0
(`halo:hopper-1.3.0`, `halo:vllm-0.32.0`), with the image-row patch in `halo/trainers/grpo/environmental/` (d532579d).

## Recipe: one command

From the checkout root, with SkyPilot on GCP and the SFT adapter `one-3980` in a bucket of yours as
`<SFT bucket>/checkpoint-3980`:

```bash
sky jobs launch -n abc-ggrpo-long12 abc-halo/experiments/gemma-rl/gemma-rl-8x.sky.yaml -y -d \
  --env STEP="pipeline long12" --env SFT_BUCKET=<SFT bucket> --env START=one-3980 \
  --env START_CKPT=/home/gcpuser/scratch/sftckpt/checkpoint-3980 \
  --env CONFIG=abc-halo/configs/grpo-gemma4-rl-cap12.yaml \
  --env POOL_TAG=-c12 --env POOL_MIX="reach=0.2,reach_above=0.2,touch=0.15,grasp_lift=0.2,carry_to=0.1,full=0.15" \
  --env MIX_CELLS=@abc-halo/experiments/gemma-rl/results/long12-cells.txt --env MIX_ROWS=1080 --env VAR_PER_CELL=4 \
  --env STEPS=90 --env ROW_CAPS=15500 --env STOP_AT=70 --env TRAIN_ARGS="--save_steps=5 --rollout_actor_budget=96"
```

- `run.sh pipeline` merges the start (base Gemma at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` + the `one-3980` adapter), builds
  the pool, mixes the train rows, and trains to `STOP_AT`. A managed spot job resumes from the newest checkpoint after a preemption.
- `STEPS=90` is the cosine horizon. `STOP_AT=70` ends training once `checkpoint-70` is in the bucket.
- `MIX_CELLS=@...` gives the mix weights long12 trained on. They came from a variance probe of `one-3980` at T 1.0
  (job 12: 4 rows a task, 8 samples, deployment mode, `MIX_RUNG_SHARES=reach=0.2,reach_above=0.2`), which a rerun cannot
  reproduce sample for sample. With `MIX_CELLS=auto` and `MIX_RUNG_SHARES` the pipeline measures its own.
- The bucket the job mounts (`abc-ggrpo-ckpt-0` in the task file) holds the run's state; point it at a bucket of yours.

## What actually ran (deviations from the recipe)

| managed job | launched (UTC, Dec 9) | tree | trained | row cap | stop / save | outcome |
|---|---|---|---|---|---|---|
| 16 | 05:48 | 0935baeb | steps 1–5 (from scratch) | **18,000** (`ROW_CAPS="18000 15500"`; 18k held to step 5) | `STOP_AT` unset (90), saves every 5 | preempted; cancelled 10:50 after `checkpoint-5` |
| 19 | 11:25 | 0cfd7ea2 | steps 6–11 (from `checkpoint-5`) | 15,500 (`ROW_CAPS=15500`) | `STOP_AT=70`, saves every 5 | preempted after `checkpoint-10`; cancelled |
| 22 | 15:33 | 62abf8b2 | steps 11–70 (from `checkpoint-10`) | 15,500 (`ROW_CAPS=15500`) | `STOP_AT=70`; `--save_steps=2` was passed but HF kept the checkpoint's 5 | 5 recoveries; ended at `checkpoint-70`, Dec 10 13:32 |

All three: the envs of the recipe above except `MIX_CELLS` (`auto`: the cells were measured by job 12 and restored from
the bucket, `state/cells-long12.txt`, identical to `results/long12-cells.txt`) and `MIX_RUNG_SHARES=reach=0.2,reach_above=0.2`.

- **Steps 1–5 ran with the 18k row cap, steps 6–70 with 15.5k.** 26k (job 14) and 18k (job 16's first attempt, at step 3)
  ran out of memory; 15.5k held at 61–68 GB per rank (nvidia-smi). To repeat the run as it ran, launch once with
  `ROW_CAPS=18000 STOP_AT=5`, then again (same run name, same bucket) with `ROW_CAPS=15500 STOP_AT=70`.
- **The run was planned to stop at step 60 and ran to 70.** The stop at 60 was a watcher on the VM, which recoveries
  replaced; the job's own `STOP_AT=70` ended it.
- Step 11 was trained twice: job 19 finished it after `checkpoint-10` and was preempted before the next save. Job 22
  trained it again from `checkpoint-10` on the same rows; only job 22's step 11 is in the model.
- Every recovery resumed exactly (adapter, optimizer, scheduler, data position, RNG state, the submitted-but-untrained
  rounds). The first step after each resume regenerated its rounds before training, so it ran ≈ 1,200–1,400 s against
  ≈ 830 s.

## Data and seeds

| what | value | where it comes from |
|---|---|---|
| train pool | 2,400 rows, sha256 `c552d94745fee0eb93950c9d1cd5453a94a81ddd0cad62e1b57972a822e2506d` | `make_dataset.py --splits train --generator-seed 1641 --train-rows 2400 --rung-mix $POOL_MIX --sdk-profile-mix minimal_v2_unaided=1.0 --screen` (run.sh `rows`; seed 1641 screened first try) |
| scene of an episode | each row's `seed` and `perturbation: mild` | the pool row; the env resets with `env.reset(task, seed)` |
| probe rows left out of training | 4 a task | `variance.py probe --per-cell 4`, `random.Random(0)` |
| train rows | 1,076 rows (`--n 1080`) | `variance.py mix --cells <long12-cells.txt> --seed 0`, `random.Random(0)` |
| trainer seed | **42** | not set in the config at the time, so HF's `TrainingArguments` default applied. Now written in the config (`seed: 42`). It seeds TRL's `RepeatSampler` (row order) and torch / numpy / random on every rank. |
| rollout sampling | T 1.0, top_p 1.0, no per-request seed | vLLM rollout servers |

**What a rerun cannot reproduce:**
- The rollouts. Sampling at T 1.0 through two asynchronous vLLM servers with no per-request seed, and the order in which episodes finish, change every rollout and so every gradient.
- The preemption points, and what they changed: the cold steps, and step 11 trained twice before job 22's version.
- The variance probe, if `MIX_CELLS=auto` (avoided by passing the recorded cells).

Pool, probe, mix and data order are deterministic given the seeds above. That is read from the code; I did not re-run
it to compare hashes.

## Final model weights from public pieces

The step-70 adapter was trained on top of the merged SFT model, so it is merged second:

1. **Base:** `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
2. **SFT merge:** `python scripts/after_training/merge_peft_adapters.py --streaming --adapter_dir <one-3980 adapter> --output_dir <M1> --base_revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
   - The `one-3980` adapter's `adapter_config.json` names the base and revision.
   - Then save the base's processor into `<M1>`: `AutoProcessor.from_pretrained("google/gemma-4-26B-A4B-it", revision="4d7ae49…").save_pretrained("<M1>")`. This is what `run.sh start` does.
3. **RL merge:** the step-70 adapter (`long12/checkpoint-70`, LoRA r64/a128 on q/k/v/o) names its base as the local path `/home/gcpuser/scratch/merged/one-3980`.
   - Set `base_model_name_or_path` in a copy of its `adapter_config.json` to `<M1>`, or put `<M1>` at that path.
   - Then run `python scripts/after_training/merge_peft_adapters.py --streaming --adapter_dir <step-70 adapter> --output_dir <final>` (`--base_revision` is ignored for a local base).
4. **Serve** `<final>` with the chat template `abc-halo/templates/gemma4-image-nothink.jinja` (reasoning off), as `abc-halo/experiments/serve/README.md` describes.

The bucket's `merged/one-3980` holds 2 of its 11 shards (an upload that never finished) and must not be used as `<M1>`.
