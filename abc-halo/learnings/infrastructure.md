# Infrastructure

## Spot preemptions and checkpoint cadence

- **Happened:** v6c was preempted twice (around steps 870 and 1,550) and resumed from checkpoints 750 and 1500
  in the bucket; about 120 steps were lost the first time (Board `[smoke27] v6c: spot preemption`, `second spot
  preemption`). The RL control saw 6 preemptions in one day in europe-west2-b before its first checkpoint (Board
  `[gemma-grpo] RL control: spot H100 keeps getting preempted`). grpo-pilot's 8x node was lost after about 1.4 h
  (≈ $37, ledger Q16 follow-up).
- **Rule:** SFT saves adapter + optimizer every 250 steps, RL every 10 steps, to a persistent bucket in the VM's
  region; the stage resumes from the newest checkpoint in the bucket by itself; long runs are SkyPilot managed
  jobs.
- **Detail:** copying a checkpoint by renaming a `.part` directory on an rclone mount left `optimizer_meta.pt`
  behind in every copy. Copy in place and write `trainer_state.json` last; Halo treats a step directory without
  it as incomplete (`experiments/gemma-warm/README.md`).

## Autostop counts jobs, not ssh sessions

- **Happened:** `abc-warm` was torn down by its own autostop with the adapters on it: the eval chain ran over ssh
  (`nohup`), so SkyPilot counted the VM idle 20 minutes after the training job ended. 2 h 28 min of VM time
  (≈ $8) lost, nothing reported from it (Board `[warmstart] abc-warm was torn down by its own autostop`).
- **Rule:** run long work as `sky launch` / `sky exec` jobs; copy outputs off the VM every few minutes while a
  job runs (`pull.sh` loops); `-i 20 --down` on every launch.

## Cross-region egress

- **Happened:** 90-100 GB of stage uploads from an asia-east2 VM to a us-central1 bucket, an estimated $8-12 at
  list rates (Board `[teacher] v7mix uploaded`).
- **Rule:** pin a VM to its bucket's region; upload rows and records, not episode traces.

## Arrow's 2 GB limit in Halo's VLM dataset map

- **Happened:** `datasets.map` re-encodes each row's images as PNG when a worker finalises its shard; one
  shard's array must stay under 2 GB. Image-heavy rows that sit together overflow it: `ArrowInvalid: offset
  overflow while concatenating arrays`. The 9B on the teacher-v5 mix failed at 19, 48 and 96 workers (Board
  `[warmstart] 9B on the teacher-v5 mix`); v6e failed at 97 % of rows at 64 and 208 workers (Board `[smoke27] v6e
  Arrow overflow`). The second v6e attempt also silently reused the first attempt's unshuffled split, because
  prep skips a split that exists.
- **Rule:** shuffle each split's rows (seeded, after membership is fixed: `split_rows.py --shuffle`,
  `SHUFFLE=1`); delete a stale prep output before a rerun. The `competition` tip's Dec 5 entry says image maps now
  store each image as its source file; whether that removes the overflow is untested.

## Containers that exist are not containers that are ready

- **Reported:** half-created containers, in the lead's cleanup brief (no Board post records the incident).
  `infra/sky/halo_container.sh` creates the `abc-halo` container and then installs our runtime into it in a
  second step, so a failure in between leaves a container with the right name and no runtime.
- **Rule:** re-run `halo_container.sh` (it removes the old container first) and check its last line
  (`runtime_ok ... renders=True`) before using the container.

## Bash traps

- **`GROUPS` is a bash built-in:** a knob named `GROUPS` is silently ignored and `$GROUPS` expands to the user's
  gid, so the 8x smoke ran with 1,002 groups a step and ended at step 0 (Board `[gemma-grpo] 8x smoke caught a
  launch bug`). Rule: prefix script knobs (`STEP_GROUPS`) and print the resolved config before launch.
- **SIGPIPE, exit 141:** every gemma-warm stage ended with exit 141 after its outputs and `record.jsonl` (rc 0)
  were written, so SkyPilot showed FAILED (`experiments/gemma-warm/README.md`); the RL dry run ended the same way
  (Board, `final dry run PASSED`). Rule: log to the file first and to stdout best-effort with SIGPIPE ignored;
  judge a stage by its record, not by the job status alone.
- **An empty glob under `pipefail`** killed a training stage; an orphaned `nvidia-smi` sampler kept a job alive
  (`experiments/gemma-warm/README.md`).

## Gemma memory and `max_length`

- **Happened:** Halo turns the fused loss off for the `gemma4` multimodal wrapper, so each rank holds a row's
  full 262k-vocabulary logits in bf16 and fp32 (about 1.5 MB per token). Measured (`experiments/gemma-v6/README.md`):
  4x H100 at 32,768 tokens OOM, 28,672 OOM by 0.7 GB, **24,576 fits (77.0-77.6 GB)**; 2x H100 at 24,576 OOM,
  20,480 runs at 80.9 GB with no margin. w1 at 16,384 on 2x H100 peaked at 74.1 GB
  (`experiments/gemma-warm/README.md`). ZeRO-3 shards weights and optimizer state, not the logits, so more GPUs
  never reach 32k.
- **Rule:** `stress` the 16 longest rows on the target layout first; filter rows by exact token count; report
  what the filter drops (v6 dropped 279 rows, all 12-20-turn episodes). Fitting 32k needs the fused head loss
  through the wrapper, a `halo/**` change nobody made.

## Serve merged weights

- **Happened:** vLLM 0.32 refuses Halo's native expert LoRA (`...experts.down_proj.lora_A is unsupported LoRA
  weight`), and `export_engine_adapter.py` refuses Gemma by design; the merged checkpoint (about 52 GB) is the
  supported path (`experiments/gemma-warm/README.md`). Merging took 7-8 min there and about 13 min in the v6c
  judged runs (`experiments/gemma-v6c/README.md`). vLLM data parallelism over 2 GPUs crash-looped for Gemma
  (`NCCL error: invalid usage`), so evals serve on one GPU.
- **Rule:** publish the merged checkpoint for the judged eval; serve one model per GPU; an attention-only LoRA
  would be servable as an adapter if that ever matters more than expert capacity.

## The judged eval's default contract was the old one

- **Happened:** until Dec 7 `evaluation/judged_eval.py` defaulted to the GRPO pilot's contract
  (`configs/grpo-pilot-9b-reach.yaml`: 7 turns, turn count shown, images of 2 turns, at most 6 images), not
  contract v3; every judged number before then (0.545 / 0.545 / 0.490) was on it (Board `[smoke27] v6c TRAINING
  DONE`). The default is now `configs/signal-v3-cap20.yaml`, pinned by `tests/test_judged_eval_contract.py`.
- **Rule:** every reported number names its contract; defaults that decide a result are pinned by a test.

## Smaller traps worth knowing

- GCP's DLVM image exports `NCCL_NET=gIB`; `sudo -E` carried it into the server container and the weight-sync
  group failed (`NCCL error: invalid usage`). Serve with `NCCL_NET=Socket` (`experiments/gemma-grpo/README.md`).
- Qwen3.5-family models on one H100 need `--max-num-seqs 128` (Mamba cache), and `sky cancel` leaves `docker
  exec` rollouts running in the container (Board `[bigbase] FINAL`).
- `make_reset_states.py --processes 8` hangs after 32 scenes (a CPython 3.12 process-pool issue);
  `bottle_placement` scenes peak at 5.6 GB; run one simulator at a time on a small host (`abc-halo/README.md`).
- Per-item judged result files were deleted to save disk, so v6's first judged run could not be paired with
  w1's (`experiments/gemma-v6/README.md`). Keep per-item files; they are small.
- Software rendering spends most of a frame on shadows. One 640x480 top-camera frame of `inhand` seed 0 on Mesa
  llvmpipe took 717.6 ms with one thread and 182.6 ms with shadows off; with four threads, 286.7 ms and 70.6 ms
  (`benchmarks/results/llvmpipe.txt`, in history up to 2b72af7c). CPU hosts render with `ABC_RL_PROFILE=render_lite`.
- The first Halo GPU runs of Dec 3 (9B text and image GRPO smokes, the first Gemma runs) left per-run
  `summary.txt`, `metrics.json` and `exit.txt` under `experiments/halo-gpu-2026-12-03/`, in history up to 2b72af7c.
  Their lessons are the ones above and in [rl.md](rl.md); nothing reported reads those files.
