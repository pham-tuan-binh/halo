# abc-halo

Our Halo Competition entry, track `ft-gemma`. The model is `google/gemma-4-26B-A4B-it` with LoRA adapters. It
controls a two-arm robot in ABC-Sim by writing short Python cells: it looks at the camera image, writes a plan and
one cell, reads what the cell printed and the next image, and goes on until it calls `done()`.

Training has three stages, each one command. The numbers they produced are in `results/`; what we tried and
dropped on the way is in [learnings/](learnings/README.md).

## Setup

```bash
python abc-halo/run.py setup --assets --halo-cpu   # uv workspace, CPU Halo venv, ABC-Sim and its assets
python abc-halo/run.py smoke                       # the chain in miniature on CPU, about 2 minutes
cd abc-halo && uv run pytest                       # the tests
```

The stages run as SkyPilot managed spot jobs on GCP H100s from the checkout root. Each task file holds the
settings of the run we report, with our buckets; a rerun elsewhere sets its own bucket names there.

## The recipe

**Data.** One scripted teacher plays seeded episodes and writes only what the images and the robot state show.
One config, one command ([dataset/README.md](dataset/README.md)); published as `binhpham/abc-code-as-policy`.

```bash
bash abc-halo/dataset/generate.sh abc-halo/dataset/teacher.yaml OUT
```

**Stage 1, SFT**, run `one`: LoRA r32 from base, lr 1e-4, one epoch of 3,980 steps, seed 0, 4x H100. The job
trains, merges, and runs its evals. Checkpoints: `gs://abc-one-ckpt-0`.

```bash
sky jobs launch -n abc-one abc-halo/train/sft.sky.yaml -y -d
```

**Stage 2, RL** (run `long12`): environmental GRPO from the merged SFT model, turn cap 12, 96 episodes a step,
stopped at step 70, 8x H100 (`configs/grpo-gemma4-rl-cap12.yaml`). Checkpoints: `gs://abc-ggrpo-ckpt-0`. What ran
job by job, and what a rerun cannot repeat: [results/rl/long12-run.md](results/rl/long12-run.md).

```bash
sky jobs launch -n abc-ggrpo-long12 abc-halo/train/rl.sky.yaml -y -d
```

**Stage 3, self-training**, run `selfwin`, gives the final model: the RL model plays new scenes in deployment mode, its
wins are mixed with teacher rows, and a short SFT of 1,486 steps at lr 5e-5 trains from the RL model. Checkpoint:
`gs://abc-selfwin-ckpt-0/checkpoint-1486`.

```bash
bash abc-halo/train/selfwin.sh
```

## Evaluation

**Judged eval**, the manifest's command: one model on the fixed eval set and on fresh items drawn from `--seed`,
under the cap-20 contract (`configs/signal-v3-cap20.yaml`). It serves the model with Halo's vLLM image and needs
one GPU.

```bash
python abc-halo/run.py judged-eval --model google/gemma-4-26B-A4B-it --adapter <adapter> --seed 1
```

Three seeds for one model, and the paired report between two models:

```bash
sky jobs launch -n judged3 abc-halo/evaluation/judged3.sky.yaml -y -d --env TAG=<name> --env ADAPTER=<gs:// adapter>
python3 abc-halo/evaluation/judged3_report.py <name-a>=<dir> <name-b>=<dir>
```

**Fixed-rows eval**: 174 fixed rows in three suites, 8 samples a row. The rows are rebuilt from their generator
seeds and checked against pinned hashes; this part needs no GPU and none of our buckets.

```bash
bash abc-halo/evaluation/fixed_rows.sh DIR --local
```

**General check**: 400 fixed text items scored by code, base against tuned
([evaluation/general_check/README.md](evaluation/general_check/README.md)).

```bash
python3 abc-halo/evaluation/general_check/run.py run --base-url http://127.0.0.1:8000/v1 --model <served id> --out <dir>
```

## Results

| Stage | Records |
|---|---|
| SFT | `results/sft/` |
| RL | `results/rl/` |
| Self-training | `results/selfwin/` |
| Judged eval, per seed and paired | `results/judged/` |
| General check | `results/general/` |

One page with every condition through RL step 70, its interval and source:
[learnings/results-final.md](learnings/results-final.md). The self-training result:
[results/selfwin/phase3-eval.md](results/selfwin/phase3-eval.md).

## Where things are

`dataset/` the generator, `train/` the three stages, `evaluation/` the evals, `pipeline/` what `run.py` runs,
`infra/sky/` host and container setup, `configs/` the recipes and rollout contracts, `packages/` the SDK the model
writes against, the simulator wrapper and the Halo environment, `serve/` serving the model. The full table and the
repository's history: [learnings/repository.md](learnings/repository.md).
