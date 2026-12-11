# Repository layout and history

## Layout of `abc-halo/`

| Path | Holds |
|---|---|
| `run.py` | The one entry point: `setup`, `smoke`, the smoke stages, `judged-eval` |
| `dataset/` | The training set from one config: `generate.sh` with `teacher.yaml`; `scripts/` are the generators it calls; `publish/` builds the Hub dataset |
| `train/` | The three stages. `sft.sh` + `sft.sky.yaml` (stage 1), `rl.sh` + `rl.sky.yaml` (stage 2), `selfwin.sh` + `selfwin/` (stage 3). `sft_steps.sh` and `models.sh` are the SFT steps stages 1 and 3 share |
| `evaluation/` | `judged_eval.py` (behind `run.py judged-eval`), `judged3.sh` (several seeds), `judged3_report.py` (paired report), `fixed_rows.sh` and `rollouts.py` (fixed-rows eval), `analysis/` (its tables), `general_check/` |
| `pipeline/` | What `run.py` runs: the smoke stages, run records, the stub model server, the config and repository-limit checks |
| `infra/sky/` | Host and container setup for every SkyPilot task, and the CPU and judged-eval tasks |
| `configs/` | The SFT recipe, the RL config, and the rollout contracts (training, judged cap 20, deployment, reasoning on) |
| `templates/` | The Gemma chat template trained and served |
| `packages/` | `abc-harness` (the model's SDK and sandbox), `abc-rl` (tasks, simulator backends, teacher), `abc-halo-env` (the Halo environment) |
| `serve/` | Serving the final model |
| `results/` | Small result records by stage: `sft/`, `rl/`, `selfwin/`, `judged/`, `general/` |
| `learnings/` | This folder; `records/` holds three small provenance records the writeup cites |
| `tests/` | Tests of the pipeline and the Halo environment; each package has its own |

Run outputs, datasets and virtual environments are never in the repository (`abc-halo/runs/`, `abc-halo/data/`,
`.venv*` are git-ignored). The web demo that lived in `abc-halo/space/` is kept outside the repository.

## What left the tip on Dec 11-12, and where its lesson is

The code below is in history up to commit 2b72af7c on the `restructure` line.

| Removed | Lesson |
|---|---|
| `baseline-sample/` (base-model probes, signal, depth, resets, reasoning, percept, warm-start studies) | [base-model.md](base-model.md), [harness-contract.md](harness-contract.md), [teacher-data.md](teacher-data.md) |
| `experiments/grpo-pilot`, `gemma-grpo`, the control runs of `gemma-rl` | [rl.md](rl.md) |
| `experiments/gemma-warm`, `gemma-v6` to `gemma-v6e`, `frontier`, `infra/sft/` (the teacher version chain) | [teacher-data.md](teacher-data.md), [results.md](results.md) |
| `traj2code` and `make_traj_dataset.py` (recordings to code) | [teacher-data.md](teacher-data.md) |
| `experiments/smoke27`, `halo-gpu-2026-12-03`, `infra/modal/`, `benchmarks/` | [infrastructure.md](infrastructure.md), [base-model.md](base-model.md) |
| 9B, Qwen and pilot configs, the `full` and `smoke-gpu` profiles | [base-model.md](base-model.md), [rl.md](rl.md) |
| `space/` | none; a copy is kept outside the repository |

Kept and moved: `experiments/one` became stage 1, `experiments/gemma-rl` stage 2, `experiments/selfwin` stage 3,
and their result summaries moved to `results/`.

## The fixed eval rows

The three fixed-row files (reach seed 1602, touch and grasp_lift seed 1603, full tasks seed 1604) are not in the
repository. `evaluation/fixed_rows.sh` regenerates them and checks them against `evaluation/fixed-rows.sha256`.
On Dec 11 the `--local` mode, on a CPU workstation with the pinned ABC checkout, produced all three files with
the pinned hashes.

## The history rewrite as run (Dec 10 UTC)

Raw study records made the history too large for the competition's limit. They were stripped from every commit of
`work` with git filter-repo; the paths are in [history-strip-paths.txt](history-strip-paths.txt). The organisers
had agreed to a rewrite that keeps the commit sequence.

It ran on `work` at e7e1f52f (409 commits since `base_commit`), before any restructure, so the stripped records
also left the tip. Checks: base an ancestor, 409 commits, author, committer and dates identical, 0 per-commit tree
mismatches outside the stripped paths, messages equal up to abbreviated hashes. History since `base_commit`:
100,893,277 bytes before, 21,073,396 after. One commit on top translated the commit ids quoted in files under
`abc-halo/` and `competition/` to the new ids. The backup bundle and the old-to-new commit map are kept outside
the repository.

One consequence showed a day later: the fixed-rows builder still read a stripped file and an eval job failed on
it ([selfwin.md](selfwin.md), lesson 3).

**Rule for the next rewrite (user decision, Dec 12):** strip record files only. All code keeps its history.
