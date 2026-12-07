# Target layout of `abc-halo/`

## What a reader must be able to do

| Job | Who | Needs | One home |
|---|---|---|---|
| Understand | judge, newcomer | what the model does, the recipe, the results, the limits | the writeup (HF Space) + one README; lessons in learnings |
| Regenerate the data | judge, newcomer | the generator code, its inputs, one command per stage | `dataset/` (code); rows and inputs on the HF Hub |
| Retrain | top-5 judges | Halo config, seed, command, our patch | `train/` + `configs/` + `templates/`; launch shapes in `infra/sky/` |
| Evaluate | judges (30-min rerun, 3 seeds, base and tuned) | one command, fresh items, contamination check, general check | `evaluation/` behind `run.py judged-eval` |
| Serve | the judged eval | merged weights served by Halo's vLLM image with our template | inside `evaluation/judged_eval.py` (nothing else) |
| Try the demo | anyone | a page that runs episodes | outside: its own HF Space repo |

Everything below follows from that table: a folder exists only if one of those jobs needs it, and a job has one
folder. The three packages are the library all jobs share.

## Proposed tree

```
abc-halo/
├── README.md            one page: what it is, the five commands, link to results and writeup (see "Markdown")
├── run.py               the only entry point: setup | smoke | data | sft | grpo | eval | judged-eval | report
├── pyproject.toml  uv.lock  .python-version  .gitignore
├── packages/            the library: abc-harness, abc-rl (without traj2code/), abc-halo-env
├── configs/             every YAML a stage reads, flat: contracts (signal-v2-frozen, signal-v3, signal-v3-cap20),
│                        recipes (sft-image-lora, grpo-gemma4-rl), smoke configs
├── templates/           gemma4-image-nothink.jinja (trainer, server, token counts and teacher share it)
├── dataset/             regenerate the training data (code only)
│   ├── make_dataset.py  make_reset_states.py  make_teacher_dataset.py  contamination.py
│   ├── rows/            select_rows, split_rows, mix_rows, relocate_rows, link_rows, count_tokens,
│   │                    inspect_labels, verify_mix
│   ├── teacher/         one script per teacher stage of the final mix
│   ├── recipes/         one script per published mix: w1.sh, or v6e.sh
│   └── curate/          (v6e only) stage-2b selection and audits
├── train/               retrain: sft.sh, grpo.sh, train_abc_grpo.py, models.sh, train_config.py, variance.py, curves.py
├── evaluation/          judged_eval.py, sharded.py, gl_debs.json, eval_abc.py, rollouts.py, suites.sh,
│   │                    fixed-rows.sha256, results/ (the final adapter's per-seed judged.json, small)
│   ├── analysis/        the paired-table code (one module after tier B)
│   └── general_check/   400 fixed items, scored by code
├── pipeline/            run.py's internals: stages, records, report, profiles, fetch_abc, stub server,
│                        check_config, check_sft_config, check_repo_limits
├── infra/               install_runtime.sh; sky/: one SkyPilot task per machine shape + host/container/serve scripts
└── tests/               runner, env, eval, dataset and contract tests; fixtures/
```

Gone from the tree: `baseline-sample/`, `experiments/`, `scripts/`, `benchmarks/`, `general_check/` (moved),
`space/` (outside), top-level `train_abc_grpo.py` and `eval_abc.py` (moved), and the ABC-recordings-to-code
conversion (`abc_rl/traj2code/`, `make_traj_dataset.py`, their tests and study; user decision, Dec 7). Size: the
KEEP+MOVE set is 2.76 MB (315 files, this folder included) of the 72.76 MB tracked at `a68bc1d8`; the largest kept file is `uv.lock` (173 KB); the only data files kept
are `general_check/items.jsonl.xz` (49 KB) and the test fixture `heldout56.jsonl` (32 KB). Per-path verdicts:
[INVENTORY.md](INVENTORY.md).

## Each folder: responsibility, imports, entry point

| Folder | Single responsibility | May import | Entry point |
|---|---|---|---|
| `packages/abc-harness` | the model-facing SDK, sandbox, SDK profiles | stdlib, numpy | library |
| `packages/abc-rl` | episode env, ABC backend, tasks, teacher, resets, rungs | abc-harness, mujoco, ABC | library; `abc-rl` CLI for single episodes |
| `packages/abc-halo-env` | the Halo environment `abc_code` | abc-rl, abc-harness, `halo` | registered by import |
| `configs/`, `templates/` | data the stages read | nothing | none |
| `dataset/` | produce rows, items and their checks | packages, `configs/`, `templates/`, Halo's tokenizer path | `run.py data --recipe <w1\|v6e>` (and `run.py data` for task rows) |
| `train/` | turn rows into an adapter and a merged checkpoint | `halo` (subprocess), packages, `configs/`, `dataset/rows/` tools | `run.py sft`, `run.py grpo` |
| `evaluation/` | score a model; serve it for that | packages, `pipeline.fetch_abc`, `dataset/make_dataset.py` (items) | `run.py judged-eval`, `run.py eval` |
| `pipeline/` | stage wiring, records, reports, environment setup | everything above, only by subprocess or stage call | `run.py` |
| `infra/` | create machines and containers | nothing in Python | `sky launch infra/sky/<shape>.sky.yaml` |
| `tests/` | prove the above | everything | `uv run pytest`, Halo-env tests in the image |

`dataset/` must not import `evaluation/`: both use `dataset/make_dataset.py`, which owns the split seed ranges,
so the contamination check (`dataset/contamination.py`) and the eval items read one definition.

## What lives outside the repository, and why

| Artifact | Where | Why |
|---|---|---|
| Training rows, images, per-stage `episodes.jsonl`, student `starts.jsonl` and states | HF datasets, one per published mix (w1 or v6e) with its card | 4-30 GB per stage; the rules require the full dataset on HF; the starts make the student stages rerunnable without the 9B student adapter |
| Stage reports (`STAGE-2B.md` for v6e) | the dataset card | they describe the rows, so they travel with them |
| Adapters, optimizer checkpoints | HF model repo (adapter) | checkpoints are 1.9 GB (adapter) + 3.6 GB (optimizer) each |
| Merged weights (~52 GB) | HF model repo | vLLM cannot serve our expert LoRA; the judged eval serves the merged checkpoint |
| Raw study records (probe answers, base rollouts, signal variants, depth) | dropped; optional HF archive dataset if the lead wants the evidence public | 66 MB in git today; the lessons keep the numbers |
| Agent trajectories (session files) | HF archive, linked from the manifest | required for tracks that judge agent use; over 10 MB; secret scan first |
| Demo Space (`space/`) | its own HF Space repo, built from the public fork by its `build.py` | deployment only; nothing in the recipe or eval imports it |
| Modal serving app, real-robot client | their own repositories | deployment only; the robot client is not in this tree |
| The Board and the ledger | the team's outer workspace (`docs/`) | coordination history; condensed into `learnings/` |

**SkyPilot specs stay inside, as infra, kept thin.** The retraining recipe's honest command is "this config on
this machine shape"; the task files hold no secret, are a few KB, and are the only record of the GPU layout
(4x H100, ZeRO-3, `max_length` 24,576). One file per machine shape (`cpu`, `gpu`, `judged-eval`,
`sft-gemma`, `grpo-gemma`), not one per experiment; the per-experiment copies go.

**Serving.** The judged eval needs a served model, so exactly one serving path stays inside:
`evaluation/judged_eval.py` starts Halo's vLLM image (`docker-compose.vllm.yml`) with the merged checkpoint and
our template, and stops it. `infra/sky/serve_halo.sh` and `serve_vllm.sh` stay only because the smoke-gpu profile
and the teacher's student stage start a server on a VM. Everything else that serves a model (Modal, the Space's
live mode, the robot client) is deployment and leaves.

## The packages, the old folders and the top-level scripts

- `abc-harness`, `abc-rl`, `abc-halo-env`: kept, minus `abc_rl/traj2code/` and its test (nothing else imports
  it; see INVENTORY.md, "The ABC-recordings-to-code conversion"). They are the reusable part, imported by every job.
  A dead-module sweep inside `abc-rl` (e.g. the provider `adapters/` and the file bridge) is a later change with
  its own tests, not part of the move.
- `baseline-sample/`: condensed and dropped. Kept pieces move: `rollouts/rollouts.py` → `evaluation/`, the two
  contracts → `configs/`, `warmstart/{split,select}_rows.py` → `dataset/rows/`, `warmstart/run.sh`'s `data` target →
  `evaluation/suites.sh`, `warmstart/analyze.py` → `evaluation/analysis/`, `bigbase/rows.sha256` → `evaluation/`.
- `experiments/`: condensed into `results.md` and dropped. The recipe's code moves: `gemma-warm/run.sh` → `train/sft.sh`,
  `gemma-rl/run.sh` → `train/grpo.sh`, `smoke27/models.sh` → `train/models.sh`, the analysis chain → `evaluation/analysis/`,
  `frontier/astra/v6c/` code → `dataset/curate/` (v6e only).
- `pipeline/`: stays as `run.py`'s package; the judged eval and its helpers move to `evaluation/`.
- `infra/`: `sky/` stays; `sft/` splits into `dataset/teacher/`, `dataset/rows/` and `pipeline/`; `modal/` goes.
- `scripts/`: generators → `dataset/`, checks → `pipeline/`, `install_runtime.sh` → `infra/`, the rest goes.
- `space/`: outside. `benchmarks/`: `bench_sim.py` and `equivalence.py` move next to the test that imports them
  (`packages/abc-rl/tests/`), the results go. `templates/`: stays. `tests/`: stays, plus `fixtures/`.
- `run.py`: stays, the only top-level script. `train_abc_grpo.py` → `train/`, `eval_abc.py` → `evaluation/`.

## Depends on the final adapter

| Piece | w1-2678 | v6e |
|---|---|---|
| `dataset/teacher/` | teacher_v4.sh, render_c3.sh, teacher_v5.sh | teacher_v5.sh, teacher_v6.sh (its replay stage made `teacher-v6b-v5/traj` from teacher-v5's own episodes), build_v6b.sh (without the `v6-traj` source), teacher_v7.sh, build_v7.sh, and from `a68bc1d8`: teacher_v7_repro.sh, teacher_v7w2.sh, pinned_code.sh, compare_records.py, which regenerate v7, v7w and v7w2 on the code of the commits that published them (57d0ad21, 6518d906, 8093accc) |
| `dataset/recipes/` | w1.sh (= `gemma-warm/build.sh`), uses `select_rows.py` | v6e.sh (v6c mix → executed base → stage 2b) |
| `dataset/curate/` | absent | the stage-2b code from `frontier/astra/v6c/` |
| `configs/signal-v2-frozen.yaml` | needed (teacher-v4 generation) | smoke profiles only |
| `infra/sky/sft-gemma.sky.yaml` | from `gemma-warm.sky.yaml` (2x H100, `max_length` 16,384) | from `gemma-v6e.sky.yaml` (4x H100, 24,576) |
| GRPO pieces (`train/grpo.sh`, `variance.py`, `curves.py`, `train_config.py`, `grpo-gemma*.sky.yaml`, `configs/grpo-gemma4-rl.yaml`) | only if a GRPO stage is in the final recipe, from either start | same |

## Markdown

Halo's `CLAUDE.md` permits `.md` only in `agent-docs/`, `human-docs/`, `skills/`, root GitHub files and
`competition/`; `AGENTS.md` does not exempt a participant's folder. Options for the submission branch, for the
lead to choose:

1. **`competition/`** for `learnings/` and the project README (`competition/abc-halo/…`): inside the rule's
   literal exception ("the files in `competition/`"); `SUBMISSION.md` stays the one-page description.
2. Keep `abc-halo/README.md` and `abc-halo/learnings/` and accept the deviation, as the 52 existing `.md` files do.
3. Move the lessons into the writeup on the HF Space and keep no `.md` under `abc-halo/`.

A `human-docs/` page is a poor fit: those pages follow a present-state style charter that forbids exactly the
history lessons record. `packages/abc-harness/README.md` is read by `tests/test_readme.py`; whichever option is
chosen, that test moves with it.
