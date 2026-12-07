# Inventory of `abc-halo/`

Every tracked path under `abc-halo/` on `work` (snapshot at `a68bc1d8`, 832 files, 72.76 MB), at directory
granularity one level below each rule, file granularity where a directory is mixed. The machine-readable copy is
[inventory.tsv](inventory.tsv); both are generated from one rule list, so they agree. Sizes are working-tree bytes.

Verdicts: **KEEP** (stays where it is), **MOVE** (to the destination), **CONDENSE** (its lessons and numbers are in
this folder; then dropped), **DROP** (no lesson worth keeping), **OUTSIDE** (leaves the repository for the named
home). `depends_on`: `w1` or `v6e` = needed only if that adapter is final; `grpo` = only if a GRPO stage is in the
final recipe; empty = either way.

## Totals

| Set | Files | Size |
|---|---|---|
| KEEP | 212 | 1.96 MB |
| MOVE | 103 | 792.3 KB |
| CONDENSE | 471 | 69.53 MB |
| DROP | 29 | 340.3 KB |
| OUTSIDE | 17 | 131.3 KB |
| KEEP+MOVE (all) | 315 | 2.76 MB |
| KEEP+MOVE if w1 (+grpo) | 265 | 2.46 MB |
| KEEP+MOVE if w1, no grpo | 258 | 2.41 MB |
| KEEP+MOVE if v6e (+grpo) | 310 | 2.74 MB |
| KEEP+MOVE if v6e, no grpo | 303 | 2.69 MB |

The kept set is about 2.7 MB of the tree. The largest kept file is `uv.lock` (173 KB): no file over 10 MB and
none over our 200 KB bar. Two data files are kept and need the lead's yes: `general_check/items.jsonl.xz` (49 KB,
rebuilt byte for byte by `build_items.py`; the alternative is an HF dataset) and the test fixture
`baseline-sample/rollouts/rows/heldout56.jsonl` (32 KB). The history is a separate question: see
[PHASE2.md](PHASE2.md), which strips the raw records from every commit.

How the verdicts were checked: every MOVE/KEEP path was traced through literal path references in all tracked
files (a scanner over `.py .sh .yaml .toml .md .jinja`), through `sys.path` / `importlib` paths built from
`Path(__file__).parents[n]`, and by reading the entry scripts (`gemma-warm/run.sh`, `gemma-rl/run.sh`,
`pipeline/judged_eval.py`, `pipeline/stages.py`, the teacher stage scripts, the v6c intake scripts). A path that
the recipe, the judged eval, the tests or another kept file uses is KEEP or MOVE.

## Every path

| Path | Files | Size | Verdict | Destination | Depends on | Reason |
|---|---|---|---|---|---|---|
| `.gitignore` | 1 | 0.1 KB | KEEP |  |  | ignores runs/, data/, .venv*; extend with the new output dirs |
| `.python-version` | 1 | 0.0 KB | KEEP |  |  | uv's interpreter pin (3.12, as the Halo image) |
| `README.md` | 1 | 84.9 KB | KEEP |  |  | rewrite to one page (what, the five commands, results link); its long sections are in learnings/; the traj-v1/v2 sections go |
| `baseline-sample/README.md` | 1 | 30.5 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/bigbase` | 12 | 226.5 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/bigbase/rows.sha256` | 1 | 0.2 KB | MOVE | `evaluation/fixed-rows.sha256` |  | checks the fixed eval rows byte for byte |
| `baseline-sample/candidates.json` | 1 | 6.3 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/depth/README.md` | 1 | 19.7 KB | CONDENSE |  |  | depth study (Q18): depth dropped; abc_rl/depth/sources.py docstring cites fit_noise.py, edit it |
| `baseline-sample/depth/bench_latency.py` | 1 | 3.7 KB | CONDENSE |  |  | depth study (Q18): depth dropped; abc_rl/depth/sources.py docstring cites fit_noise.py, edit it |
| `baseline-sample/depth/capture.py` | 1 | 7.0 KB | CONDENSE |  |  | depth study (Q18): depth dropped; abc_rl/depth/sources.py docstring cites fit_noise.py, edit it |
| `baseline-sample/depth/evaluate.py` | 1 | 7.1 KB | CONDENSE |  |  | depth study (Q18): depth dropped; abc_rl/depth/sources.py docstring cites fit_noise.py, edit it |
| `baseline-sample/depth/fit_noise.py` | 1 | 12.3 KB | CONDENSE |  |  | depth study (Q18): depth dropped; abc_rl/depth/sources.py docstring cites fit_noise.py, edit it |
| `baseline-sample/depth/images` | 5 | 577.6 KB | CONDENSE |  |  | depth study (Q18): depth dropped; abc_rl/depth/sources.py docstring cites fit_noise.py, edit it |
| `baseline-sample/depth/results` | 5 | 1.81 MB | CONDENSE |  |  | depth study (Q18): depth dropped; abc_rl/depth/sources.py docstring cites fit_noise.py, edit it |
| `baseline-sample/depth/run_rungs.sh` | 1 | 1.4 KB | CONDENSE |  |  | depth study (Q18): depth dropped; abc_rl/depth/sources.py docstring cites fit_noise.py, edit it |
| `baseline-sample/depth/summarize.py` | 1 | 4.6 KB | CONDENSE |  |  | depth study (Q18): depth dropped; abc_rl/depth/sources.py docstring cites fit_noise.py, edit it |
| `baseline-sample/depth/summarize_rungs.py` | 1 | 3.2 KB | CONDENSE |  |  | depth study (Q18): depth dropped; abc_rl/depth/sources.py docstring cites fit_noise.py, edit it |
| `baseline-sample/infra` | 3 | 8.1 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/openrouter` | 5 | 16.5 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/percept` | 9 | 258.1 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/probe` | 3 | 32.3 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/probe/results/Qwen_Qwen3.5-2B` | 2 | 2.32 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/Qwen_Qwen3.5-4B` | 2 | 2.27 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/google_gemma-4-26b-a4b-it` | 2 | 1.71 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/hub_Qwen_Qwen3-VL-8B-Instruct` | 2 | 2.15 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/hub_Qwen_Qwen3.5-4B` | 2 | 2.26 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/hub_Qwen_Qwen3.5-9B` | 2 | 2.19 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/meta_muse-glimmer-30b` | 2 | 1.67 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/mistralai_ministral-3b-2512` | 2 | 1.78 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/mistralai_ministral-8b-2512` | 2 | 1.73 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/qwen_qwen3-vl-8b-instruct` | 2 | 1.68 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/qwen_qwen3.5-35b-a3b` | 2 | 1.72 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/qwen_qwen3.5-9b` | 2 | 1.71 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/qwen_qwen3.6-27b` | 2 | 1.67 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/qwen_qwen3.6-35b-a3b` | 2 | 1.72 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/qwen_qwen3.8-27b` | 2 | 1.71 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/qwen_qwen3.8-flash` | 2 | 1.70 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/probe/results/thinkingmachines_inkling-2-mini` | 2 | 1.78 MB | CONDENSE |  |  | 31 MB of probe answers; summaries in learnings/base-model.md (OUTSIDE to an HF archive if the lead wants the raw evidence public) |
| `baseline-sample/reasoning` | 10 | 169.9 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/reproduce.sh` | 1 | 2.5 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/resets` | 18 | 598.7 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/rollouts` | 8 | 27.8 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/rollouts/results/core3-text-qwen3.5-2b-c32` | 5 | 445.7 KB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/results/core3-text-qwen3.5-4b` | 5 | 497.8 KB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/results/heldout-image-qwen3.5-9b` | 6 | 737.2 KB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/results/or-image-gemma-4-26b` | 4 | 1.11 MB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/results/or-image-qwen3.5-9b` | 5 | 1.63 MB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/results/or-q5-image-qwen3.5-9b` | 4 | 749.0 KB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/results/reach-image-qwen3-vl-8b-instruct` | 5 | 1.60 MB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/results/reach-image-qwen3.5-4b` | 5 | 1.91 MB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/results/rungs-image-qwen3.5-9b` | 5 | 3.95 MB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/results/rungs20-depth-qwen3.5-9b` | 5 | 2.90 MB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/results/rungs20-depthnoisy-qwen3.5-9b` | 5 | 2.68 MB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/results/rungs20-text-qwen3.5-9b` | 5 | 2.42 MB | CONDENSE |  |  | 20 MB of base-model episodes; summaries in learnings/base-model.md |
| `baseline-sample/rollouts/rollouts.py` | 1 | 20.7 KB | MOVE | `evaluation/rollouts.py` |  | the fixed-suite episode driver (standard and deployment-mode evals, RL evalpoints) |
| `baseline-sample/rollouts/rows/heldout56.jsonl` | 1 | 31.6 KB | MOVE | `tests/fixtures/heldout56.jsonl` |  | tests/test_reset_rows.py reads it (32 KB fixture) |
| `baseline-sample/scores.json` | 1 | 28.0 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/scores.md` | 1 | 2.8 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/scores.py` | 1 | 8.8 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/signal` | 18 | 284.7 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/signal/configs/signal-v2-frozen.yaml` | 1 | 3.4 KB | MOVE | `configs/signal-v2-frozen.yaml` |  | contract v2: smoke profiles and teacher-v4 generation (w1) |
| `baseline-sample/signal/configs/signal-v3.yaml` | 1 | 3.8 KB | MOVE | `configs/signal-v3.yaml` |  | rollout contract v3: fixed suites, teacher rows, RL run, signal-v3-cap20's parent |
| `baseline-sample/signal/results/fu7` | 4 | 676.9 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/fz1` | 2 | 167.7 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/fz7` | 3 | 636.6 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/iteration_summary.json` | 1 | 8.8 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/probes` | 6 | 724.1 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/v0` | 2 | 737.0 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/v2a` | 2 | 881.4 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/v2b` | 2 | 522.9 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/v2c` | 2 | 798.8 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/v2d` | 2 | 590.8 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/v2e` | 3 | 978.0 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/v2e7` | 4 | 993.2 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/v2f` | 2 | 626.6 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/v2f7` | 4 | 974.9 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/v2g7` | 3 | 973.0 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/v2h7` | 3 | 975.0 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/signal/results/validation_summary.json` | 1 | 1.6 KB | CONDENSE |  |  | 11 MB of interface-variant episodes; summaries in learnings/harness-contract.md |
| `baseline-sample/traj2code/README.md` | 1 | 49.1 KB | DROP |  |  | the converter's study, VM task and stage runner; lesson in learnings/teacher-data.md |
| `baseline-sample/traj2code/manifest.json` | 1 | 24.4 KB | DROP |  |  | the converter's study, VM task and stage runner; lesson in learnings/teacher-data.md |
| `baseline-sample/traj2code/render_check.json` | 1 | 3.3 KB | DROP |  |  | the converter's study, VM task and stage runner; lesson in learnings/teacher-data.md |
| `baseline-sample/traj2code/report.json` | 1 | 4.9 KB | DROP |  |  | the converter's study, VM task and stage runner; lesson in learnings/teacher-data.md |
| `baseline-sample/traj2code/report.md` | 1 | 0.5 KB | DROP |  |  | the converter's study, VM task and stage runner; lesson in learnings/teacher-data.md |
| `baseline-sample/traj2code/run_stages.sh` | 1 | 2.0 KB | DROP |  |  | the converter's study, VM task and stage runner; lesson in learnings/teacher-data.md |
| `baseline-sample/traj2code/traj.sky.yaml` | 1 | 1.9 KB | DROP |  |  | the converter's study, VM task and stage runner; lesson in learnings/teacher-data.md |
| `baseline-sample/warmstart` | 52 | 364.3 KB | CONDENSE |  |  | base-model studies (Q1-Q6, Q14, Q15, Q18-Q20); answers in learnings/, raw results optional on an HF archive |
| `baseline-sample/warmstart/analyze.py` | 1 | 5.5 KB | MOVE | `evaluation/analysis/warm_analyze.py` |  | link in the paired-table chain (deploy_table -> compare -> v6d/v6e analyze) |
| `baseline-sample/warmstart/run.sh` | 1 | 24.5 KB | MOVE | `evaluation/suites.sh` |  | its `data` target generates the fixed eval rows (seeds 1602-1604); keep that function, drop the study targets |
| `baseline-sample/warmstart/select_rows.py` | 1 | 2.9 KB | MOVE | `dataset/rows/select_rows.py` | w1 | w1's mix selection (gemma-warm/build.sh) |
| `baseline-sample/warmstart/split_rows.py` | 1 | 5.8 KB | MOVE | `dataset/rows/split_rows.py` |  | by-episode train/validation split and --shuffle (Arrow overflow fix) at SFT prep |
| `benchmarks/bench_sim.py` | 1 | 17.5 KB | MOVE | `packages/abc-rl/tests/bench_sim.py` |  | packages/abc-rl/tests/test_fast_equivalence.py imports it (path parents[3]/benchmarks) |
| `benchmarks/equivalence.py` | 1 | 6.2 KB | MOVE | `packages/abc-rl/tests/equivalence.py` |  | bench_sim's equivalence helper (same directory import) |
| `benchmarks/report.py` | 1 | 5.0 KB | CONDENSE |  |  | simulator speed study and its results (learnings/infrastructure.md) |
| `benchmarks/results` | 8 | 62.0 KB | CONDENSE |  |  | simulator speed study and its results (learnings/infrastructure.md) |
| `benchmarks/sky_cpu.yaml` | 1 | 1.2 KB | CONDENSE |  |  | simulator speed study and its results (learnings/infrastructure.md) |
| `configs/grpo-abc-9b-image-probe.yaml` | 1 | 3.3 KB | CONDENSE |  |  | 9B probes, pilot GRPO, 9B warm-start configs: superseded; their settings are in learnings/ |
| `configs/grpo-abc-9b-rungs-v2.yaml` | 1 | 3.8 KB | CONDENSE |  |  | 9B probes, pilot GRPO, 9B warm-start configs: superseded; their settings are in learnings/ |
| `configs/grpo-abc-9b-text-probe.yaml` | 1 | 2.8 KB | CONDENSE |  |  | 9B probes, pilot GRPO, 9B warm-start configs: superseded; their settings are in learnings/ |
| `configs/grpo-abc-image-smoke.yaml` | 1 | 4.5 KB | KEEP |  |  | smoke and smoke-gpu profiles' grpo stage |
| `configs/grpo-abc-text-smoke.yaml` | 1 | 3.6 KB | KEEP |  |  | the CPU smoke's GRPO config (train_abc_grpo.py default) |
| `configs/grpo-abc-text.yaml` | 1 | 3.7 KB | KEEP |  |  | tests/test_abc_halo_eval.py loads it |
| `configs/grpo-gemma4-image-smoke.yaml` | 1 | 3.2 KB | CONDENSE |  |  | 9B probes, pilot GRPO, 9B warm-start configs: superseded; their settings are in learnings/ |
| `configs/grpo-gemma4-rl.yaml` | 1 | 4.5 KB | KEEP |  | grpo | the GRPO recipe of the RL control and the long run (Halo's reference values) |
| `configs/grpo-pilot-9b-reach.yaml` | 1 | 4.9 KB | DROP |  |  | the pilot contract (judged numbers before Dec 7); drop with judged_eval's --pilot-contract flag and its test case, after full.toml stops using it |
| `configs/grpo-pilot-9b-warm-8x8.yaml` | 1 | 3.7 KB | CONDENSE |  |  | 9B probes, pilot GRPO, 9B warm-start configs: superseded; their settings are in learnings/ |
| `configs/grpo-pilot-9b-warm.yaml` | 1 | 4.0 KB | CONDENSE |  |  | 9B probes, pilot GRPO, 9B warm-start configs: superseded; their settings are in learnings/ |
| `configs/sft-image-lora.yaml` | 1 | 2.1 KB | KEEP |  |  | the SFT recipe of every Gemma adapter (rendered per model by train/models.sh) |
| `configs/sft-teacher-qwen3.5-9b.yaml` | 1 | 2.5 KB | KEEP |  |  | smoke profiles' sft stage and check_sft_config.py; replace by a Gemma smoke config when full.toml is rewritten |
| `configs/sft-warmstart-mix-qwen3.5-9b.yaml` | 1 | 2.6 KB | CONDENSE |  |  | 9B probes, pilot GRPO, 9B warm-start configs: superseded; their settings are in learnings/ |
| `configs/sft-warmstart-qwen3.5-9b.yaml` | 1 | 2.5 KB | CONDENSE |  |  | 9B probes, pilot GRPO, 9B warm-start configs: superseded; their settings are in learnings/ |
| `configs/signal-v3-cap20.yaml` | 1 | 4.2 KB | KEEP |  |  | the judged eval's default rollout contract (cap 20, silent, every image kept) |
| `eval_abc.py` | 1 | 0.9 KB | MOVE | `evaluation/eval_abc.py` |  | registers abc_code and runs Halo's eval_env.py: the episode scorer the judged eval shards |
| `experiments/frontier` | 2 | 14.5 KB | CONDENSE |  |  | per-run READMEs, launch specs and result tables: condensed into learnings/results.md and the topic files |
| `experiments/frontier/astra/v6c/README.md` | 1 | 0.4 KB | CONDENSE |  |  | superseded-history index |
| `experiments/frontier/astra/v6c/REVIEW-1.md` | 1 | 6.9 KB | CONDENSE |  |  | superseded review |
| `experiments/frontier/astra/v6c/REVIEW-2.md` | 1 | 9.5 KB | CONDENSE |  |  | superseded review |
| `experiments/frontier/astra/v6c/REVIEW-3.md` | 1 | 12.8 KB | CONDENSE |  |  | superseded review |
| `experiments/frontier/astra/v6c/STAGE-1.md` | 1 | 12.4 KB | CONDENSE |  |  | superseded stage report |
| `experiments/frontier/astra/v6c/STAGE-2.md` | 1 | 11.7 KB | CONDENSE |  |  | superseded stage report |
| `experiments/frontier/astra/v6c/STAGE-2B.md` | 1 | 15.8 KB | OUTSIDE | HF dataset card of the v6e dataset | v6e | the accepted dataset's report; belongs with the published rows |
| `experiments/frontier/astra/v6c/audit-displacement.sh` | 1 | 0.9 KB | MOVE | `dataset/curate/audit-displacement.sh` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/build.py` | 1 | 8.7 KB | MOVE | `dataset/curate/build.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/check_stage2.py` | 1 | 6.1 KB | MOVE | `dataset/curate/check_stage2.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/common.py` | 1 | 3.4 KB | MOVE | `dataset/curate/common.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/displacement.py` | 1 | 9.9 KB | MOVE | `dataset/curate/displacement.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/executed.py` | 1 | 6.4 KB | MOVE | `dataset/curate/executed.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/executed.sh` | 1 | 1.7 KB | MOVE | `dataset/curate/executed.sh` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/full_recovery_ceiling.py` | 1 | 4.4 KB | MOVE | `dataset/curate/full_recovery_ceiling.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/funnel.py` | 1 | 5.3 KB | MOVE | `dataset/curate/funnel.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/goal_calibration.py` | 1 | 10.6 KB | MOVE | `dataset/curate/goal_calibration.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/height_audit.py` | 1 | 6.5 KB | MOVE | `dataset/curate/height_audit.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/intake-stage2.sh` | 1 | 2.8 KB | MOVE | `dataset/curate/intake-stage2.sh` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/intake-stage2b.sh` | 1 | 3.3 KB | MOVE | `dataset/curate/intake-stage2b.sh` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/intake.py` | 1 | 10.4 KB | MOVE | `dataset/curate/intake.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/intake.sh` | 1 | 1.9 KB | MOVE | `dataset/curate/intake.sh` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/intake_recovery.py` | 1 | 12.8 KB | MOVE | `dataset/curate/intake_recovery.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/matrix_audit.py` | 1 | 7.7 KB | MOVE | `dataset/curate/matrix_audit.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/native_displacement.py` | 1 | 11.4 KB | MOVE | `dataset/curate/native_displacement.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/native_provenance.py` | 1 | 6.5 KB | MOVE | `dataset/curate/native_provenance.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/probe_sources.py` | 1 | 1.2 KB | MOVE | `dataset/curate/probe_sources.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/rebuild.sh` | 1 | 1.4 KB | MOVE | `dataset/curate/rebuild.sh` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/recovery.py` | 1 | 17.1 KB | MOVE | `dataset/curate/recovery.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/replay.py` | 1 | 8.9 KB | MOVE | `dataset/curate/replay.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/restore_starts.py` | 1 | 6.3 KB | MOVE | `dataset/curate/restore_starts.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/restore_traj.py` | 1 | 3.6 KB | MOVE | `dataset/curate/restore_traj.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/revise.py` | 1 | 6.7 KB | MOVE | `dataset/curate/revise.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/revise.sh` | 1 | 1.8 KB | MOVE | `dataset/curate/revise.sh` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/sources.py` | 1 | 0.5 KB | MOVE | `dataset/curate/sources.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/split.py` | 1 | 2.4 KB | MOVE | `dataset/curate/split.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/student_displacement.py` | 1 | 7.0 KB | MOVE | `dataset/curate/student_displacement.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/summarize_displacement.py` | 1 | 4.4 KB | MOVE | `dataset/curate/summarize_displacement.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/v7-inputs.sha256` | 1 | 0.4 KB | MOVE | `dataset/curate/v7-inputs.sha256` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/v7w-inputs.sha256` | 1 | 0.4 KB | MOVE | `dataset/curate/v7w-inputs.sha256` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/v7w2-inputs.sha256` | 1 | 0.4 KB | MOVE | `dataset/curate/v7w2-inputs.sha256` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/verify_content.py` | 1 | 11.2 KB | MOVE | `dataset/curate/verify_content.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/verify_handoff.py` | 1 | 6.6 KB | MOVE | `dataset/curate/verify_handoff.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/verify_images.py` | 1 | 7.5 KB | MOVE | `dataset/curate/verify_images.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/verify_labels.py` | 1 | 10.2 KB | MOVE | `dataset/curate/verify_labels.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/verify_provenance.py` | 1 | 16.7 KB | MOVE | `dataset/curate/verify_provenance.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/frontier/astra/v6c/verify_w1_wrist.py` | 1 | 13.4 KB | MOVE | `dataset/curate/verify_w1_wrist.py` | v6e | selection and audit code that built stage 2b (executed base, recovery intake, provenance and label checks) |
| `experiments/gemma-grpo` | 10 | 31.7 KB | CONDENSE |  |  | per-run READMEs, launch specs and result tables: condensed into learnings/results.md and the topic files |
| `experiments/gemma-rl` | 7 | 33.6 KB | CONDENSE |  |  | per-run READMEs, launch specs and result tables: condensed into learnings/results.md and the topic files |
| `experiments/gemma-rl/contamination.py` | 1 | 3.3 KB | MOVE | `dataset/contamination.py` |  | refuses any train row that overlaps eval, held-out or the fixed rows: the judges' contamination check, reusable for SFT rows |
| `experiments/gemma-rl/curves.py` | 1 | 2.6 KB | MOVE | `train/curves.py` | grpo | training-curve table of a GRPO run |
| `experiments/gemma-rl/gemma-rl-8x.sky.yaml` | 1 | 2.8 KB | MOVE | `infra/sky/grpo-gemma-8x.sky.yaml` | grpo | 8x layout; keep only the layout the final run used |
| `experiments/gemma-rl/gemma-rl.sky.yaml` | 1 | 2.4 KB | MOVE | `infra/sky/grpo-gemma.sky.yaml` | grpo | 4x H100 managed-job launch of the GRPO stage |
| `experiments/gemma-rl/run.sh` | 1 | 25.4 KB | MOVE | `train/grpo.sh` | grpo | the GRPO stage: start merge, variance probe, contamination, train, evalpoints, final |
| `experiments/gemma-rl/variance.py` | 1 | 6.8 KB | MOVE | `train/variance.py` | grpo | mix weights from measured reward variance |
| `experiments/gemma-v6` | 26 | 265.1 KB | CONDENSE |  |  | per-run READMEs, launch specs and result tables: condensed into learnings/results.md and the topic files |
| `experiments/gemma-v6c` | 6 | 113.8 KB | CONDENSE |  |  | per-run READMEs, launch specs and result tables: condensed into learnings/results.md and the topic files |
| `experiments/gemma-v6c/compare.py` | 1 | 10.4 KB | MOVE | `evaluation/analysis/compare.py` |  | paired multi-adapter tables (v6d/v6e analyze import it) |
| `experiments/gemma-v6d` | 4 | 39.1 KB | CONDENSE |  |  | per-run READMEs, launch specs and result tables: condensed into learnings/results.md and the topic files |
| `experiments/gemma-v6d/analyze.py` | 1 | 9.9 KB | MOVE | `evaluation/analysis/analyze_v6d.py` |  | claims, per-task and AssertionError tables; v6e's analyze imports it |
| `experiments/gemma-v6d/verify_mix.py` | 1 | 6.2 KB | MOVE | `dataset/rows/verify_mix.py` |  | pre-training mix checks (seeds, exact tokens, images, split overlap, label spans) |
| `experiments/gemma-v6e` | 1 | 1.4 KB | CONDENSE |  |  | per-run READMEs, launch specs and result tables: condensed into learnings/results.md and the topic files |
| `experiments/gemma-v6e/analyze.py` | 1 | 7.5 KB | MOVE | `evaluation/analysis/analyze_v6e.py` | v6e | v6e tables and wrist use before closing |
| `experiments/gemma-v6e/gemma-v6e.sky.yaml` | 1 | 3.4 KB | MOVE | `infra/sky/sft-gemma.sky.yaml` | v6e | 4x H100 launch of v6e's training (w1: take gemma-warm.sky.yaml instead) |
| `experiments/gemma-warm` | 11 | 77.0 KB | CONDENSE |  |  | per-run READMEs, launch specs and result tables: condensed into learnings/results.md and the topic files |
| `experiments/gemma-warm/build.sh` | 1 | 2.9 KB | MOVE | `dataset/recipes/w1.sh` | w1 | builds w1's mix |
| `experiments/gemma-warm/deploy_table.py` | 1 | 8.1 KB | MOVE | `evaluation/analysis/deploy_table.py` |  | deployment-mode tables; compare.py imports it |
| `experiments/gemma-warm/gemma-warm.sky.yaml` | 1 | 1.8 KB | MOVE | `infra/sky/sft-gemma.sky.yaml` | w1 | 2x H100 launch of w1's training (v6e: take gemma-v6e.sky.yaml instead) |
| `experiments/gemma-warm/link_rows.py` | 1 | 4.7 KB | MOVE | `dataset/rows/link_rows.py` |  | exact token counts and image links of a mix (count_tokens.py imports it) |
| `experiments/gemma-warm/run.sh` | 1 | 19.4 KB | MOVE | `train/sft.sh` |  | prep, stress, train, merge, eval, judged: the SFT stage of the recipe (split eval targets into evaluation/suites.sh, tier B) |
| `experiments/grpo-pilot` | 25 | 371.1 KB | CONDENSE |  |  | per-run READMEs, launch specs and result tables: condensed into learnings/results.md and the topic files |
| `experiments/grpo-pilot/analyze.py` | 1 | 8.4 KB | MOVE | `evaluation/analysis/pilot_analyze.py` |  | root of the paired-table chain (warm_analyze imports it) |
| `experiments/grpo-pilot/train_config.py` | 1 | 2.7 KB | MOVE | `train/train_config.py` | grpo | renders the GRPO config per layout; gemma-rl/run.sh calls it |
| `experiments/halo-gpu-2026-12-03` | 39 | 213.8 KB | CONDENSE |  |  | per-run READMEs, launch specs and result tables: condensed into learnings/results.md and the topic files |
| `experiments/smoke27` | 5 | 32.2 KB | CONDENSE |  |  | per-run READMEs, launch specs and result tables: condensed into learnings/results.md and the topic files |
| `experiments/smoke27/models.sh` | 1 | 2.8 KB | MOVE | `train/models.sh` |  | per-model row (hub id, revision, template, parser, LoRA targets) every stage sources |
| `general_check/README.md` | 1 | 3.8 KB | MOVE | `evaluation/general_check/README.md` |  | the general-ability check on base vs tuned (400 items, items.jsonl.xz 49 KB) |
| `general_check/build_items.py` | 1 | 5.8 KB | MOVE | `evaluation/general_check/build_items.py` |  | the general-ability check on base vs tuned (400 items, items.jsonl.xz 49 KB) |
| `general_check/checks.py` | 1 | 7.5 KB | MOVE | `evaluation/general_check/checks.py` |  | the general-ability check on base vs tuned (400 items, items.jsonl.xz 49 KB) |
| `general_check/general.sky.yaml` | 1 | 1.6 KB | DROP |  |  | per-experiment launch spec; infra/sky/gpu shape + run.py covers it |
| `general_check/items.jsonl.xz` | 1 | 48.9 KB | MOVE | `evaluation/general_check/items.jsonl.xz` |  | the general-ability check on base vs tuned (400 items, items.jsonl.xz 49 KB) |
| `general_check/run.py` | 1 | 5.3 KB | MOVE | `evaluation/general_check/run.py` |  | the general-ability check on base vs tuned (400 items, items.jsonl.xz 49 KB) |
| `general_check/sources.json` | 1 | 0.7 KB | MOVE | `evaluation/general_check/sources.json` |  | the general-ability check on base vs tuned (400 items, items.jsonl.xz 49 KB) |
| `infra/modal/sft_teacher_modal.py` | 1 | 3.5 KB | DROP |  |  | 9B SFT on Modal; not in the recipe; partner_tracks is empty (OUTSIDE if the lead enters the Modal track) |
| `infra/sft/abc-teacher.sky.yaml` | 1 | 1.1 KB | CONDENSE |  |  | 9B-era teacher stages and unused helpers (v3, kinematics profile, 9B pipeline/smoke/container) |
| `infra/sft/build_v6b.sh` | 1 | 6.4 KB | MOVE | `dataset/teacher/build_v6b.sh` | v6e | v6b re-read reach, v5 replays, the v6c mix |
| `infra/sft/build_v7.sh` | 1 | 6.5 KB | MOVE | `dataset/teacher/build_v7.sh` | v6e | the v7 mix (stage 2b source) |
| `infra/sft/check_sft_config.py` | 1 | 1.7 KB | MOVE | `pipeline/check_sft_config.py` |  | the sft stage's config parse |
| `infra/sft/compare_records.py` | 1 | 2.1 KB | MOVE | `dataset/teacher/compare_records.py` | v6e | compares regenerated episode records with the published ones |
| `infra/sft/container.sh` | 1 | 1.0 KB | CONDENSE |  |  | 9B-era teacher stages and unused helpers (v3, kinematics profile, 9B pipeline/smoke/container) |
| `infra/sft/count_tokens.py` | 1 | 4.7 KB | MOVE | `dataset/rows/count_tokens.py` |  | exact Gemma token counts that drive the max_length filter |
| `infra/sft/inspect_labels.py` | 1 | 4.3 KB | MOVE | `dataset/rows/inspect_labels.py` |  | checks Halo's VLM collator trains exactly the assistant spans |
| `infra/sft/match_rows.py` | 1 | 3.0 KB | CONDENSE |  |  | 9B-era teacher stages and unused helpers (v3, kinematics profile, 9B pipeline/smoke/container) |
| `infra/sft/mix_rows.py` | 1 | 3.0 KB | MOVE | `dataset/rows/mix_rows.py` |  | builds the v6c mix (v6e's base) |
| `infra/sft/pinned_code.sh` | 1 | 1.9 KB | MOVE | `dataset/teacher/pinned_code.sh` | v6e | runs a stage on the code of the commit that published it (git worktree); its pinned hashes change with the history rewrite |
| `infra/sft/pipeline.sh` | 1 | 1.3 KB | CONDENSE |  |  | 9B-era teacher stages and unused helpers (v3, kinematics profile, 9B pipeline/smoke/container) |
| `infra/sft/relocate_rows.py` | 1 | 2.4 KB | MOVE | `dataset/rows/relocate_rows.py` |  | re-roots image paths at prep; train/sft.sh and the teacher use it |
| `infra/sft/render_c3.sh` | 1 | 1.6 KB | MOVE | `dataset/teacher/render_c3.sh` | w1 | renders teacher-v4 rows under contract v3 (teacher-v4-c3, w1 mix) |
| `infra/sft/smoke.sh` | 1 | 0.6 KB | CONDENSE |  |  | 9B-era teacher stages and unused helpers (v3, kinematics profile, 9B pipeline/smoke/container) |
| `infra/sft/teacher_v3.sh` | 1 | 4.8 KB | CONDENSE |  |  | 9B-era teacher stages and unused helpers (v3, kinematics profile, 9B pipeline/smoke/container) |
| `infra/sft/teacher_v3sub_c3.sh` | 1 | 2.6 KB | CONDENSE |  |  | 9B-era teacher stages and unused helpers (v3, kinematics profile, 9B pipeline/smoke/container) |
| `infra/sft/teacher_v4.sh` | 1 | 4.5 KB | MOVE | `dataset/teacher/teacher_v4.sh` | w1 | teacher-v4 student-state rows (w1 mix) |
| `infra/sft/teacher_v5.sh` | 1 | 7.5 KB | MOVE | `dataset/teacher/teacher_v5.sh` |  | teacher-v5 (w1 mix; its full-task successes are replayed into v6c/v6e) |
| `infra/sft/teacher_v6.sh` | 1 | 8.7 KB | MOVE | `dataset/teacher/teacher_v6.sh` | v6e | teacher-v6 stages, sourced by teacher_v7.sh |
| `infra/sft/teacher_v7.sh` | 1 | 2.9 KB | MOVE | `dataset/teacher/teacher_v7.sh` | v6e | teacher-v7 wrist moments (in stage 2b) |
| `infra/sft/teacher_v7_kin.sh` | 1 | 8.0 KB | CONDENSE |  |  | 9B-era teacher stages and unused helpers (v3, kinematics profile, 9B pipeline/smoke/container) |
| `infra/sft/teacher_v7_repro.sh` | 1 | 4.1 KB | MOVE | `dataset/teacher/teacher_v7_repro.sh` | v6e | regenerates teacher-v7 and the v7 mix at commit 57d0ad21 |
| `infra/sft/teacher_v7w2.sh` | 1 | 4.6 KB | MOVE | `dataset/teacher/teacher_v7w2.sh` | v6e | regenerates teacher-v7w2 / v7w at their publishing commits (stage 2b sources) |
| `infra/sky/cpu.sky.yaml` | 1 | 1.5 KB | KEEP |  |  | one SkyPilot task per machine shape and the host/container/serve scripts they call: the documented launch path |
| `infra/sky/gpu.sky.yaml` | 1 | 1.6 KB | KEEP |  |  | one SkyPilot task per machine shape and the host/container/serve scripts they call: the documented launch path |
| `infra/sky/halo_container.sh` | 1 | 2.6 KB | KEEP |  |  | one SkyPilot task per machine shape and the host/container/serve scripts they call: the documented launch path |
| `infra/sky/host_setup.sh` | 1 | 3.7 KB | KEEP |  |  | one SkyPilot task per machine shape and the host/container/serve scripts they call: the documented launch path |
| `infra/sky/judged-eval.sky.yaml` | 1 | 1.8 KB | KEEP |  |  | one SkyPilot task per machine shape and the host/container/serve scripts they call: the documented launch path |
| `infra/sky/run_target.sh` | 1 | 1.5 KB | KEEP |  |  | one SkyPilot task per machine shape and the host/container/serve scripts they call: the documented launch path |
| `infra/sky/scratch.sh` | 1 | 0.5 KB | KEEP |  |  | one SkyPilot task per machine shape and the host/container/serve scripts they call: the documented launch path |
| `infra/sky/serve_halo.sh` | 1 | 2.2 KB | KEEP |  |  | one SkyPilot task per machine shape and the host/container/serve scripts they call: the documented launch path |
| `infra/sky/serve_vllm.sh` | 1 | 2.0 KB | KEEP |  |  | one SkyPilot task per machine shape and the host/container/serve scripts they call: the documented launch path |
| `infra/sky/train-h100x2.sky.yaml` | 1 | 2.2 KB | DROP |  |  | the 9B 2x H100 GRPO layout; replaced by infra/sky/sft-gemma.sky.yaml and grpo-gemma.sky.yaml |
| `learnings/INVENTORY.md` | 1 | 59.2 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/LAYOUT.md` | 1 | 11.4 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/PHASE2.md` | 1 | 16.9 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/README.md` | 1 | 3.0 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/base-model.md` | 1 | 4.4 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/harness-contract.md` | 1 | 6.2 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/history-strip-paths.txt` | 1 | 0.8 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/infrastructure.md` | 1 | 7.2 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/inventory.tsv` | 1 | 47.9 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/process.md` | 1 | 3.8 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/results.md` | 1 | 7.2 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/rl.md` | 1 | 6.6 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `learnings/teacher-data.md` | 1 | 10.5 KB | KEEP |  |  | lessons, results table, layout, inventory, phase-2 plan; final location per the markdown decision (LAYOUT.md) |
| `packages/abc-halo-env/pyproject.toml` | 1 | 0.4 KB | KEEP |  |  | the Halo environment abc_code; training and eval import it |
| `packages/abc-halo-env/src` | 4 | 41.9 KB | KEEP |  |  | the Halo environment abc_code; training and eval import it |
| `packages/abc-harness/README.md` | 1 | 19.0 KB | KEEP |  |  | model-facing SDK, sandbox, SDK profiles; imported by env, teacher and eval; README is read by tests/test_readme.py |
| `packages/abc-harness/pyproject.toml` | 1 | 0.4 KB | KEEP |  |  | model-facing SDK, sandbox, SDK profiles; imported by env, teacher and eval; README is read by tests/test_readme.py |
| `packages/abc-harness/src` | 21 | 201.5 KB | KEEP |  |  | model-facing SDK, sandbox, SDK profiles; imported by env, teacher and eval; README is read by tests/test_readme.py |
| `packages/abc-harness/tests` | 7 | 50.9 KB | KEEP |  |  | model-facing SDK, sandbox, SDK profiles; imported by env, teacher and eval; README is read by tests/test_readme.py |
| `packages/abc-rl/README.md` | 1 | 8.0 KB | KEEP |  |  | episode env, ABC backend, tasks, teacher, resets, rungs; every stage imports it (dead-module sweep is a later, separate change) |
| `packages/abc-rl/pyproject.toml` | 1 | 0.9 KB | KEEP |  |  | episode env, ABC backend, tasks, teacher, resets, rungs; every stage imports it (dead-module sweep is a later, separate change) |
| `packages/abc-rl/src` | 86 | 813.2 KB | KEEP |  |  | episode env, ABC backend, tasks, teacher, resets, rungs; every stage imports it (dead-module sweep is a later, separate change) |
| `packages/abc-rl/src/abc_rl/traj2code/__init__.py` | 1 | 0.1 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/src/abc_rl/traj2code/checks.py` | 1 | 5.0 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/src/abc_rl/traj2code/chunk.py` | 1 | 15.8 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/src/abc_rl/traj2code/demo.py` | 1 | 54.2 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/src/abc_rl/traj2code/demo2.py` | 1 | 38.3 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/src/abc_rl/traj2code/expert.py` | 1 | 8.5 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/src/abc_rl/traj2code/offpath.py` | 1 | 10.8 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/src/abc_rl/traj2code/oracle.py` | 1 | 3.9 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/src/abc_rl/traj2code/script.py` | 1 | 13.7 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/src/abc_rl/traj2code/source.py` | 1 | 8.2 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/src/abc_rl/traj2code/stages.py` | 1 | 15.1 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/src/abc_rl/traj2code/starts.py` | 1 | 6.3 KB | DROP |  |  | the recordings-to-code converter; nothing in the recipe imports it (only make_traj_dataset.py and two tests do) |
| `packages/abc-rl/tests` | 31 | 203.6 KB | KEEP |  |  | episode env, ABC backend, tasks, teacher, resets, rungs; every stage imports it (dead-module sweep is a later, separate change) |
| `packages/abc-rl/tests/test_traj2code.py` | 1 | 7.1 KB | DROP |  |  | tests the dropped converter |
| `pipeline/__init__.py` | 1 | 0.1 KB | KEEP |  |  | run.py's stages, records, report, profiles, ABC fetch, stub server |
| `pipeline/fetch_abc.py` | 1 | 6.2 KB | KEEP |  |  | run.py's stages, records, report, profiles, ABC fetch, stub server |
| `pipeline/gl_debs.json` | 1 | 2.0 KB | MOVE | `evaluation/gl_debs.json` |  | the pinned OSMesa packages only the judged eval downloads |
| `pipeline/judged_eval.py` | 1 | 28.2 KB | MOVE | `evaluation/judged_eval.py` |  | the manifest's one-command eval belongs with the rest of evaluation |
| `pipeline/profiles` | 2 | 3.2 KB | KEEP |  |  | run.py's stages, records, report, profiles, ABC fetch, stub server |
| `pipeline/profiles/full.toml` | 1 | 2.5 KB | KEEP |  |  | becomes the final Gemma recipe (today it is the 9B pilot's); rewrite in phase 2 |
| `pipeline/record.py` | 1 | 6.5 KB | KEEP |  |  | run.py's stages, records, report, profiles, ABC fetch, stub server |
| `pipeline/report.py` | 1 | 5.5 KB | KEEP |  |  | run.py's stages, records, report, profiles, ABC fetch, stub server |
| `pipeline/requirements-halo-cpu.txt` | 1 | 2.9 KB | KEEP |  |  | run.py's stages, records, report, profiles, ABC fetch, stub server |
| `pipeline/sharded.py` | 1 | 3.5 KB | MOVE | `evaluation/sharded.py` |  | only the judged eval shards eval_abc.py over processes |
| `pipeline/stages.py` | 1 | 24.5 KB | KEEP |  |  | run.py's stages, records, report, profiles, ABC fetch, stub server |
| `pipeline/stub_server.py` | 1 | 3.3 KB | KEEP |  |  | run.py's stages, records, report, profiles, ABC fetch, stub server |
| `pyproject.toml` | 1 | 1.2 KB | KEEP |  |  | uv workspace of the three packages; its testpaths change with the moves |
| `run.py` | 1 | 7.8 KB | KEEP |  |  | the single entry point (setup, smoke, data, sft, grpo, eval, judged-eval, report) |
| `scripts/bridge_wait.py` | 1 | 1.7 KB | DROP |  |  | study helpers (depth rungs, wrist visibility study, file-bridge wait, duplicate fetch/install scripts) |
| `scripts/check_config.py` | 1 | 2.6 KB | MOVE | `pipeline/check_config.py` |  | the grpo stage's config parse |
| `scripts/check_repo_limits.py` | 1 | 5.6 KB | MOVE | `pipeline/check_repo_limits.py` |  | the repository-limit gate (run before every push) |
| `scripts/eval_abc.sh` | 1 | 1.7 KB | DROP |  |  | study helpers (depth rungs, wrist visibility study, file-bridge wait, duplicate fetch/install scripts) |
| `scripts/fetch_abc.sh` | 1 | 1.5 KB | DROP |  |  | study helpers (depth rungs, wrist visibility study, file-bridge wait, duplicate fetch/install scripts) |
| `scripts/install_runtime.sh` | 1 | 1.8 KB | MOVE | `infra/install_runtime.sh` |  | installs our runtime into a Halo container; train_abc_grpo.py and the env's GL error point users to it (make halo_container.sh call it: one install path) |
| `scripts/make_dataset.py` | 1 | 19.3 KB | MOVE | `dataset/make_dataset.py` |  | task rows and the eval/held-out item generator the judges rerun |
| `scripts/make_reset_states.py` | 1 | 7.3 KB | MOVE | `dataset/make_reset_states.py` |  | reset-state rows (pipeline stage reset-states) |
| `scripts/make_teacher_dataset.py` | 1 | 78.9 KB | MOVE | `dataset/make_teacher_dataset.py` |  | the scripted teacher: generate, check, rows, select-rows; every teacher stage |
| `scripts/make_traj_dataset.py` | 1 | 47.9 KB | DROP |  |  | ABC-recordings-to-code conversion (traj-v1/v2), dropped by the user's decision; lesson in learnings/teacher-data.md |
| `scripts/measure_rungs.py` | 1 | 9.2 KB | CONDENSE |  |  | depth study (Q18), answered: depth dropped |
| `scripts/wrist_visibility.py` | 1 | 8.6 KB | CONDENSE |  |  | teacher's wrist-visibility study, answered (learnings/teacher-data.md) |
| `space/Dockerfile` | 1 | 1.2 KB | OUTSIDE | HF Space repo (built from the public fork by its build.py) |  | deployment-only demo; nothing in the recipe or the eval imports it |
| `space/README.md` | 1 | 13.5 KB | OUTSIDE | HF Space repo (built from the public fork by its build.py) |  | deployment-only demo; nothing in the recipe or the eval imports it |
| `space/abc_space` | 7 | 62.7 KB | OUTSIDE | HF Space repo (built from the public fork by its build.py) |  | deployment-only demo; nothing in the recipe or the eval imports it |
| `space/app.py` | 1 | 13.7 KB | OUTSIDE | HF Space repo (built from the public fork by its build.py) |  | deployment-only demo; nothing in the recipe or the eval imports it |
| `space/build.py` | 1 | 6.3 KB | OUTSIDE | HF Space repo (built from the public fork by its build.py) |  | deployment-only demo; nothing in the recipe or the eval imports it |
| `space/requirements.txt` | 1 | 2.5 KB | OUTSIDE | HF Space repo (built from the public fork by its build.py) |  | deployment-only demo; nothing in the recipe or the eval imports it |
| `space/tests` | 4 | 15.6 KB | OUTSIDE | HF Space repo (built from the public fork by its build.py) |  | deployment-only demo; nothing in the recipe or the eval imports it |
| `templates/gemma4-image-nothink.jinja` | 1 | 19.3 KB | KEEP |  |  | the Gemma image chat template the trainer, server, teacher token counts and judged eval share |
| `tests/conftest.py` | 1 | 0.6 KB | KEEP |  |  | Halo-interface, eval, dataset, pipeline and contract tests |
| `tests/golden` | 3 | 7.3 KB | KEEP |  |  | Halo-interface, eval, dataset, pipeline and contract tests |
| `tests/test_abc_halo_environment.py` | 1 | 14.8 KB | KEEP |  |  | Halo-interface, eval, dataset, pipeline and contract tests |
| `tests/test_abc_halo_eval.py` | 1 | 4.4 KB | KEEP |  |  | Halo-interface, eval, dataset, pipeline and contract tests |
| `tests/test_abc_halo_prompt_v2.py` | 1 | 5.1 KB | KEEP |  |  | Halo-interface, eval, dataset, pipeline and contract tests |
| `tests/test_judged_eval_contract.py` | 1 | 1.4 KB | KEEP |  |  | Halo-interface, eval, dataset, pipeline and contract tests |
| `tests/test_make_dataset.py` | 1 | 4.4 KB | KEEP |  |  | Halo-interface, eval, dataset, pipeline and contract tests |
| `tests/test_pipeline.py` | 1 | 4.8 KB | KEEP |  |  | Halo-interface, eval, dataset, pipeline and contract tests |
| `tests/test_reset_rows.py` | 1 | 3.8 KB | KEEP |  |  | Halo-interface, eval, dataset, pipeline and contract tests |
| `tests/test_teacher_dataset.py` | 1 | 7.7 KB | KEEP |  |  | Halo-interface, eval, dataset, pipeline and contract tests |
| `tests/test_traj_dataset.py` | 1 | 2.0 KB | DROP |  |  | tests make_traj_dataset.py, which goes |
| `train_abc_grpo.py` | 1 | 1.0 KB | MOVE | `train/train_abc_grpo.py` |  | registers abc_code and runs Halo's environmental GRPO: a training entry |
| `uv.lock` | 1 | 173.3 KB | KEEP |  |  | pins the simulator stack; judged eval downloads wheels pinned to it |

## References a MOVE breaks

Literal references in files that survive (KEEP or MOVE), by moved path. Phase 2 rewrites each one (or the README
section that holds it). References from files that are dropped are not listed.

- `baseline-sample/bigbase/rows.sha256`: `experiments/gemma-rl/run.sh`, `experiments/gemma-warm/run.sh`, `learnings/INVENTORY.md`, `learnings/results.md`
- `baseline-sample/rollouts/rollouts.py`: `baseline-sample/signal/configs/signal-v2-frozen.yaml`, `baseline-sample/signal/configs/signal-v3.yaml`, `baseline-sample/warmstart/run.sh`, `configs/signal-v3-cap20.yaml`, `experiments/gemma-rl/run.sh`, `experiments/gemma-warm/run.sh`, `learnings/INVENTORY.md`
- `baseline-sample/rollouts/rows/heldout56.jsonl`: `learnings/INVENTORY.md`, `tests/test_reset_rows.py`
- `baseline-sample/signal/configs/signal-v2-frozen.yaml`: `README.md`, `baseline-sample/warmstart/run.sh`, `infra/sft/teacher_v4.sh`, `learnings/INVENTORY.md`, `pipeline/profiles/full.toml`, `pipeline/profiles/smoke-gpu.toml`, `pipeline/profiles/smoke.toml`
- `baseline-sample/signal/configs/signal-v3.yaml`: `README.md`, `baseline-sample/warmstart/run.sh`, `configs/signal-v3-cap20.yaml`, `experiments/gemma-rl/run.sh`, `experiments/gemma-warm/run.sh`, `infra/sft/render_c3.sh`, `infra/sft/teacher_v5.sh`, `infra/sft/teacher_v6.sh`, `learnings/INVENTORY.md`, `learnings/harness-contract.md`
- `baseline-sample/warmstart/analyze.py`: `experiments/gemma-warm/deploy_table.py`, `learnings/INVENTORY.md`
- `baseline-sample/warmstart/run.sh`: `experiments/gemma-rl/run.sh`, `experiments/gemma-warm/run.sh`, `learnings/INVENTORY.md`, `pipeline/profiles/full.toml`
- `baseline-sample/warmstart/select_rows.py`: `experiments/gemma-warm/build.sh`, `learnings/INVENTORY.md`
- `baseline-sample/warmstart/split_rows.py`: `configs/sft-image-lora.yaml`, `experiments/gemma-warm/run.sh`, `learnings/INVENTORY.md`
- `benchmarks/bench_sim.py`: `learnings/INVENTORY.md`
- `benchmarks/equivalence.py`: `learnings/INVENTORY.md`
- `eval_abc.py`: `README.md`, `baseline-sample/rollouts/rollouts.py`, `learnings/INVENTORY.md`, `learnings/LAYOUT.md`, `pipeline/judged_eval.py`, `pipeline/profiles/full.toml`, `pipeline/profiles/smoke.toml`, `pipeline/sharded.py`, `pipeline/stages.py`, `tests/test_abc_halo_eval.py`
- `experiments/frontier/astra/v6c`: `learnings/INVENTORY.md`
- `experiments/gemma-rl/contamination.py`: `learnings/INVENTORY.md`
- `experiments/gemma-rl/curves.py`: `learnings/INVENTORY.md`
- `experiments/gemma-rl/gemma-rl-8x.sky.yaml`: `learnings/INVENTORY.md`
- `experiments/gemma-rl/gemma-rl.sky.yaml`: `learnings/INVENTORY.md`
- `experiments/gemma-rl/run.sh`: `configs/grpo-gemma4-rl.yaml`, `experiments/gemma-rl/gemma-rl-8x.sky.yaml`, `experiments/gemma-rl/gemma-rl.sky.yaml`, `learnings/INVENTORY.md`
- `experiments/gemma-rl/variance.py`: `learnings/INVENTORY.md`
- `experiments/gemma-v6c/compare.py`: `learnings/INVENTORY.md`
- `experiments/gemma-v6d/analyze.py`: `learnings/INVENTORY.md`
- `experiments/gemma-v6d/verify_mix.py`: `learnings/INVENTORY.md`
- `experiments/gemma-v6e/analyze.py`: `learnings/INVENTORY.md`
- `experiments/gemma-v6e/gemma-v6e.sky.yaml`: `learnings/INVENTORY.md`
- `experiments/gemma-warm/build.sh`: `baseline-sample/warmstart/run.sh`, `learnings/INVENTORY.md`
- `experiments/gemma-warm/deploy_table.py`: `learnings/INVENTORY.md`
- `experiments/gemma-warm/gemma-warm.sky.yaml`: `learnings/INVENTORY.md`
- `experiments/gemma-warm/link_rows.py`: `experiments/gemma-warm/build.sh`, `infra/sft/count_tokens.py`, `learnings/INVENTORY.md`
- `experiments/gemma-warm/run.sh`: `experiments/gemma-v6e/gemma-v6e.sky.yaml`, `experiments/gemma-warm/gemma-warm.sky.yaml`, `learnings/INVENTORY.md`
- `experiments/grpo-pilot/analyze.py`: `baseline-sample/warmstart/analyze.py`, `learnings/INVENTORY.md`
- `experiments/grpo-pilot/train_config.py`: `experiments/gemma-rl/run.sh`, `learnings/INVENTORY.md`
- `experiments/smoke27/models.sh`: `configs/sft-image-lora.yaml`, `experiments/gemma-warm/build.sh`, `experiments/gemma-warm/run.sh`, `learnings/INVENTORY.md`
- `general_check`: `experiments/gemma-warm/run.sh`, `learnings/INVENTORY.md`, `learnings/LAYOUT.md`, `learnings/PHASE2.md`
- `infra/sft/build_v6b.sh`: `infra/sft/teacher_v7_repro.sh`, `learnings/INVENTORY.md`
- `infra/sft/build_v7.sh`: `infra/sft/teacher_v7.sh`, `infra/sft/teacher_v7_repro.sh`, `learnings/INVENTORY.md`
- `infra/sft/check_sft_config.py`: `README.md`, `learnings/INVENTORY.md`, `pipeline/stages.py`
- `infra/sft/compare_records.py`: `README.md`, `infra/sft/teacher_v7_repro.sh`, `infra/sft/teacher_v7w2.sh`
- `infra/sft/count_tokens.py`: `infra/sft/build_v7.sh`, `infra/sft/pinned_code.sh`, `infra/sft/teacher_v6.sh`, `infra/sft/teacher_v7w2.sh`, `learnings/INVENTORY.md`
- `infra/sft/inspect_labels.py`: `README.md`, `learnings/INVENTORY.md`
- `infra/sft/mix_rows.py`: `README.md`, `infra/sft/build_v6b.sh`, `learnings/INVENTORY.md`
- `infra/sft/pinned_code.sh`: `README.md`, `infra/sft/teacher_v7_repro.sh`, `infra/sft/teacher_v7w2.sh`
- `infra/sft/relocate_rows.py`: `README.md`, `baseline-sample/warmstart/run.sh`, `configs/sft-teacher-qwen3.5-9b.yaml`, `experiments/gemma-warm/link_rows.py`, `experiments/gemma-warm/run.sh`, `learnings/INVENTORY.md`, `packages/abc-rl/src/abc_rl/adapters/sft_abc_code.py`, `scripts/make_teacher_dataset.py`
- `infra/sft/render_c3.sh`: `README.md`, `learnings/INVENTORY.md`
- `infra/sft/teacher_v4.sh`: `README.md`, `learnings/INVENTORY.md`, `learnings/teacher-data.md`
- `infra/sft/teacher_v5.sh`: `README.md`, `learnings/INVENTORY.md`
- `infra/sft/teacher_v6.sh`: `README.md`, `infra/sft/pinned_code.sh`, `infra/sft/teacher_v7.sh`, `infra/sft/teacher_v7w2.sh`, `learnings/INVENTORY.md`
- `infra/sft/teacher_v7.sh`: `infra/sft/teacher_v7_repro.sh`, `learnings/INVENTORY.md`
- `infra/sft/teacher_v7_repro.sh`: `README.md`
- `infra/sft/teacher_v7w2.sh`: `README.md`
- `pipeline/gl_debs.json`: `README.md`, `learnings/INVENTORY.md`
- `pipeline/judged_eval.py`: `README.md`, `infra/sft/teacher_v7_repro.sh`, `learnings/INVENTORY.md`, `learnings/PHASE2.md`, `learnings/infrastructure.md`, `run.py`
- `pipeline/sharded.py`: `learnings/INVENTORY.md`, `pipeline/profiles/smoke.toml`
- `scripts/check_config.py`: `README.md`, `configs/grpo-abc-image-smoke.yaml`, `configs/grpo-abc-text-smoke.yaml`, `configs/grpo-abc-text.yaml`, `learnings/INVENTORY.md`, `pipeline/stages.py`
- `scripts/check_repo_limits.py`: `README.md`, `learnings/INVENTORY.md`, `learnings/PHASE2.md`, `learnings/process.md`
- `scripts/install_runtime.sh`: `README.md`, `configs/grpo-abc-image-smoke.yaml`, `configs/grpo-abc-text-smoke.yaml`, `configs/grpo-abc-text.yaml`, `infra/sky/halo_container.sh`, `learnings/INVENTORY.md`, `packages/abc-halo-env/src/abc_halo/environment.py`, `train_abc_grpo.py`
- `scripts/make_dataset.py`: `README.md`, `baseline-sample/signal/configs/signal-v2-frozen.yaml`, `baseline-sample/signal/configs/signal-v3.yaml`, `baseline-sample/warmstart/run.sh`, `configs/grpo-abc-image-smoke.yaml`, `configs/grpo-abc-text-smoke.yaml`, `configs/grpo-abc-text.yaml`, `configs/signal-v3-cap20.yaml`, `experiments/gemma-rl/run.sh`, `infra/sft/teacher_v4.sh`, `infra/sft/teacher_v5.sh`, `learnings/INVENTORY.md`, `pipeline/judged_eval.py`, `pipeline/stages.py`, `scripts/make_teacher_dataset.py`, `tests/test_reset_rows.py`
- `scripts/make_reset_states.py`: `README.md`, `learnings/INVENTORY.md`, `pipeline/stages.py`
- `scripts/make_teacher_dataset.py`: `README.md`, `configs/sft-teacher-qwen3.5-9b.yaml`, `infra/sft/build_v6b.sh`, `infra/sft/build_v7.sh`, `infra/sft/pinned_code.sh`, `infra/sft/render_c3.sh`, `infra/sft/teacher_v4.sh`, `infra/sft/teacher_v5.sh`, `infra/sft/teacher_v6.sh`, `learnings/INVENTORY.md`, `learnings/teacher-data.md`, `pipeline/stages.py`
- `train_abc_grpo.py`: `README.md`, `configs/grpo-abc-image-smoke.yaml`, `configs/grpo-abc-text-smoke.yaml`, `configs/grpo-abc-text.yaml`, `experiments/gemma-rl/run.sh`, `learnings/INVENTORY.md`, `learnings/LAYOUT.md`, `pipeline/stages.py`

Paths built in code (not visible as strings; found by reading each `sys.path` / `importlib` / `parents[n]` use):

- `train_abc_grpo.py`, `eval_abc.py`: `Path(__file__).resolve().parents[1]` is the Halo checkout root; `parents[2]` after the move.
- `scripts/check_config.py` (`parents[2]`), `infra/sft/check_sft_config.py` and `inspect_labels.py` (`parents[3]`): the Halo root; recount after the move.
- `experiments/gemma-v6c/compare.py` → `parents[1]/gemma-warm/deploy_table.py`; `gemma-v6d/analyze.py` → `parents[1]/gemma-v6c/compare.py`; `gemma-v6e/analyze.py` → `parents[1]/gemma-v6d/analyze.py`; `gemma-warm/deploy_table.py` → `parents[2]/baseline-sample/warmstart/analyze.py`; `baseline-sample/warmstart/analyze.py` → `parents[2]/experiments/grpo-pilot/analyze.py`. The whole chain lands in `evaluation/analysis/`, so the five lookups become sibling imports (tier B: one module).
- `experiments/gemma-rl/contamination.py` → `parents[2]/scripts` (loads `make_dataset.py`); becomes a sibling in `dataset/`.
- `experiments/frontier/astra/v6c/intake.py` → `parents[4]/scripts`; `verify_labels.py` → `ROOT.parent`: recount under `dataset/curate/`.
- `packages/abc-rl/tests/test_fast_equivalence.py` → `parents[3]/benchmarks/bench_sim.py`: becomes `parents[0]/bench_sim.py`.
- `packages/abc-rl/tests/test_rungs_dataset.py` → `parents[3]/scripts/make_dataset.py`; `tests/test_make_dataset.py`, `test_teacher_dataset.py`, `test_reset_rows.py` → `parents[1]/scripts/...`; `tests/test_pipeline.py` → `_ABC_HALO / 'scripts'`: point them at `dataset/`.
- `tests/test_judged_eval_contract.py` and `run.py` import `pipeline.judged_eval`: becomes `evaluation.judged_eval`; `judged_eval.py` imports `pipeline.fetch_abc` (stays) and `pipeline.sharded` (moves with it).
- `pipeline/stages.py`: subprocess paths to `scripts/make_*.py`, `train_abc_grpo.py`, `eval_abc.py`, `infra/sft/check_sft_config.py`, `scripts/check_config.py`.
- `pipeline/profiles/*.toml`: `configs/...` and `baseline-sample/signal/configs/...` strings.
- `infra/sky/halo_container.sh`: an inline copy of `install_runtime.sh`; make it call `infra/install_runtime.sh`.

## The ABC-recordings-to-code conversion (dropped, user decision Dec 7)

- **Who imports `abc_rl.traj2code`:** `scripts/make_traj_dataset.py`, `tests/test_traj_dataset.py` and `packages/abc-rl/tests/test_traj2code.py`, all DROP. Nothing in the teacher, the env, the eval or the pipeline imports a symbol from it, so no function has to move. `abc_rl/teacher/replay_verify.py` only names it in its docstring (an earlier version of this plan said it imported it; it does not).
- **What stays:** `teacher/replay_verify.py` and `make_teacher_dataset.py replay`. They replay any recorded full-task episode with the detector off and add a verify turn; besides traj-v2 they produced `teacher-v6b-v5/traj` (teacher-v5's own successful full episodes), which is in v6c and in v6e's stage 2b (REVIEW-3: v6b-v5 rows kept). Edit their prose (`replay_verify.py` docstring; `make_teacher_dataset.py` docstrings at the `replay` command, `_REAL_ATTEMPT` and the contamination comment). Keep the literal values `metadata["source"] = "traj-v2"` and `tags.origin = "traj-v2-replay"`: they are written into the published v6b-v5 records, and changing them makes `compare_records.py` report every regenerated record as different. Say so on the dataset card.
- **`infra/sft/teacher_v6.sh`:** its `traj` stage is the replay stage; rename `TRAJ_SRC`/`TRAJ_LIST` to `REPLAY_SRC`/`REPLAY_LIST`, describe it as replaying teacher-v5 episodes, and drop `traj` from the `STAGES` and `RENDER_STAGES` defaults. The `teacher-v6/traj` run (traj-v2 input) is no longer reproducible and is not needed. The exact `REPLAY_SRC` / list that produced `teacher-v6b-v5/traj` is in no committed script (Board `[teacher] v6b item 3 done` says only "replayed under v6's stop"): the teacher agent writes it down.
- **`infra/sft/build_v6b.sh`:** drop `traj` from `for s in scratch goal bottle student traj` (the `v6-traj` source); keep `EXTRA=... v6b-v5:teacher-v6b-v5/traj`. `build_v7.sh`'s header ("traj ... rows kept"): edit.
- **Stage-2b code (`dataset/curate/`, v6e only):** `common.py` `STAGES` drops `traj`; `sources.py` drops `v6-traj`; `restore_traj.py` drops the `row["mix_tag"] == "v6-traj"` clause; `revise.py` `{"v6-traj", "v6b-v5"}` becomes `{"v6b-v5"}`. Keep `detect_backward_probe`: it audits every source for back-solved probes, not only v6-traj.
- **Acceptance:** stage 2b excluded every v6-traj row (REVIEW-2: 0 of 1,080 train rows kept), so the rebuild without that source must reproduce the published pair byte for byte (sha256 in `runs/frontier-astra/v6c/stage2b/uploaded.json`). If it does not, keep `v6-traj` as an excluded input read from its published rows (data only, no converter code) and record the difference.
- **Not affected:** w1's mix has no traj rows (`experiments/gemma-warm/README.md`, mix table). The README's traj-v1/v2 sections ("Demonstrations from ABC trajectories", the `traj` stage bullet, the contents line) go with the rewrite to one page; `baseline-sample/warmstart/split_rows.py`'s docstring mention is edited when it moves.

## Pointers that dangle after the drops

Files that survive and name a path that goes. Edit the text (a docstring, an error message, a comment).

- `README.md` → `baseline-sample/README.md`, `baseline-sample/depth/README.md`, `baseline-sample/resets`, `baseline-sample/resets/README.md`, `baseline-sample/resets/audit`, `baseline-sample/resets/yield-seeds0-9.json` …
- `baseline-sample/signal/configs/signal-v2-frozen.yaml` → `baseline-sample/signal/README.md`
- `baseline-sample/signal/configs/signal-v3.yaml` → `baseline-sample/signal/README.md`
- `baseline-sample/warmstart/analyze.py` → `baseline-sample/warmstart/results/main.json`
- `baseline-sample/warmstart/run.sh` → `baseline-sample/percept`, `baseline-sample/resets/rows/study.jsonl`, `configs/grpo-pilot-9b-reach.yaml`, `configs/sft-warmstart-mix-qwen3.5-9b.yaml`, `configs/sft-warmstart-qwen3.5-9b.yaml`
- `configs/grpo-gemma4-rl.yaml` → `experiments/gemma-rl/README.md`
- `configs/signal-v3-cap20.yaml` → `baseline-sample/signal/README.md`
- `eval_abc.py` → `scripts/eval_abc.sh`
- `experiments/gemma-v6e/gemma-v6e.sky.yaml` → `experiments/frontier/astra/v6c/STAGE-1.md`
- `experiments/gemma-warm/gemma-warm.sky.yaml` → `experiments/smoke27/README.md`
- `experiments/gemma-warm/run.sh` → `baseline-sample/percept`
- `general_check/README.md` → `general_check/general.sky.yaml`
- `infra/sft/build_v6b.sh` → `experiments/gemma-v6`
- `learnings/INVENTORY.md` → `baseline-sample/README.md`, `baseline-sample/candidates.json`, `baseline-sample/depth/README.md`, `baseline-sample/depth/bench_latency.py`, `baseline-sample/depth/capture.py`, `baseline-sample/depth/evaluate.py` …
- `learnings/PHASE2.md` → `baseline-sample/bigbase/results`, `baseline-sample/depth/images`, `baseline-sample/depth/results`, `baseline-sample/percept/used_pairs.json`, `baseline-sample/probe/results`, `baseline-sample/reasoning/results` …
- `learnings/base-model.md` → `baseline-sample/bigbase/README.md`, `baseline-sample/probe`, `baseline-sample/reasoning/README.md`, `experiments/gemma-warm/README.md`
- `learnings/harness-contract.md` → `baseline-sample/depth/README.md`, `baseline-sample/signal/README.md`, `experiments/gemma-v6/README.md`, `experiments/gemma-warm/README.md`
- `learnings/history-strip-paths.txt` → `baseline-sample/bigbase/results`, `baseline-sample/depth/images`, `baseline-sample/depth/results`, `baseline-sample/percept/used_pairs.json`, `baseline-sample/probe/results`, `baseline-sample/reasoning/results` …
- `learnings/infrastructure.md` → `configs/grpo-pilot-9b-reach.yaml`, `experiments/gemma-grpo/README.md`, `experiments/gemma-v6/README.md`, `experiments/gemma-v6c/README.md`, `experiments/gemma-warm/README.md`
- `learnings/results.md` → `configs/grpo-pilot-9b-reach.yaml`, `experiments/gemma-rl/README.md`, `experiments/gemma-v6/README.md`, `experiments/gemma-v6c/README.md`, `experiments/gemma-v6c/results/compare.md`, `experiments/gemma-v6d/results/analysis.md` …
- `learnings/rl.md` → `experiments/gemma-grpo/README.md`, `experiments/gemma-rl/README.md`
- `learnings/teacher-data.md` → `experiments/frontier/astra/v6c/STAGE-2B.md`, `experiments/gemma-v6/README.md`, `experiments/gemma-v6c/README.md`, `experiments/gemma-v6d/README.md`, `experiments/gemma-warm/README.md`
- `packages/abc-harness/src/abc_harness/markers.py` → `baseline-sample/signal/marker_check.py`
- `packages/abc-rl/README.md` → `scripts/fetch_abc.sh`
- `packages/abc-rl/src/abc_rl/adapters/bridge.py` → `scripts/bridge_wait.py`
- `packages/abc-rl/src/abc_rl/depth/sources.py` → `baseline-sample/depth/README.md`, `baseline-sample/depth/fit_noise.py`
- `packages/abc-rl/src/abc_rl/upstream.py` → `scripts/fetch_abc.sh`
- `pipeline/judged_eval.py` → `configs/grpo-pilot-9b-reach.yaml`
- `pipeline/profiles/full.toml` → `configs/grpo-pilot-9b-reach.yaml`, `configs/sft-warmstart-qwen3.5-9b.yaml`
- `pipeline/profiles/smoke-gpu.toml` → `infra/sky/train-h100x2.sky.yaml`
- `scripts/install_runtime.sh` → `scripts/fetch_abc.sh`
- `tests/test_judged_eval_contract.py` → `configs/grpo-pilot-9b-reach.yaml`
- `tests/test_reset_rows.py` → `baseline-sample/resets`
