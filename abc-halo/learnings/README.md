# Learnings

What we tried on this project, what happened and the rule we follow now. Read this folder before you start an
experiment, a data stage or a cloud job. Each lesson has the same four parts: what we tried, what happened (with
the measured numbers and where they come from), why, and the rule.

| File | Covers |
|---|---|
| [results.md](results.md) | One table: every evaluated adapter, its setting, numbers, intervals and source |
| [base-model.md](base-model.md) | Picking the base model: pointing probe, closed-loop base rollouts, reasoning on or off |
| [harness-contract.md](harness-contract.md) | The rollout contract: unaided profile, no success detector, no turn count, cap 20, images kept, depth and aids |
| [rl.md](rl.md) | Why GRPO did not move from base or from the 9B warm start, and what made the Gemma control work |
| [teacher-data.md](teacher-data.md) | The scripted teacher's data: blind corrections, stops, give-ups, v6 to v6e, wrist views, selection filters, the dropped recordings-to-code conversion, camera prior |
| [infrastructure.md](infrastructure.md) | Spot VMs, autostop, egress, Arrow overflow, bash traps, Gemma memory, serving, the judged eval's contract |
| [process.md](process.md) | How the team worked: VMs left up, budget overruns, silent filters, lost per-item files, one home per number |
| [selfwin.md](selfwin.md) | Self-training on the RL model's own wins: what it gained, what deployment mode costs, failed tries |
| [results-final.md](results-final.md) | The reported conditions through RL step 70, each number with its interval and source |
| [repository.md](repository.md) | The layout of `abc-halo/`, what left the tip and where its lesson is, the history rewrite as run |

## Sources

Numbers come from three places. A lesson names the exact file or post next to each number.

- Result files in this repository under `abc-halo/results/`, and files of the removed studies, cited by the path
  they had (`abc-halo/experiments/*`, `abc-halo/baseline-sample/*`). Those are in git history; the raw records
  among them were stripped from every commit ([repository.md](repository.md)).
- The Board: `docs/COORDINATION.md` in the team's outer workspace (not in this repository). Posts are cited by
  their heading, for example "Board, `[smoke27] v6c TRAINING DONE`".
- The ledger: `docs/EXPERIMENTS.md` in the same outer workspace, cited by question number (Q1 to Q20).

Where two sources disagree, the lesson says so.

## Where this folder may live

Halo's `CLAUDE.md` allows markdown only in `agent-docs/`, `human-docs/`, `skills/`, the root GitHub files and
`competition/`. This folder and `abc-halo/README.md` are the entry's own documents and stay by the lead's decision.
