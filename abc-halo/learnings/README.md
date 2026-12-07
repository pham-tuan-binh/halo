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
| [LAYOUT.md](LAYOUT.md) | The target structure of `abc-halo/`, and what lives outside the repository |
| [INVENTORY.md](INVENTORY.md), [inventory.tsv](inventory.tsv) | Every tracked path under `abc-halo/` with size, verdict and reason |
| [PHASE2.md](PHASE2.md) | The ordered procedure that builds the clean submission branch |

## Sources

Numbers come from three places. A lesson names the exact file or post next to each number.

- Result files and READMEs in this repository, under `abc-halo/experiments/*` and `abc-halo/baseline-sample/*`.
  Phase 2 deletes most of them from the tree; the READMEs and small result tables stay in the history of
  `work`, while the raw records are stripped from every commit and kept only in a local backup bundle.
- The Board: `docs/COORDINATION.md` in the team's outer workspace (not in this repository). Posts are cited by
  their heading, for example "Board, `[smoke27] v6c TRAINING DONE`".
- The ledger: `docs/EXPERIMENTS.md` in the same outer workspace, cited by question number (Q1 to Q20).

Where two sources disagree, the lesson says so.

## Where this folder may live

Halo's `CLAUDE.md` allows markdown only in `agent-docs/`, `human-docs/`, `skills/`, the root GitHub files and
`competition/`, and says to create no `.md` elsewhere. `AGENTS.md` changes only the contribution gate, signed
commits, the size limit and who approves sensitive paths; it does not exempt a participant's folder. So by the
letter of the rules, `abc-halo/learnings/*.md` is not allowed, and neither are the 52 `.md` files already under
`abc-halo/`. The files were written here on `work` because the cleanup brief asked for this path. [PHASE2.md](PHASE2.md)
lists the choice the lead has to make for the submission branch.
