# How we work

## 1. No agent ends its turn with a VM up

- **Reported:** agents ended turns with VMs still running (the lead's cleanup brief), and one VM went down with
  its adapters on it because work ran outside a SkyPilot job ([infrastructure.md](infrastructure.md#autostop-counts-jobs-not-ssh-sessions)).
- **Rule:** every launch uses `-i 20 --down` (or a managed job); every final post ends with the `sky status`
  result ("no VM of mine is up") and the spend at catalogue prices.

## 2. Budgets are caps, stated before they are crossed

- **Happened:** OpenRouter stopped at $12.15 against a $12 cap (Board `[pilot] OpenRouter spend stopped`); the 8x
  GRPO smoke cost about $108 against a $60 cap (Board `[gemma-grpo] 8x smoke DONE`); egress of $8-12 was not in
  any plan (Board `[teacher] v7mix uploaded`).
- **Rule:** post the projection from a measured step time before launching; say before exceeding a cap, not after;
  include egress and idle time in the projection.

## 3. Filters are audited for what they remove

- **Happened:** three times a filter silently removed what mattered: v6's length limit dropped every 12-20-turn
  episode; v6's 8 % failure share, applied per stage, piled give-ups into full tasks; the six-check rule removed
  153 of the recoveries stage 2b was built for ([teacher-data.md](teacher-data.md)).
- **Rule:** a data stage prints, for its target behaviour, the count after every filter, and the removals by rung,
  family and length; the reviewer reads that table before the stage is accepted.

## 4. Compare paired, on fixed rows, at the deployment setting

- **Happened:** decisions that held up were made on paired differences over the same fixed rows (v6c's
  recommendation of w1; v6d rejected). The training curve misled once (the RL control's reward fell while the
  policy improved at T 0.7), and first judged runs differed from re-runs by about a point.
- **Rule:** an adapter is chosen on paired fixed-row results in deployment mode at cap 20, T 0.7, with intervals,
  plus the judged eval; the selection rule in the ledger (held-out transfer, tuned minus base) still applies.
  Keep every per-item result file.

## 5. Positive control before a long run

- **Happened:** the GRPO pilot ran 50 and 37 steps without one and could not tell a broken setup from a slow one;
  the Gemma control's 40 steps showed the setup valid first ([rl.md](rl.md)).
- **Rule:** a short run with a pass criterion fixed in advance precedes every long run.

## 6. Commit summaries, never raw records

- **Happened:** raw episodes, probe answers and rollouts were committed before the size freeze; history since
  `base_commit` reached 91.6 MB against our own 90 MB alarm (`pipeline/check_repo_limits.py`), which a later
  deletion cannot undo (Board `lead — REPO SIZE FREEZE`).
- **Rule:** no data file over 200 KB, no trajectories, images or logs in git; raw results go under the
  git-ignored `runs/` and to the HuggingFace Hub; run `check_repo_limits.py` before every push.

## 7. One home per number

- **Happened:** the same result appears in a README, a results table and a Board post, sometimes with a different
  bootstrap interval ([results.md](results.md) lists the disagreements).
- **Rule:** [results.md](results.md) is the one table; a new result is added there with its source file, and other
  pages link to it.

## 8. A change to the eval contract is announced, versioned and tested

- **Happened:** the judged eval kept the pilot contract as its default for days after contract v3 became the
  training contract ([infrastructure.md](infrastructure.md#the-judged-evals-default-contract-was-the-old-one)).
- **Rule:** contracts live in `configs/` under a versioned name; the judged default is pinned by a test; a number
  without its contract and temperature is not reported.
