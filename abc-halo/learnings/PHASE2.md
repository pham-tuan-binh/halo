# Phase 2: restructure, then strip the history

The destructive phase, run by one agent when no job uses the working tree. Order: **(A) the layout moves and
deletions land as normal commits on `work`, (B) a local backup bundle, (C) the history rewrite that strips the
raw records from every commit, (D) verification, (E) the force-push to the private copy, (F) telling the other
agents.** The public push comes later and only on the participant's word.

## Why a rewrite, and what it must keep

`python3 abc-halo/scripts/check_repo_limits.py` fails: blobs added since `base_commit` total 99,816,741 bytes on
Dec 9 at f85b7ad4 (381 commits; 96,292,489 on Dec 7), under a decimal 100 MB by 183,259 bytes
(91.8 MiB; 96,009,690 at the first measurement) against our 90 MB alarm and the competition's 100 MB, and deleting files does not shrink
history. `AGENTS.md` says not to rewrite the participant's branch; the organisers have since allowed a rewrite for
size as long as the history still shows the development toward the final commit (the participant's question, as
relayed by the lead). Per `AGENTS.md`, the newer announcement wins. **Save the organisers' reply (date, sender,
wording) in the outer workspace (`docs/`) before step C**, so the rewrite can be justified if a judge asks.

The rewrite keeps every commit since `base_commit` (310 at `a68bc1d8` plus this folder's commits, linear, no merges), in order, with
its message, author, committer and both dates, and removes only the paths in
[history-strip-paths.txt](history-strip-paths.txt) from every commit:

| Stripped path (every commit) | Bytes in history | Blobs |
|---|---|---|
| `abc-halo/baseline-sample/rollouts/results/` | 32,328,314 | 58 |
| `abc-halo/baseline-sample/probe/results/` | 31,749,718 | 34 |
| `abc-halo/baseline-sample/signal/results/` | 11,238,505 | 37 |
| `abc-halo/baseline-sample/depth/results/` | 1,905,762 | 6 |
| `abc-halo/baseline-sample/resets/rows/` | 863,242 | 4 |
| `abc-halo/baseline-sample/depth/images/` | 577,643 | 5 |
| `abc-halo/baseline-sample/warmstart/results/` | 335,346 | 48 |
| `abc-halo/baseline-sample/signal/rows/` | 200,589 | 4 |
| `abc-halo/baseline-sample/percept/used_pairs.json` | 161,261 | 1 |
| `abc-halo/baseline-sample/bigbase/results/` | 158,932 | 3 |
| `abc-halo/baseline-sample/reasoning/results/` | 111,430 | 2 |
| `abc-halo/baseline-sample/resets/results/` | 77,131 | 5 |
| `abc-halo/baseline-sample/resets/audit/` | 68,742 | 2 |
| `abc-halo/baseline-sample/traj2code/manifest.json` | 47,006 | 2 |
| **Total** | **79,823,621 (79.82 MB)** | **211** |

Measured from `git rev-list --objects <base_commit>..work` on Dec 7 (one path per blob; an earlier version of this
table said 221 blobs, a count from a draft list that still held five small `experiments/` files). These are the raw
records of the base-model studies: every one of them is CONDENSE or DROP in [INVENTORY.md](INVENTORY.md), so
step A removes them from the tip anyway. The dropped ABC-recordings-to-code converter (`abc_rl/traj2code/`,
`make_traj_dataset.py`) is code: it leaves the tip in step A3 and stays in history as part of the development record. Code, configs, READMEs and the small result summaries of `experiments/` stay in
history: they are the development record. Nothing under `halo/`, `scripts/`, `tests/`, `agent-docs/`,
`human-docs/` or `competition/` is touched.

**Expected size after:** measured in the Dec 9 rehearsal below: **19,996,860 bytes** of history since `base_commit`, plus what steps A1-A6 add
(moved files are the same blobs; edits and the learnings files add well under 1 MB). Largest remaining blob:
`agent-docs/reference/configuration-reference.md`, 187,464 bytes; nothing over 200 KB, nothing near 10 MB.

**Why a path list and not `--strip-blobs-bigger-than`:** a 200 KB threshold would strip the same blobs today, but
Halo's own `configuration-reference.md` (187 KB, a file our patch edits) sits 13 KB under it; a threshold would
delete it from every commit as soon as one edit grows it. The path list names what goes.

## Prerequisites

- No job uses this working tree (`abc-halo/experiments/gemma-v6e`, `gemma-warm/run.sh`, `gemma-rl`,
  `pipeline/judged_eval.py`, `infra/sft`, `general_check`, `packages/*`). Running SkyPilot jobs carry their own
  synced copy and are not affected by a rewrite, but their records name old commit hashes (step F).
- Every agent has pushed or handed over its commits and stops committing until step F. Note the tip:
  `OLD=$(git rev-parse work)`, and check `git rev-parse origin/work` equals it.
- The lead's decisions below are made: the final adapter (w1 or v6e), whether a GRPO stage is in the recipe, the
  markdown location, the two kept data files.
- Tools: `git filter-repo` is installed on this host (`git filter-repo --version` → `a40bce548d2c`, at
  `~/.local/share/mise/installs/python/latest/bin/git-filter-repo`). It runs on the host, never in the Halo
  image. On another host: `pipx install git-filter-repo`, or `uv tool install git-filter-repo`, or download the
  single script `git-filter-repo` from its GitHub repository onto `PATH` (Python 3.6+). Docker is present for the
  secret scan.
- Disk: the full bundle is about the size of `.git` (109 MB); this disk has 25 GB free (95 % used): check `df -h`
  first.

## A. The restructure, as normal commits on `work`

Work in the shared checkout on `work`. One commit per step, each with the tests below passing, so the history
shows the restructure too. `B=$(sed -n 's/^base_commit: "\(.*\)"$/\1/p' competition/submission.yaml)`.

1. **Moves, no content change.** `git mv` every MOVE row of [inventory.tsv](inventory.tsv) for the chosen adapter
   (filter on `depends_on`): a script reads the TSV and runs `git mv <path> <destination>` (create parent
   directories first). Commit: "Restructure abc-halo: dataset/, train/, evaluation/ (moves only)".
2. **Fix paths and imports.** Every entry under "References a MOVE breaks" and "Paths built in code" in
   [INVENTORY.md](INVENTORY.md): `parents[n]` counts, `sys.path` inserts, `spec_from_file_location` paths, script
   paths in `pipeline/stages.py` and `pipeline/profiles/*.toml`, `run.py`'s import of the judged eval, the
   `signal-v3-cap20.yaml` comment, the sky task `run:` lines. Then grep the tree for every old path; the only
   hits allowed are in `learnings/`. Make `infra/sky/halo_container.sh` call `infra/install_runtime.sh`.
3. **Deletions.** `git rm -r` every CONDENSE, DROP and OUTSIDE row, after copying `space/` to its own Space repo
   working copy (outside this repository; not published) and `experiments/frontier/astra/v6c/STAGE-2B.md` to the
   v6e dataset card draft (if v6e). Edit the dangling pointers listed in INVENTORY.md. Remove judged_eval's
   `--pilot-contract` and its test case together with `configs/grpo-pilot-9b-reach.yaml`.
   **The ABC-recordings-to-code converter** (user decision, Dec 7): `git rm -r packages/abc-rl/src/abc_rl/traj2code
   packages/abc-rl/tests/test_traj2code.py scripts/make_traj_dataset.py tests/test_traj_dataset.py
   baseline-sample/traj2code`; no symbol has to move (nothing kept imports it). Then the edits listed in
   INVENTORY.md, "The ABC-recordings-to-code conversion": prose in `teacher/replay_verify.py` and
   `make_teacher_dataset.py` (keep the `traj-v2` label values written into published records), the replay stage
   of `dataset/teacher/teacher_v6.sh`, the `v6-traj` source out of `build_v6b.sh` and out of `dataset/curate/`
   (`common.py`, `sources.py`, `restore_traj.py`, `revise.py`). If v6e is final, rebuild stage 2b and compare the
   train / validation sha256 with `runs/frontier-astra/v6c/stage2b/uploaded.json`; a difference means keeping
   `v6-traj` as an excluded input read from its published rows. `grep -rn "traj2code\|make_traj_dataset\|v6-traj"
   abc-halo` then hits only `learnings/` and the record labels.
4. **The final recipe in the runner.** Rewrite `pipeline/profiles/full.toml` for Gemma-4-26B-A4B (sft stage =
   `train/sft.sh` with `configs/sft-image-lora.yaml`; grpo stage only if chosen; eval contract
   `configs/signal-v3-cap20.yaml`); add `run.py data --recipe <w1|v6e>` calling `dataset/recipes/<name>.sh`. For
   v6e, the v7 / v7w / v7w2 stages already have one-command regeneration (`teacher_v7_repro.sh`,
   `teacher_v7w2.sh`, `pinned_code.sh`, `compare_records.py`, commit a68bc1d8): they check out the code of the
   commit that published each stage in a git worktree (57d0ad21, 6518d906, 8093accc). Those hashes change in
   step C; step C2 re-pins them.
5. **The README.** Rewrite `abc-halo/README.md` to one page; place it and `learnings/` per the markdown decision.
6. **Checks (each must pass before the commit of steps 2-5):**
   - fast tests on the host: `cd abc-halo && uv run pytest` (the README records 381 passed, 2 skipped, 50 deselected);
   - Halo-side tests: `.venv-halo/bin/python -m pytest -p no:cacheprovider tests` on the host's CPU venv, and in
     the image `whitehalo shell -- bash -lc "pytest -m cpu tests/cpu/grpo/test_env_image_rows.py
     tests/cpu/environments/test_image_observations.py && pytest -m cpu tests/cpu/conventions"` from the
     checkout root (our `halo/**` patch and its conventions);
   - `ruff check abc-halo` and `ruff format --check abc-halo`;
   - `python3 abc-halo/pipeline/check_config.py configs/grpo-gemma4-rl.yaml` (if GRPO) and
     `pipeline/check_sft_config.py configs/sft-image-lora.yaml` rendered for Gemma (`train/models.sh`);
   - a dry run of each entry point: `run.py smoke` (CPU, fake backend, stub server: expect
     `stage=<name> status=ok` for every stage), `run.py data --recipe <name>` on a 2-row slice,
     `bash abc-halo/train/sft.sh prep` with `ROWS_FILE` pointing at 16 rows, `run.py judged-eval --help` and
     `run.py judged-eval --model ... --base-url http://127.0.0.1:<stub>` against `pipeline/stub_server.py`;
   - `scripts/docs/check_links.sh` if any `agent-docs/`, `human-docs/` or `competition/` page changed;
   - `git diff --cached` read for secrets before every commit; no file over 200 KB in the commit.

Push each step to `origin/work` as usual (the App records it). Step A leaves the tip clean; history still fails
the limit until step C.

## B. Backup bundle (local only, never pushed)

```bash
mkdir -p ~/halo-private-backups
OLD=$(git rev-parse work)
git bundle create ~/halo-private-backups/work-pre-rewrite-$OLD.bundle work
git bundle verify ~/halo-private-backups/work-pre-rewrite-$OLD.bundle
git -C ~/halo-private-backups init -q restore-test && git -C ~/halo-private-backups/restore-test \
    fetch -q ../work-pre-rewrite-$OLD.bundle work:work && git -C ~/halo-private-backups/restore-test rev-parse work
```

The last command must print `$OLD`. A bundle, not a backup branch: every pushed branch is copied and counted by
the App (50-branch cap) and would carry the 96 MB history back. Also keep a second copy of the bundle off this
disk.

## C. The rewrite (in a separate clone, never in the shared checkout)

```bash
R=~/halo-rewrite && rm -rf "$R"
git clone --no-local --single-branch --branch work /home/binh/workspace/white-circle-hack/halo-private "$R"
cd "$R"
B=$(sed -n 's/^base_commit: "\(.*\)"$/\1/p' competition/submission.yaml)
OLD=$(git rev-parse work)
git log --format='%an%x09%ae%x09%ad%x09%cn%x09%ce%x09%cd' "$B"..work > ~/halo-private-backups/meta-before.tsv
git filter-repo --refs "$B..work" --invert-paths \
    --paths-from-file abc-halo/learnings/history-strip-paths.txt \
    --prune-empty never --prune-degenerate never --force
cp .git/filter-repo/commit-map ~/halo-private-backups/commit-map-$OLD.txt
```

- **`--refs "$B..work"`, never `--refs work`.** Halo's own commits up to `base_commit` are SSH-signed, and
  filter-repo drops signatures by default: with `--refs work` it rewrote Halo's history too, `base_commit` stopped
  being an ancestor and the branch counted 585 commits instead of 381 (rehearsal, Dec 9). The range rewrites only
  our commits, which are unsigned, and leaves `base_commit` and everything before it byte-identical.
- `--prune-empty never` keeps commits that only added stripped data (they become empty commits with their
  messages); `--prune-degenerate never` keeps every commit's place in the order. Tested on a scratch repository
  (Dec 7): a data-only commit stayed, author and committer dates and names were unchanged, the base commit kept its
  hash, and a short hash quoted in a later message was rewritten to the new hash.
- filter-repo rewrites abbreviated commit hashes in commit messages to the new hashes. Hashes quoted inside
  files (READMEs, the Board) are not rewritten: `commit-map` (old → new, full hashes) is the translation table.
- If the path-list file has moved by then (markdown decision), pass its new path.

### C2. Re-pin the regeneration scripts (v6e only; after D passes, before E)

`dataset/teacher/teacher_v7_repro.sh` (`COMMIT=57d0ad21`) and `teacher_v7w2.sh` (`8093accc`, `6518d906`) name
commits by hash, and every commit after the first stripped one gets a new hash. Run the checks of D on the
rewritten branch first (they compare against the old tip), then add one normal commit on top:

```bash
for c in 57d0ad21 8093accc 6518d906; do
  new=$(awk -v c="$c" 'index($1, c) == 1 {print substr($2, 1, 8)}' .git/filter-repo/commit-map)
  echo "$c -> ${new:?no entry for $c in the commit map}"
done
```

Replace each old hash with its new one in the two scripts (and in the hash lists of their headers), commit
"Re-pin teacher regeneration to the rewritten commits", then prove the pins: for each pinned pair,
`git diff --quiet <new> -- <PIN_PATHS>` against the old commit's tree in the old repository gives the same
result as before (the per-commit check of D already shows the trees equal outside the stripped paths, and
`PIN_PATHS` holds no stripped path), and a short regeneration matches the published records:
`N=20 W=1 VERIFY=1 ROOT=/tmp/v7w2-check bash abc-halo/dataset/teacher/teacher_v7w2.sh` (CPU, local). Hashes
quoted in READMEs and the Board stay old; the commit map translates them.

## Rehearsal (Dec 9, on a scratch clone of `work` at f85b7ad4)

Run in `<scratchpad>/rehearsal/`, never in the shared checkout. Commands as in B and C above, with `--refs "$B..work"`.

| Check | Before | After |
|---|---|---|
| Commits since `base_commit` | 381 | 381; author, committer and both dates identical for every commit; 0 subjects changed |
| `base_commit` an ancestor of `work` | yes | yes |
| Blobs added since `base_commit` (`check_repo_limits.py`) | 99,816,741 bytes, FAIL (over our 90 MB alarm) | 19,996,860 bytes, `repo_limits ok problems=0` |
| Per-commit tree, original minus the stripped paths, vs rewritten | | 381 of 381 equal, 0 mismatches |
| Largest blob since `base_commit` | 3,622,032 (a rollouts `trajectories.jsonl`) | 187,464 (`agent-docs/reference/configuration-reference.md`) |
| Blobs over 10 MB / over 200 KB | 0 / 66 | 0 / 0 |
| Symlinks | `.agents/skills`, `.claude/skills` (Halo's own) | the same; none added since `base_commit` |
| Submodules, nested `.git` | 0 | 0 |
| Commit-message lines changed | | 1 (a short hash remapped to its new commit) |
| Files in the tip | 4,165 | 3,951 (the stripped raw records; step A removes them first in the real run) |
| Pinned regeneration commits (C2) | 57d0ad21, 8093accc, 6518d906 | e753b914, 59af6c58, ea4cf0cc; pinned-code trees identical |

- Backup bundle: 87 MB, `git bundle verify` ok, restored into an empty repository at the original tip.
- The first attempt used `--refs work` and failed the ancestor check (see C); nothing else changed between the runs.
- `filter-repo` ran in under a second; the whole rehearsal, clone to checks, took a few minutes on this host.

## D. Verification (all must hold before step E)

```bash
cd ~/halo-rewrite
NEW=$(git rev-parse work)
git merge-base --is-ancestor "$B" work && echo base_ok                                   # base_commit still an ancestor
test "$(git rev-list --count "$B"..work)" = "$(git -C /home/binh/workspace/white-circle-hack/halo-private rev-list --count "$B"..$OLD)" && echo count_ok
git log --format='%an%x09%ae%x09%ad%x09%cn%x09%ce%x09%cd' "$B"..work | diff - ~/halo-private-backups/meta-before.tsv && echo meta_ok
test "$(git rev-parse work^{tree})" = "$(git -C /home/binh/workspace/white-circle-hack/halo-private rev-parse $OLD^{tree})" && echo tip_tree_identical
```

- **Every commit preserved except the stripped paths.** For each line `old new` of `commit-map`, the trees must
  match once the stripped paths are removed from the old one:
  ```bash
  P=$(grep -v '^#' abc-halo/learnings/history-strip-paths.txt | sed 's/[.]/\\./g' | paste -sd'|')
  O=/home/binh/workspace/white-circle-hack/halo-private
  tail -n +2 .git/filter-repo/commit-map | while read old new; do
    a=$(git -C $O ls-tree -r "$old" | grep -Ev $'\t'"($P)" | sha1sum)
    b=$(git ls-tree -r "$new" | sha1sum)
    [ "$a" = "$b" ] || echo "MISMATCH $old $new"
  done; echo per_commit_done
  ```
  No `MISMATCH` line. This covers every commit that touched `halo/**`, `tests/**`, the docs, `competition/` and
  the recipe: their trees are identical outside the stripped paths. Spot-check by eye:
  `git log --oneline "$B"..work -- halo/` lists the same subjects as before the rewrite.
- **Messages.** `git log --format=%B "$B"..work` differs from the old log only in abbreviated hashes (diff after
  replacing `[0-9a-f]{7,40}` with a placeholder).
- **Size.** `python3 abc-halo/pipeline/check_repo_limits.py` passes; expected about 16-17 MB added since
  `base_commit`. And `git rev-list --objects "$B"..work | git cat-file --batch-check='%(objectsize) %(rest)' |
  sort -n | tail -3` shows nothing over 200 KB.
- **Secrets.** `docker run --rm -v "$PWD:/pwd" trufflesecurity/trufflehog:latest git file:///pwd --since-commit "$B"
  --branch work --fail` exits 0. A finding means revoke the secret first: rewriting does not undo a leak that was
  pushed.
- **Still runs.** In the rewrite clone, `cd abc-halo && uv run pytest` and `run.py smoke` pass (the tree is
  identical to step A's tip, so this is a sanity check of the clone).

## E. Force-push to the private copy

```bash
cd ~/halo-rewrite
git remote get-url origin >/dev/null 2>&1 || git remote add origin https://github.com/pham-tuan-binh/halo-private.git
git fetch origin work
test "$(git rev-parse origin/work)" = "$OLD"                       # nobody pushed since step B
git push --force-with-lease=work:"$OLD" origin work
```

`--force-with-lease` refuses if `origin/work` moved since the bundle. Push only `work`; no other branch is
created or deleted. Then, in the shared checkout (no job running, no uncommitted work):

```bash
cd /home/binh/workspace/white-circle-hack/halo-private
git fetch origin work && git checkout work && git reset --keep origin/work
git reflog expire --expire=now --all && git gc --prune=now            # optional: drops the old blobs locally
```

`reset --keep` refuses rather than overwrite a local change. Git-ignored outputs (`abc-halo/runs/`,
`abc-halo/data/`, `.venv*`) are untouched.

## F. Tell the other agents (Board post, before anyone resumes)

- `work` was rewritten: same commits, messages and dates; new hashes from `<first changed commit>` on. Old → new:
  `~/halo-private-backups/commit-map-<OLD>.txt` (copy its path to `docs/`).
- A clone or worktree of the old `work`: `git fetch origin && git checkout work && git reset --keep origin/work`.
  A local commit made on the old history: `git rebase --onto origin/work <old base of your commits> <branch>`;
  never merge the old history back (it would bring the 80 MB back).
- Running jobs are unaffected (their workdir is a synced copy), but `record.jsonl` / `run.json` files and Board
  posts name old hashes: translate with the commit map; do not re-run anything for that reason.
- New layout: paths changed (see [INVENTORY.md](INVENTORY.md)); update scripts that call old paths before the
  next launch.

## Fallback: a fresh branch from `base_commit`

Use it if (a) the organisers' permission cannot be produced in writing or is withdrawn, (b) step D finds a
mismatch that a corrected path list does not fix, or (c) the agents cannot be stopped long enough for steps C-F.
It also breaks the pinned regeneration of teacher-v7 / v7w / v7w2: the commits those scripts check out would
not exist on the new branch, so their generation code would have to be copied into the tree as frozen snapshots
(or the scripts pointed at the old history in the public fork, which defeats the size fix). Then: create
`submission` from `base_commit` (`git switch -c submission "$B"`), bring over the final tree in a
few commits (`git checkout work -- halo scripts/training tests/common tests/cpu agent-docs human-docs competition`
for our Halo patch, then the restructured `abc-halo/`), and run the checks of step A6 and D (size, secrets). It
keeps the size and the code but loses the development history the organisers asked to see, so it is the second
choice.

## Open decisions for the lead

1. **The final adapter**: w1-2678 or v6e (v6e is still training). It selects the `depends_on` rows to move, the
   teacher scripts, `dataset/curate/` and the SFT launch shape.
2. **GRPO in the recipe or not**, and from which start; it decides the `grpo` rows.
3. **Markdown location** for `learnings/` and the project README (see [LAYOUT.md](LAYOUT.md#markdown)).
4. **Two kept data files**: `general_check/items.jsonl.xz` (49 KB) in git or on HF; the fixture
   `heldout56.jsonl` (32 KB) in git or generated by the test.
5. **The manifest's track**: `competition/submission.yaml` says `track: "ft-hf"` and `competition/SUBMISSION.md`
   names Qwen/Qwen3.5-9B; the work is on `google/gemma-4-26B-A4B-it` for `ft-gemma`. Fix both before any push
   that could be final.
6. **Raw study records**: drop for good, or publish an HF archive dataset before stripping them (the bundle keeps
   them locally either way).
7. **The v6b-v5 replay command** (v6e only): teacher-v7 / v7w / v7w2 now regenerate in one command (a68bc1d8),
   but the exact replay of teacher-v5's episodes that produced `teacher-v6b-v5/traj` is in no committed script.
   The teacher agent writes it into `teacher_v6.sh`'s replay stage. Its published records carry the label
   `traj-v2` (`metadata.source`, `tags.origin`) although they are teacher-v5 replays: keep the label and say so on
   the dataset card, or relabel and accept that `compare_records.py` reports those fields as different.
8. **Student-state inputs**: publish the `starts.jsonl` of teacher-v4 / v5 student stages with the dataset, so the
   stages rerun without the 9B student adapter.

## The rewrite as run (Dec 10 UTC)

Steps B to E ran on `work` at e7e1f52f (409 commits since `base_commit`) without the restructure of step A, so
the stripped raw records also left the tip. Checks of step D: base an ancestor, 409 commits, author, committer and
dates identical, 0 per-commit tree mismatches outside the stripped paths, messages equal up to abbreviated hashes.
History since `base_commit`: 100,893,277 bytes before, 21,073,396 after. One commit on top translates the commit
ids quoted in files under `abc-halo/` and `competition/` to the new ids (this file keeps the old ids it
discusses). The backup bundle and the old-to-new commit map are kept outside the repository.
