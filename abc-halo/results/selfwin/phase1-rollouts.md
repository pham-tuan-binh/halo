# selfwin phase 1: rollouts of RL step 70 in deployment mode

All times are UTC. Agent smoke27.

## The model

RL step 70 (`gs://abc-ggrpo-ckpt-0/long12/checkpoint-70`) merged onto its start. The start is rebuilt by merging
`gs://abc-one-ckpt-0/checkpoint-3980` onto `google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52`:
judged3.sh's ADAPTER + BASE_ADAPTER path, as the judged evals of step 70 merged it.

The merged folder is saved complete at `gs://abc-one-ckpt-0/selfwin/merged-rl70`, written by managed job 34 on Dec 10 at 23:06. Its record:
- 21 files, 51,644,346,833 bytes;
- every file's size checked against the bucket before `.complete` was written;
- `configs.sha256` holds the JSON configs' hashes.

It is served as the judged eval serves a merged model: our template `templates/gemma4-image-nothink.jinja`, no reasoning parser, `--max-images 24 --max-model-len 65536`.

## The contract

`configs/signal-v3-cap20-deploy.yaml` is the judged contract (`signal-v3-cap20.yaml`) with one change, `end_on_success: false`. In this deployment mode an episode ends only on the model's done() or at the silent 20-turn cap. The rest is unchanged: unaided `minimal_v2_unaided`, mild, T 0.7, top-p 0.95, one sample per scene.

A **win** is an episode the model ended with done() that passes the task's own settled check at that point (lead, Dec 10).

## The scenes

Before this run, a grep found generator seed 3141 nowhere in the repo or on the Board. The draw is `make_dataset.py --splits train --generator-seed 3141 --rung-mix reach_above=0.35,reach=0.35,touch=0.1,grasp_lift=0.1,carry_to=0.1 --train-mix mild=1.0 --sdk-profile minimal_v2_unaided --screen`. Then `scenes.py` runs its exclusion check, which asserts zero overlap after dropping:
- the fixed rows (generator seeds 1602 / 1603 / 1604);
- the judged eval's items for seeds 1-3, regenerated with the judged eval's own command. Seed 1 is byte-identical to the published `fresh_*_s1` files; seeds 2-3 match step 70's judged scenes exactly;
- held-out tasks and objects, non-mild perturbations, aided profiles;
- every scene the teacher played and long12's RL pool;
- for the main file, the pilot's scenes.

| file | drawn | teacher | RL pool | pilot | kept | sha256 |
|---|---|---|---|---|---|---|
| pilot (500-row draw) | 500 | 69 | 5 | - | 426 | `5f4a1c67…` |
| scenes (24,000-row draw, managed job 33, 1,272 s) | 24,000 | 2,355 | 210 | 54 | 21,381 | `6630df6d…` |

Overlap after the check is 0 against every source. Details are in `phase1-*-exclusions.json`.

## The pilot (managed job 34, europe-west2-b, $3.23/h)

426 episodes in 3,526 s on one H100, 0 invalid.

| rung | episodes | win (done + settled) | success check alone (ever met) | ended by done() | hit the 20 cap | turns mean | turns mean, wins |
|---|---|---|---|---|---|---|---|
| reach | 141 | 0.567 | 0.631 | 139 | 2 | 6.21 | 5.85 |
| reach_above | 166 | 0.530 | 0.675 | 166 | 0 | 5.81 | 5.66 |
| touch | 46 | 0.674 | 0.783 | 41 | 5 | 7.70 | 5.94 |
| grasp_lift | 43 | 0.488 | 0.488 | 31 | 12 | 11.98 | 8.38 |
| carry_to | 30 | 0.200 | 0.267 | 15 | 15 | 14.57 | 9.67 |
| all | 426 | **0.531** | **0.624** | 392 | 34 | 7.39 | 6.12 |

- **What deployment mode costs:** 0.093 of episodes (0.624 − 0.531) met the target at some point but did not end as a win. The episode went on after the success and either lost it or called done() away from it.
- No episode that ran to the cap passed the settled check, so every settled success is a done() win.

### Rows from the pilot (`rows.py`, `phase1-pilot-rows.json`)

| step | rows left |
|---|---|
| episodes | 426 |
| wins | 226 |
| non-ok cell or turn without a cell | 226 (0 dropped) |
| at or under the rung's median turns of wins (reach 6, reach_above 6, touch 6, grasp_lift 8, carry_to 8) | 185 (41 dropped) |
| the published set's checks | 185 (0 dropped) |

The published set's checks are:
- the wording scans;
- the privileged-number plan test;
- seeds in the train band, with no (scene, seed) and no seed shared with any eval item;
- no 13-gram shared with the general check;
- no secret pattern;
- every image present;
- exact Gemma tokens + 8 ≤ 24,576.

The 185 rows are reach 66, reach_above 77, touch 23, grasp_lift 15 and carry_to 4. They average 5.6 turns and 11,468 exact tokens, with a maximum of 15,497. Every row's last reply is the one that called done().

As the published set reports it, 141 rows carry an eval item's instruction text verbatim in another scene; they are not dropped.

**The privileged-number scan, as applied here:** its plan test (a cm offset to an object stated before any cell has run) is run as written. Its height test compares cell literals with the object's true top plus teacher constants. The model never sees those numbers, so the test does not apply to model rows.

## Size and cost, projected from the pilot

The full set would be 21,381 scenes at 0.434 rows per episode, about 9,290 rows. With the teacher slice that is about 13,900 rows or 1,740 steps, above the 1,500-step target.

The run uses **chunks 0-36 (18,500 scenes)** instead. Projected:
- about 8,030 win rows plus about 4,015 teacher rows, about 12,045 rows, or 1,506 steps at 8 rows per step;
- 435 episodes per H100-hour, so about 41.5 H100-hours, $134 at $3.23/h.

It runs as 8 parallel one-H100 spot jobs (shards 0-7), each with a $24 budget stop in its launch settings and about 6.4 h of wall time.
