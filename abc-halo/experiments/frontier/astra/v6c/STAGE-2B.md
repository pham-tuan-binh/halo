# Stage 2b recovery mix for v6e

**Approved for v6e training.** The lead selected this explicit pair on December 7. The dataset and audit code are recorded at commit `e6093996`. [Trainer objects and checksums](../../../../runs/frontier-astra/v6c/stage2b/uploaded.json)

**Stage 2b contains 505 negative-then-pass training episodes, including 469 strict recoveries. Eleven are full-task recoveries.** It meets the requested training count of 400. Eleven is the ceiling for full-task training recoveries in the specified sources at the accepted token, image, wrist and displacement gates. Stage 1 reported 14 full-task training recoveries. Seven of those satisfy the revised wrist and movement checks. Stage 2b includes all seven and adds four independently generated v7w2 full tasks. All eleven are put-relative. [Full-task census and decisions for each eligible row](../../../../runs/frontier-astra/v6c/stage2b/full-recovery-ceiling.json)

| Recovery metric | Stage 1 train, as reported | Stage 2 train | Stage 2b train | Stage 2b validation |
|---|---:|---:|---:|---:|
| Negative-then-pass episodes | 178 | 178 | 505 | 32 |
| Strict successful recoveries | 153 | 141 | 469 | 31 |
| Full negative-then-pass episodes | 14 | 4 | 11 | 1 |
| Full strict successful recoveries | 14 | 4 | 11 | 1 |
| Share of shown pre-close wrist decisions that are negative | 4.73% | 4.42% | 7.89% | 7.47% |

The new training additions alone contain 503 negative-then-pass episodes on 503 distinct task/seed pairs and 494 distinct numeric seeds. The complete training count of 505 spans 504 task/seed pairs and 495 seeds because two original held student starts share one task/seed. The strict training subset spans 468 task/seed pairs and 459 seeds. Validation contains 32 broad recoveries on 32 seeds and 31 strict on 31 seeds. [Recovery witnesses and breakdown by task](../../../../runs/frontier-astra/v6c/stage2b/recovery.json)

## Known limits

- **Camera roles.** The acting wrist detects a pickup miss. The following top view supplies the target reading for the correction. There are zero demonstrated lateral shifts calculated from a wrist-camera map. Re-read labels project the reset target position; the 1 cm displacement gate still allows smaller motion and occlusion. [Recovery witnesses](../../../../runs/frontier-astra/v6c/stage2b/recovery.json) · [Native movement audit](../../../../runs/frontier-astra/v6c/stage2b/displacement-native.json)
- **Full-task coverage.** Handover and spell have rung demonstrations only. Of the training recoveries, **11** are full tasks, all put-relative. There is one full-task recovery in validation. Seven training cases come from the earlier wrist export and four from the revised one. These exhaust the full-task training recoveries available under the accepted checks. [Full-task census](../../../../runs/frontier-astra/v6c/stage2b/full-recovery-ceiling.json)
- **Camera prior in goal starts.** All 2,482 inherited goal rows use a fixed workspace-centre camera scale. Substituting a local camera map changes at least one stop-or-correct decision in **109/2,482 rows (4.39%)**, including the initial decision in eight rows. Across individual decisions, 112 of 4,511 change (2.48%). [Calibration audit](../../../../runs/frontier-astra/v6c/goal-audit/goal-calibration.json)
- **Height supervision.** The teacher’s stated object-top estimates are simulator labels rounded to the nearest 5 mm with a 10 mm minimum. The held-base audit confirmed that rule for 15,904 training labels and 880 validation labels. [Height audit](../../../../runs/frontier-astra/v6c/executed/height-audit.json)

## Where the teacher’s 735 episodes went

The teacher counted native episodes with a pre-close wrist miss and a settled pass across 6,000 simulator runs. The published SFT contains 633 of those episodes. In the other 102, the teacher either reported failure despite the settled pass or reached the silent cap. Eighty-eight of those 102 were full tasks. [Per-episode ledger](../../../../runs/frontier-astra/v6c/stage2b/teacher-735-ids.jsonl)

| Selection or measurement, in order | Removed | Remaining |
|---|---:|---:|
| Native wrist-negative episode with a settled pass | | 735 |
| Stop claim contradicts the settled pass | 79 | 656 |
| Episode reached the cap without a stop | 23 | 633 |
| Actual input exceeds 24,576 tokens | 249 | 384 |
| Reading refers to an undelivered image | 0 more | 384 |
| Stage 2 counted six or more checks before the first close | 153 | 231 |
| Unsupported hold claim without a live gap check | 37 | 194 |
| Target moved over 1 cm at the audited re-read | 8 | 186 |
| Narrower strict recovery metric | 41 | 145 |

**Stage 2 retained all 186 negative-then-pass rows** (176 train, 10 validation). The last line changes the metric only. All 41 broad-only examples take a fresh reading; in 40, the wrist arm does not rise above its height at the miss before that reading. The 145 strict examples split 139 / 6. The held base supplies two further strict training episodes. Ninety-four exported rows have unseen readings, all among the 249 over the token limit. Give-up quotas, rung quotas, perception balance, task/seed contamination and physical duplication removed zero of the 735 in this funnel. The family-level audit records both overlapping failure counts and disjoint first failures. [Funnel and alternative check rule](../../../../runs/frontier-astra/v6c/stage2b/teacher-735-funnel.json)

## What changed in 2b

Stage 2b retains the byte-identical executed base. All new action rows have a correct stop and a settled native pass. Each pickup approach has its own check count. A verified same-XY rise after a negative wrist decision or an actual close ends the previous count. The check covers later pickup attempts as well. Transport and release checks are separate phases. Of the 384 v7w2 negative-then-pass rows below the token and image limits, **one** reaches six checks within a single approach. The live-gap rule excludes 54 of the remainder, leaving 329 before displacement. No positive recovery quota applies. Distinct warm questions keep the perception share near 35% in each fixed seed split. [Builder](intake_recovery.py)

We added candidates from the earlier v7w spell, relative and clutter exports. Every earlier pre-close decision must prescribe the same action under the revised rule. Original wrist images establish the recorded decision. Where the earlier trace lacks the distance from the fingertip midpoint to the target mask, a local CPU replay renders the corresponding segmentation at the recorded step. The audit compares robot state, cell results and the original segmentation statistics before accepting the new distance. For example, an old clutter decision at seed 1001 recorded 30,366 target pixels between the fingers and a centroid 107.7 pixels away. The midpoint was only 0.2 pixels from the target mask. The revised rule would close, so the old refusal is excluded. [Wrist verifier](verify_w1_wrist.py)

Before wrist reclassification and duplicate removal, 349 earlier-source and 329 revised-source negative-then-pass candidates passed the other content gates. All had a new pickup reading after the miss. Native target positions exceeded 1 cm in 31 and 37 candidates respectively. Among the earlier-source exclusions, 20 were strict and 11 broad-only; among the revised-source exclusions, 18 were strict and 19 broad-only. The displacement audit covers every post-negative fresh pickup assignment in those episodes, including broad-only recoveries. No provisional measurement fell within 0.25 mm of the boundary. We retain one added trajectory per task and seed. A recovery takes priority over a routine success, with v7w2 preferred when both sources offer recoveries. [Earlier native positions](../../../../runs/frontier-astra/v6c/stage2b/provisional-native-v7w.json) · [Revised native positions](../../../../runs/frontier-astra/v6c/stage2b/provisional-native-v7w2.json)


## Selected rows and the full-task limit

| Added trajectories | Train | Validation | Train negative-then-pass | Train strict | Validation negative-then-pass | Validation strict |
|---|---:|---:|---:|---:|---:|---:|
| Revised v7w2, all families | 1,868 | 100 | 274 | 252 | 18 | 18 |
| Earlier v7w, rechecked | 229 | 14 | 229 | 215 | 14 | 13 |
| **Total added** | **2,097** | **114** | **503** | **467** | **32** | **31** |

The two sources contribute 505 / 2,655 (19.02%) negative pre-close decisions in the new training rows and 32 / 147 (21.77%) in validation. Including the held data gives 682 / 8,640 and 38 / 509. The complete splits have 1,483 / 9,983 and 84 / 579 grasp-related episodes with a new pickup reading after turn two. The added strict training successes comprise 325 spell grasp-lifts, 63 relative grasp-lifts, 35 clutter grasp-lifts, 26 handover grasp-lifts, 6 bottle-placement grasp-lifts, 1 bottle-throw grasp-lift and 11 full put-relative episodes. [Executed recovery audit](../../../../runs/frontier-astra/v6c/stage2b/recovery.json)

The final mix contains **27,697 training and 1,529 validation rows**. The incremental 1,129 / 61 warm perception questions bring the respective shares to 35.00% / 34.99%. All newly added action rows end in settled success. There are 110 / 11 new full episodes across put-relative and clutter. Across new examples, 16 task/seed duplicates were removed, and 11 v7w2 trajectories matched an existing held physical trace. Of the kept trials, 270 / 12 share a task and seed with an independent held non-recovery trajectory, including 87 / 6 new recoveries. The cross-check found a distinct observed post-action state in all 376 relevant pairs. [Build and selection](../../../../runs/frontier-astra/v6c/stage2b/build.json) · [Independent split and physical-trace check](../../../../runs/frontier-astra/v6c/stage2b/split-crosscheck.json)

Of the 349 earlier-source candidates, 73 have a recorded action that conflicts with the revised wrist rule. The remaining 276 passed the mask check, with zero unresolved cases. Displacement and duplicate checks reduced that contribution to 243 selected episodes. Of their 502 pre-close decisions, 258 are positive and 244 negative. All matched the revised rule. For 236 of those decisions, the old archive lacked the needed measurement and an exact-matched segmentation replay supplied it. All 13 stale labels identified in Stage 1 were independently flagged again and excluded. [Mask audit](../../../../runs/frontier-astra/v6c/stage2b/w1-wrist-summary.json) · [Selected native wrist decisions](../../../../runs/frontier-astra/v6c/stage2b/w1-final-wrist-summary.json)

| Full training task filter | Revised v7w2 | Earlier v7w |
|---|---:|---:|
| Native negative-then-pass | 119 | 149 |
| Published full conversation with a correct stop | 37 | 58 |
| Within image and runtime-token limits | 4 | 14 |
| Removed for more than 1 cm of target motion | 0 | 1 |
| Further removed for an incorrect wrist action | 0 | 6 |
| **Eligible and retained** | **4** | **7** |

In old full put-relative seed 9191, the teacher raised and retried. The archived centroid was 99.7 pixels off centre, while the reconstructed fingertip midpoint was only 0.1 pixels from the mask and 32,881 target pixels lay between the fingers. That negative fails the revised rule. All eleven eligible full-training pairs are already present. Increasing that count requires another executed source or a change to a hard rule. [Full-task selection ledger](../../../../runs/frontier-astra/v6c/stage2b/full-recovery-ceiling.json)

## Final validation

All 2,097 / 114 added episodes have a settled native pass and an executed success stop. Direct archive comparison matched all 18,574 / 1,039 new Python cells and raw replies byte for byte, all resets, all 16,477 / 925 following feedback messages, and all 29,819 / 1,655 native camera labels and image paths. Across both the held and new rows, 115,357 / 6,372 Python cells and 97,354 / 5,378 following feedback pairs match their source. [Source and native provenance](../../../../runs/frontier-astra/v6c/stage2b/provenance.json)

An independent native check of all 505 / 32 final broad recoveries matched 508 / 32 post-negative pickup readings to the camera frame and physics step. None exceeded 1 cm from reset. The largest retained displacements were 9.669 mm and 8.683 mm respectively. Every added recovery's native episode hash, timeline hash and position matched the initial filter. [Final native re-read measurements](../../../../runs/frontier-astra/v6c/stage2b/displacement-native.json)

The content scan found zero unsupported absolute first targets or backward-solved probes, scripted metric corrections, premature alignment claims, asserts, missing correction branches, or hold claims without a live gap check. Wrist images occur in 7,598 / 462 action rows. The candidate contains zero forbidden seeds, undelivered readings, or shared seeds, row IDs, episode IDs or images between splits. The separate benchmark check found zero shared pairs with 4,199 distinct evaluation task/seed pairs. [Content and split audit](../../../../runs/frontier-astra/v6c/stage2b/content-audit.json) · [Benchmark cross-check](../../../../runs/frontier-astra/v6c/stage2b/split-crosscheck.json)

The 12 image roots resolve all 191,374 image references to 190,230 distinct GCS objects. All 10,435 referenced warm objects match their local copies by MD5 and size. Sampling decoded 22 complete source/camera PNGs. The runtime input maxima are 24,572 / 24,389 tokens, with 125,051 / 6,907 correct assistant label spans. The only row within the conservative eight-token margin is seed 940 in training. Its 22 real images reproduce all 14 assistant spans through the final turn closer with four positions free. [Image checks](../../../../runs/frontier-astra/v6c/stage2b/image-audit.json) · [Labels and real-image collation](../../../../runs/frontier-astra/v6c/stage2b/labels.json) · [Near-limit receipt](../../../../runs/frontier-astra/v6c/stage2b/near-limit-audit.json)

## Reproduction and trainer handoff

From `abc-halo/`, run `bash experiments/frontier/astra/v6c/intake-stage2b.sh` with the two pinned teacher exports in `runs/frontier-astra/v6c/{v7w,v7w2}-inputs/`, the executed base and original source pools, the Stage 1 and Stage 2 audit artifacts used for the historical comparison, local benchmark files, read access to the teacher and image buckets, the cached Gemma processor, CPU OSMesa and ABC-Sim revision `2ed89fea74c06b7dc168f94a2fd8dc900381e844`. The script computes the funnel, verifies earlier wrist labels and native displacement, assembles the separate candidate, and checks its content, original execution, image roots, tokens and labels. Training uses the supplied seed-disjoint split files directly. [Build and audit script](intake-stage2b.sh) · [Earlier teacher input hashes](v7w-inputs.sha256) · [Revised teacher input hashes](v7w2-inputs.sha256)

The trainer artifacts are under **`gs://abc-gwarm-data-c3-0/v6e-stage2b-55851a3a9815/`**. The prefix contains raw and compressed copies of both splits. All four object sizes and MD5 values matched local byte streams. The prefix also contains the mount manifest and uploaded-object receipt. [Twelve image mounts](../../../../runs/frontier-astra/v6c/stage2b/handoff-roots.json) · [Object generations and checksums](../../../../runs/frontier-astra/v6c/stage2b/uploaded.json)

| Split | JSONL SHA-256 | XZ SHA-256 |
|---|---|---|
| Train | `fcb34223cbd53811ac06dac4d689edca572f9168b65c2cebf07364a79cb62af1` | `55851a3a981506878bbf79ae0af56fdadf6d8bd9f0870d3a7055b31ad6b581d5` |
| Validation | `b5e7fe8b93e267ac8fb2b7529605b237dd2f945893c672f4176321b3c97fb213` | `281643c63e98bbab168411af77ed2706aaefb8867d80f1a71056949194a32256` |
