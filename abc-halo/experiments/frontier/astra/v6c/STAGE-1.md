# Teacher wrist-recovery intake, stage 1

**Superseded history.** The accepted v6e dataset, limits and rebuild command are documented in the [Stage 2b report](STAGE-2B.md).

Stage 1 adds **1,270 training and 70 validation trajectories** from the published teacher-v7w scratch export. The training additions include **151 strict successful wrist recoveries on 150 seeds**, including **14 full put-relative tasks**. In the complete candidate, 353 of 7,458 training pre-close wrist decisions are negative (4.73%). The lead approved this fixed candidate for v6e. The wrist detects misalignment and the subsequent top view supplies a pickup reading. The teacher dropped its wrist-directed lateral shift after only 8 of 27 episodes that attempted it passed. The candidate contains zero lateral corrections computed from a wrist-camera map. [Training split](../../../../runs/frontier-astra/v6c/stage1/train.jsonl.xz) · [Validation split](../../../../runs/frontier-astra/v6c/stage1/validation.jsonl.xz)

## What entered

Both XZ files begin with the exact compressed bytes of the accepted base at `a142a221`. The appended stream contains full original teacher conversations and distinct perception questions from the warm pool, using the existing seed split. The additional 684 train and 38 validation questions keep perception at 35.00% and 35.02%. The candidate totals **26,425 train and 1,462 validation rows**. All original goal-start records and the documented camera prior are retained. [Build manifest and checksums](../../../../runs/frontier-astra/v6c/stage1/build.json)

| New complete episodes | Training | Validation |
|---|---:|---:|
| Spell grasp-lift | 730 | 46 |
| Clutter grasp-lift | 189 | 11 |
| Relative grasp-lift | 205 | 6 |
| Full grab-from-clutter | 13 | 1 |
| Full put-relative | 133 | 6 |
| Full handover | 0 | 0 |
| **Total** | **1,270** | **70** |

Of the 2,560 exported SFT rows, 432 bottle and handover rows were deferred to the teacher’s second stage, 89 failed the profile or delivered-image filter and 149 more exceeded the runtime token limit. Another 233 had at least six correction checks before close, and eight had an ineligible outcome. We excluded 21 whose recorded post-action states matched a held trajectory throughout their shared history, and 285 whose source could claim a hold without a live finger-width check. We kept complete programs for this integration. Three further give-ups exceeded the per-family/rung share. The 1,340 retained trajectories include 1,336 native settled successes and four honest failures. Source-namespaced IDs distinguish the 50 retained trajectories that reused a held episode name but had different recorded robot states. The original source IDs and paths remain available for joining.

The teacher intentionally perturbed the initial target reading in 383 retained train and 21 validation rows. A reader should treat the corrections as demonstrations of recovering from a bad estimate. Source selection also favours successes, so the fractions below describe training supervision and cannot measure the policy’s deployment success rate.

## Executed recovery

A strict recovery requires a delivered negative acting-wrist view, a rise confirmed in subsequent robot state, a new pickup-coordinate assignment on a delivered top view, a confirmed descending re-approach, a positive wrist check and a successful close. Recorded gap and subsequent hand state must both exceed 4 mm. Another negative or executed wrist close ends the attempt. Only a complete trajectory with a settled evaluator pass earns credit. The audit stores the original turn numbers for every counted sequence. [Recovery counts and witnesses](../../../../runs/frontier-astra/v6c/stage1/recovery.json)

| Measure | Added train | Combined train | Added validation | Combined validation |
|---|---:|---:|---:|---:|
| Negative pre-close decisions / decisions with wrist images | 176 / 1,473 (11.95%) | 353 / 7,458 (4.73%) | 7 / 78 (8.97%) | 13 / 440 (2.95%) |
| Strict successful wrist-recovery episodes | 151 | 153 | 6 | 6 |
| Distinct seeds for strict successes | 150 | 151 | 6 | 6 |
| Strict successes on full tasks | 14 | 14 | 1 | 1 |
| Wrist-directed lateral shifts | 0 | 0 | 0 | 0 |
| Full handover episodes | 0 | 0 | 0 | 0 |
| Grasp-related episodes with new pickup reading after turn two | 277 / 1,270 | 1,142 / 9,156 | 15 / 70 | 63 / 535 |

The 151 added training successes comprise 98 spell grasp-lifts, 23 relative grasp-lifts, 16 clutter grasp-lifts and 14 full put-relative episodes. Validation contains five spell grasp-lifts and one full put-relative success. The entire training candidate contains 889 full-task rows, including 92 inherited incomplete prefixes. Stage 1 contributes 146 complete full-task training episodes, of which 142 passed after settling.

The teacher reported 1,107 negative rises out of 3,771 pre-close decisions in the raw export. That denominator also includes 2,664 close actions. Counting only turns with a delivered wrist frame removes five positive decisions and counting terminal negative refusals adds 171 decisions. This yields **1,278 / 3,937 (32.46%)** before selection. The 20–30% target was not reached in either the selected stage training rows or the combined training mix. No rows were replicated to raise that percentage.

## What the top-view readings establish

The 4.73% combined training share is below the lead’s requested 20–30%.

The new target assignment is visible in model-facing code. Its numeric source is the teacher’s projection of the pickup position stored at reset. The teacher checks the current object centre to detect motion, but the projection uses the stored centre. Forced re-reads after a wrist miss can bypass the ordinary occlusion heuristic. When the object moves, this pixel labels its old position. The audit verifies the executed rise, assignment, subsequent grasp and settled success. It cannot certify the live centre of a displaced object from those events. [Teacher reading implementation](../../../../packages/abc-rl/src/abc_rl/teacher/policy.py#L386)

I inspected the raised top frames for all 15 strict full-task recoveries in these splits. In training seed 1381, the negative wrist image shows the can beside a finger. On the raised top view the reported point (739,420) on the normalized grid lands on its visible cap. The later wrist frame shows the can centred between the fingers. Other examples have partial occlusion. In seed 2706 the pear moved only 0.167 mm. Its recorded and replayed top-centre coordinates round to the same grid point (365, 678), but the gripper occludes that point. The nearest visible target pixel is four pixels away. In contrast, the soap in full-task seed 5595 moved 10.545 mm. Its label (677, 558) differs from the live grid point (677, 550) even though the marked pixel still lies on the soap. [Inspected full-task crops with reported points marked](../../../../runs/frontier-astra/v6c/stage1/witness-review/full-top-reads.jpg)

## Target movement in strict recoveries

At the actual re-read frame, **13/153 training episodes and 0/6 validation episodes** had net target translation greater than 1 cm from reset. These counts use the XYZ position of the designated object's native MuJoCo body, measured before executing the re-read cell. Measuring horizontal translation alone flags the same 13 rows. The two saved student starts use their own restored reset states. The pose timeline records each coordinate to 0.1 mm. No measured distance was within its 0.174 mm rounding uncertainty of the threshold. These are endpoint differences; an object that moved and returned would count by its final displacement.

| Training row eligible for later exclusion | Native displacement (mm) |
|---|---:|
| `v7w-scratch/grab_from_clutter.grasp_lift-s2440-mild-unaided-true-misread-t11` | 14.90 |
| `v7w-scratch/grab_from_clutter.grasp_lift-s6157-strong-unaided-true-t10` | 12.42 |
| `v7w-scratch/put_relative-s5595-strong-unaided-true-t12` | 10.49 |
| `v7w-scratch/spell.grasp_lift-s2836-strong-unaided-true-misread-t11` | 19.67 |
| `v7w-scratch/spell.grasp_lift-s3113-strong-unaided-true-misread-t11` | 16.43 |
| `v7w-scratch/spell.grasp_lift-s4357-strong-unaided-true-misread-t11` | 10.33 |
| `v7w-scratch/spell.grasp_lift-s795-mild-unaided-true-misread-t11` | 15.28 |
| `v7w-scratch/spell.grasp_lift-s836-mild-unaided-true-misread-t11` | 22.34 |
| `v7w-scratch/spell.grasp_lift-s9148-strong-unaided-true-misread-t11` | 12.29 |
| `v7w-scratch/spell.grasp_lift-s9280-strong-unaided-true-misread-t10` | 12.00 |
| `v7w-scratch/spell.grasp_lift-s9354-mild-unaided-true-misread-t11` | 23.19 |
| `v7w-scratch/spell.grasp_lift-s9414-strong-unaided-true-misread-t11` | 32.34 |
| `v7w-scratch/spell.grasp_lift-s9570-strong-unaided-true-t12` | 13.61 |

As a cross-check, local CPU replays ran the original policy cells up to each re-read, verifying task, seed, target identity, robot state, motion results and execution offsets. In the scratch replays all 13 flagged rows had an assigned point different from the current projected top centre. Nine still landed on visible target pixels. Across all 151 training and 6 validation scratch reads, 128 and 5 respectively landed on the visible target mask. These counts use one rounded rendered pixel per reported coordinate. Both archived student trajectories had zero displacement of the semantic target centre.

From `abc-halo/`, run `bash experiments/frontier/astra/v6c/audit-displacement.sh` with the stage-1 files, the pinned ABC-Sim checkout and CPU OSMesa. [Replay and archive comparison](../../../../runs/frontier-astra/v6c/stage1/displacement-summary.json) · [Scratch replay measurements](../../../../runs/frontier-astra/v6c/stage1/displacement-pinned.jsonl) · [Restored student measurements](../../../../runs/frontier-astra/v6c/stage1/student-displacement/measurements.json)

The flagged list applies to a possible later build. Stage 1’s approved v6e splits retain their original checksums. [Native frame timing, targets, positions and source hashes](../../../../runs/frontier-astra/v6c/stage1/displacement-native.json)

## Validation and reproduction

All 10,839 / 598 new train / validation Python cells match their source bytes and all 9,569 / 528 subsequent feedback pairs match. The audit verified unchanged assistant prose and 17,586 / 965 image-path relocations. The complete splits have **107,622 / 5,931 exact source cells and 90,446 / 4,981 exact feedback pairs**. The final SFT assistant message has no following observation in the row. The initial comparison used the published SFT transcripts and native episode outcome records. The displacement follow-up additionally checked the 1,751 exported cells in all strict examples against their archived native input cells. [Provenance report](../../../../runs/frontier-astra/v6c/stage1/provenance.json)

The content audit found zero instances of findings 1–4, forbidden seeds, or train/validation overlap in row ID, episode ID, seed or image path. Wrist frames occur in 6,771 / 17,176 training and 418 / 950 validation action trajectories. All 177,929 image references resolve. The audits checked 116,871 / 6,443 assistant label spans and measured maximum runtime inputs of 24,564 / 24,206 tokens. [Content and splits](../../../../runs/frontier-astra/v6c/stage1/content-audit.json) · [Image inventory and decoded samples](../../../../runs/frontier-astra/v6c/stage1/image-audit.json) · [Gemma tokens, label spans and real image collation](../../../../runs/frontier-astra/v6c/stage1/labels.json)

From `abc-halo/`, run `bash experiments/frontier/astra/v6c/intake.sh`. The [input manifest](v7w-inputs.sha256) pins the published rows, episode records, token counts and teacher check logs. Use the explicit split pair and map `/MIX/images/v7w-scratch/` to `gs://abc-teacher-v6-0/teacher-v7w/scratch/sft-c3/images/` alongside the held-base image roots. The [v6e handoff manifest](../../../../runs/frontier-astra/v6c/stage1/handoff-roots.json) lists the exact GCS source and mount path for every image root. All 176,907 distinct referenced objects were present in GCS. All 10,035 referenced warm images matched the local copies by size and MD5.

| Split | Compressed SHA-256 |
|---|---|
| Train | `727b001042dc1f7cc12311dc1d27c862efa5fa09f05f6c8fed3090110ec3a453` |
| Validation | `1215c213a2283cf59983e249ca3f63022a3a793970932d0ffb87cf1e47e5f171` |
