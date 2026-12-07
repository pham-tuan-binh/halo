# Stage 2 for v6e

**Superseded history.** The accepted v6e dataset, limits and rebuild command are documented in the [Stage 2b report](STAGE-2B.md).

The explicit split contains **27,225 training and 1,498 validation rows**. It retains the compressed bytes of the accepted executed base and adds 1,790 / 94 complete teacher-v7w2 trajectories and 964 / 50 perception questions. The resulting perception share is 35.00% / 34.98%. All five teacher families appear. The added full tasks cover put-relative and clutter. Handover and both bottle tasks gain grasp-lift supervision. [Build manifest](../../../../runs/frontier-astra/v6c/stage2/build.json)

The wrist detects a miss. The corrective move uses a fresh top-camera reading. The combined training share of negative pre-close decisions is **4.42%**, below both the requested 20–30% and Stage 1’s 4.73%. Stage 2 supplies **139 new strict training recoveries** with the revised wrist criterion, including 18 handover grasp-lifts and four bottle-placement grasp-lifts. Strict full-task training recoveries fall from 14 in Stage 1 to four here. The improvement in coverage concerns grasping large objects. These are demonstration counts. [Stage 1 comparison](STAGE-1.md) · [Stage 2 recovery witnesses](../../../../runs/frontier-astra/v6c/stage2/recovery.json)

## Source selection

All new action rows come from `teacher-v7w2/scratch`. Stage 2 replaces the entire Stage 1 addition, including its spell, relative and clutter rows. The accepted base retains all 2,482 original goal starts and the older wrist sources already approved in it. The fixed camera-scale prior changed the initial hold decision in 8/2,482 rows and at least one observed decision in 109/2,482 (4.39%). The recorded stops and source programs are preserved. [Known prior and native outcomes](REVIEW-3.md)

| Added native trajectories | Train | Validation |
|---|---:|---:|
| Spell grasp-lift | 729 | 37 |
| Put-relative grasp-lift | 223 | 12 |
| Clutter grasp-lift | 213 | 13 |
| Handover grasp-lift | 172 | 9 |
| Bottle-placement grasp-lift | 158 | 5 |
| Bottle-throw grasp-lift | 182 | 7 |
| Full put-relative | 101 | 9 |
| Full grab-from-clutter | 12 | 2 |
| **Total** | **1,790** | **94** |

The 2,975 original SFT rows represent 2,975 distinct task/seed pairs. In mutually exclusive build dispositions, 178 failed the profile, redaction or delivered-reading gate, 202 more exceeded the runtime token limit, 236 reached six or more checks before closing, 44 had an ineligible outcome, and 374 could claim a hold without a live gap check. Eleven matched a held trajectory at every shared post-action state. Another eight failed the displacement check and 38 give-ups exceeded their family/rung allowance. We kept **1,874 native settled successes and 10 give-ups**, all complete. Nine give-ups are full put-relative training episodes and one is full clutter. Across the final splits, all 298 pairwise comparisons between new and held trajectories sharing a task and seed found a different recorded post-action state. [Build dispositions](../../../../runs/frontier-astra/v6c/stage2/build.json) · [Physical trace and seed cross-check](../../../../runs/frontier-astra/v6c/stage2/split-crosscheck.json)

## What the wrist and top view show

A strict recovery requires a delivered negative wrist view, an observed rise, a new pickup reading on a delivered top image, a descending re-approach, a positive acting-wrist check, a close with a measured hold, and a settled native pass. Each counted episode has an ordered record of these turns. An empty close followed by a later release or a re-use of stored coordinates does not establish this sequence. [Audit and turn indices](../../../../runs/frontier-astra/v6c/stage2/recovery.json)

| Measure | Added train | Combined train | Added validation | Combined validation |
|---|---:|---:|---:|---:|
| Negative pre-close decisions / delivered pre-close wrist decisions | 177 / 2,022 (8.75%) | 354 / 8,007 (4.42%) | 10 / 108 (9.26%) | 16 / 470 (3.40%) |
| Strict successful recovery episodes | 139 | 141 | 6 | 6 |
| Distinct strict-success seeds | 139 | 140 | 6 | 6 |
| Strict successful full tasks | 4 | 4 | 0 | 0 |
| Wrist-directed lateral corrections | 0 | 0 | 0 | 0 |
| Full handovers | 0 | 0 | 0 | 0 |
| Grasp episodes with a new pickup reading after turn two | 293 / 1,790 | 1,158 / 9,676 | 14 / 94 | 62 / 559 |

The teacher counted 977 negative rises out of 4,427 pre-close decisions in the raw export (22.07%). For comparison with Stage 1, our audit counts only delivered wrist frames, and includes terminal negative refusals. On all published rows it finds 974 negative rises, 131 negative refusals and 3,434 positives, giving 1,105 / 4,539 (24.34%). Nineteen additional decisions lacked a delivered wrist frame. The raw export contains 465 strict successful recoveries on 451 seeds. The first camera, token, outcome, duplicate and stop gates together leave 153 eligible strict recoveries. Eight fail the displacement check. The clean additions contain 145 strict recoveries across the two splits. [Raw export audit](../../../../runs/frontier-astra/v6c/stage2/source-recovery.json)

The revised teacher accepts a large object whose centroid lies outside the old 80-pixel limit if the fingertip midpoint lies within 15 pixels of its mask and at least 200 target pixels lie between the fingers. In retained training rows **428 of 1,845** shown positive decisions qualify only through this revised rule, including 295 bottle and 73 handover decisions. In validation **18 of 98** qualify, including 10 bottle and two handover decisions. The full native census found 804 such delivered decisions in the raw export. Seventeen positive checks in the clean added strict recoveries require the new rule. [Native rule counts by family](../../../../runs/frontier-astra/v6c/stage2/source-rule-only.summary.json)

Across the combined train / validation action rows, 304 / 16 episodes have an empty close and 238 / 12 have a negative wrist decision. Their union contains 525 / 27 episodes. Of these, 151 / 6 rise, take a fresh pickup reading and ultimately pass. The stricter sequence above also requires seeing and closing successfully on the re-approach. The complete candidate has 856 / 49 full-task rows, of which 92 / 5 are inherited partial prefixes. Full bottle supervision comes from the held sources. [Recovery breakdown by task and rung](../../../../runs/frontier-astra/v6c/stage2/recovery.json)

## Displacement at the re-read

Native timelines identify the target body at reset and the exact physics step of the pre-action top frame. Eight training rows moved more than 1 cm and were excluded. XY and XYZ tests selected the same eight. No validation row exceeded the threshold. The closest provisional measurement to the boundary was 0.662 mm away. An independent pass over the published final pair found **0/141 training and 0/6 validation strict recoveries** over 1 cm. Maximum retained XYZ displacement was 9.338 mm in training and 6.223 mm in validation. The teacher still projects the reset target position. This test measures net translation, so smaller errors and occlusion can remain. None of the original 13 displaced Stage 1 labels appears in v7w2, even by task and seed. [Final native frames and measurements](../../../../runs/frontier-astra/v6c/stage2/displacement-native.json) · [Pre-filter native frames and measurements](../../../../runs/frontier-astra/v6c/stage2/provisional-native.json)

| Excluded v7w2 native row | Reset-to-read displacement (mm) |
|---|---:|
| `bottle_placement.grasp_lift-s4499-mild-unaided-true-misread-t11` | 11.12 |
| `bottle_throw.grasp_lift-s9583-strong-unaided-true-misread-t11` | 13.08 |
| `spell.grasp_lift-s3084-strong-unaided-true-misread-t10` | 25.82 |
| `spell.grasp_lift-s5189-strong-unaided-true-misread-t11` | 14.25 |
| `spell.grasp_lift-s5248-mild-unaided-true-misread-t11` | 12.95 |
| `spell.grasp_lift-s5875-mild-unaided-true-misread-t10` | 27.83 |
| `spell.grasp_lift-s7598-mild-unaided-true-misread-t11` | 26.91 |
| `spell.grasp_lift-s9484-mild-unaided-true-misread-t10` | 14.44 |

## Validation and handoff

For all 1,790 / 94 added episodes, native archives supplied 14,821 / 788 byte-identical executed input cells and raw assistant replies, 13,031 / 694 exact following feedback messages, and 24,209 / 1,290 matching camera labels and image paths. Every reset matched the production prompt formatter. Across the combined splits, 111,604 / 6,121 source cells and 93,908 / 5,147 following observation pairs matched. The final SFT action has no subsequent feedback message in its row. [Source and native provenance](../../../../runs/frontier-astra/v6c/stage2/provenance.json)

The whole-file content audit found zero rows with unsupported first XYZ targets, backward-solved probes, scripted metric corrections, assertions, premature tolerance claims, missing correction branches or unguarded hold claims. It found 7,291 / 442 wrist-equipped action rows and 22,408 / 1,315 wrist frames. Every row uses the accepted unaided contract. Both splits have zero forbidden seeds and zero shared seeds, row IDs, episode IDs or images. The independent cross-check found zero matches to 4,199 distinct task/seed pairs in six local benchmark files. [Content audit](../../../../runs/frontier-astra/v6c/stage2/content-audit.json) · [Benchmark and physical-trace cross-check](../../../../runs/frontier-astra/v6c/stage2/split-crosscheck.json)

The collator audit verified 121,133 / 6,645 assistant label spans and measured maximum runtime inputs of 24,572 / 24,399 tokens against the 24,576 limit. It checked real-image input IDs and label arrays on one complete training row from each of 11 image roots. The cloud inventory resolved all 185,211 image references to 184,113 distinct objects, including 25,499 v7w2 images. All 10,293 referenced warm objects matched the local files by size and MD5. [Tokens and labels](../../../../runs/frontier-astra/v6c/stage2/labels.json) · [Image audit](../../../../runs/frontier-astra/v6c/stage2/image-audit.json) · [Eleven image mounts](../../../../runs/frontier-astra/v6c/stage2/handoff-roots.json)

The longest training row also passed real-image collation with all 22 PNGs and all 14 assistant spans. Its final supervised token is the turn closer, followed by a masked newline, and four token positions remain. [Boundary-row receipt](../../../../runs/frontier-astra/v6c/stage2/real-row-audit.json)

The lead reviewed this result and kept v6e on Stage 1. The trainer can read `train.jsonl`, `validation.jsonl`, their XZ copies, `handoff-roots.json` and `uploaded.json` under **`gs://abc-gwarm-data-c3-0/v6e-stage2-a272fbdc3a55/`**. Object sizes and GCS MD5 checksums for all four split files match their local byte streams. Use the supplied split; it keeps all occurrences of a scene seed together. [Object generations and digests](../../../../runs/frontier-astra/v6c/stage2/uploaded.json)

| Split | JSONL SHA-256 | XZ SHA-256 |
|---|---|---|
| Train | `3bb3c4df5a25556e84a7ac618ede9a0439999c278eb5e5a853ead61471c572c1` | `a272fbdc3a5548917c23588e8e9375fc8de7a7779b37f482eccdd1409f3f5383` |
| Validation | `a2590c2ab1ea04e75fc11e75bd0f6a84c51728edc603b47651036f214bd98f78` | `7056263462bd18564482e17e2fe3aec5e17d85c8b33c28f166a23276b7c885e6` |

From `abc-halo/`, run `bash experiments/frontier/astra/v6c/intake-stage2.sh` with the held source pools, local evaluation suites and read access to the teacher bucket. The script verifies the input digests, computes the native exclusions before adding any rows, builds the explicit pair and runs the independent checks. Upload is a separate handoff step. [Rebuild script](intake-stage2.sh) · [Pinned teacher inputs](v7w2-inputs.sha256)
