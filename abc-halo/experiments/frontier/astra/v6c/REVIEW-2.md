# Expanded candidate following the second review

**Superseded history.** The accepted v6e dataset, limits and rebuild command are documented in the [Stage 2b report](STAGE-2B.md).

The [training split](../../../../runs/frontier-astra/v6c/revised/train.jsonl.xz) and [validation split](../../../../runs/frontier-astra/v6c/revised/validation.jsonl.xz) are an explicit pair. This candidate restores eligible v6c groups and adds the published v7 student and bottle stages. It is awaiting the teacher’s wrist-directed correction data and the lead’s decision on compute.

## What entered the candidate

The previous builder accepted from-scratch reach, touch and v7 grasp trajectories. It excluded entire groups of restored starts because their reset prose included the actual unseen metric displacement. It excluded goal stops because they used a preset camera scale, and full-task trajectories because some probes were solved backwards from the final grasp. This iteration checks the individual source and turn. The build keeps the v7 version when the same episode is available from both versions, with remaining eligible v6 episodes retained. All numbers below refer to the same **scene-seed training partition** of the source and candidate. Original v6c’s published random-by-episode partition has different membership.

| v6c source | Original train rows | Kept from v6c | Replaced by v7 on the same episode | Excluded and why |
|---|---:|---:|---:|---|
| Scratch | 3,789 | 3,279 | 68 | 442 used the aided SDK |
| Reach supplement | 3,237 | 2,866 | 0 | 371 aided |
| Student restored starts | 3,228 | 1,708 | 1,520 | All represented. Remove the reset prose giving unseen metric displacement, retain measured-pose probes and camera fit. |
| Bottle restored starts | 79 | 46 | 33 | All represented. These start at the last bottle. |
| Goal starts | 2,350 | 563 | 0 | 1,239 used an unmeasured camera scale for an initial motion. Another 548 failed the replacement image, height or open-hand test. The 563 retained rows had a settled pass after a zero-motion stop. |
| Recorded trajectories | 1,080 | 0 | 0 | 791 unaided rows used a backwards-solved probe and 289 were aided. |
| v5 full-task supplement | 163 | 156 | 0 | 7 aided. Of the 156, 70 check the final placement and 86 end at release as explicitly identified action prefixes. |
| Perception | 7,448 | 6,463 | 0 | 985 aided. Additional unique unaided QA rows are selected from the same perception pool, by deterministic hash, to target 35% in each split. |

The [manifest](../../../../runs/frontier-astra/v6c/revised/build.json) lists disposition counts for both splits. The cross-source audit recognizes the known back-solved probe implementations from the emitted program and advance landing description. It also checks whether first offsets in the generic calibration template fall outside its independent probe generator’s envelope. All 1,134 original trajectory-stage rows match, including all 104 unaided handovers and 723 other unaided episodes. No other original v6c group or raw v7 stage matched. These checks establish coverage of the inspected generators. Arbitrary unknown generators could conceal their dependency without those signatures.

## Recoveries and target readings

The [recovery audit](recovery.py) joins the episode with its own source stage’s phase trace and after-episode settled verdict. A failed close requires measured empty fingers following closure. An empty grip detected after a later standalone lift is reported separately. A negative pre-close wrist observation is counted at the wrist-decision turn, including the third refusal that stops. The audit distinguishes pickup target coordinates newly assigned from a current top view from carried coordinates and destination readings.

For the strict recovery count, the next pickup reading occurs before a successful close, from a higher measured tool pose than at the miss, and the source episode passes after settling. Height is a reproducible proxy for having made viewing room. Image clearance itself is not independently segmented in that count. Prefixes cannot earn credit for a later pass. A lateral move after reacquisition overhead is counted separately from a lateral correction measured directly through the wrist camera.

In the earlier fixed training split, 55 of 3,883 wrist decisions were negative across 19 episodes. None of those 19 passed. Across all action tasks, 123 episodes had either a failed close or a negative wrist reading. Of those, 25 reacquired the target from a higher measured pose and six then passed. Only 427 of 3,634 grasp-related episodes re-read the pickup target after turn two. The 46% QA share in that build was an incidental result of dropping action stages.

## Revised counts and training decision

The candidate contains **21,722 training rows** and **1,202 validation rows**. Perception questions account for 7,603/21,722 (35.00%) and 421/1,202 (35.02%) respectively. We added 1,140 distinct train and 45 distinct validation questions. No action episode was removed to hit that ratio.

| Full-task training coverage | Terminal settled passes | Terminal failures | Release-action prefixes |
|---|---:|---:|---:|
| Put-relative | 357 | 65 | 86 |
| Grab-from-clutter | 108 | 11 | 0 |
| Bottle placement, last-bottle starts | 76 | 6 | 0 |
| Bottle throw, last-bottle starts | 30 | 4 | 0 |
| Handover | 0 | 0 | 0 |

There are 657 terminal full-task rows plus 86 release prefixes. The wrist sources contribute 49 bottle-placement and 21 bottle-throw terminal training episodes. A last-bottle start does not demonstrate clearing an entire scene from reset.

| Executed event or sequence | Training | Validation |
|---|---:|---:|
| Episodes with a measured empty close | 290 | 15 |
| Episodes with a negative pre-close wrist decision | 61 | 2 |
| Episodes with either miss | 340 | 17 |
| Either miss → fresh pickup reading before regrasp | 84 | 2 |
| Either miss → fresh pickup reading → settled success | 16 | 0 |
| Either miss → fresh reading from a higher pose | 73 | 2 |
| Either miss → fresh reading from a higher pose → settled success | 13 | 0 |
| Grasp-related episodes with a new pickup reading after turn two | 865 / 7,886 | 48 / 465 |
| Negative pre-close wrist decisions | 177 / 5,985 (2.96%) | 6 / 362 (1.66%) |
| Negative wrist → higher pose → fresh pickup reading → settled success | 2 | 0 |

Of the 13 strict training recoveries, six are touch, five grasp-lift and two carry-to. None is a full-task success. For training wrist negatives, 119 nonterminal decisions raised the hand at its current XY, and 58 terminal third refusals stopped. The subsequent lateral corrections used the overhead view. There are **zero immediate wrist-measured lateral corrections**. The two settled successes after a negative wrist decision come from different restored states on the same scene seed, 5027. Inspect `grab_from_clutter.grasp_lift-s5027-strong-k1-t3-teach-t10` and `grab_from_clutter.grasp_lift-s5027-strong-k1-t5-teach-t10`. [Per-rung and per-stage event counts with example IDs](../../../../runs/frontier-astra/v6c/revised/recovery.json)

The lead requested a future teacher stage with a measured wrist-to-tool map, a lateral correction and a second wrist look. Its intended negative-decision share is roughly 20–30%, with successful corrective trajectories and full-task examples for all five families. That stage is pending. No corrective outcomes were relabeled or oversampled for this candidate.

## Standing controls

| Check | Training | Validation |
|---|---:|---:|
| Rows with a literal first target XYZ or known back-solved probe | 0 | 0 |
| Rows claiming the scripted lateral correction in centimetres | 0 | 0 |
| Rows with assertions, an advance alignment verdict, or a missing corrective branch | 0 | 0 |
| Two-way error checks | 44,041 | 2,411 |
| Holding claim sites with a live finger-width check | 7,486 | 450 |
| Holding claim sites lacking a live check | 0 | 0 |
| Wrist-camera episodes / action episodes | 5,501 / 14,119 | 348 / 781 |
| Wrist frames | 16,600 | 1,001 |
| Negative pre-close wrist decisions | 177 / 5,985 | 6 / 362 |
| Wrist-negative episodes with raised fresh read and settled success | 2 | 0 |

The maximum actual Gemma training input is 24,564 tokens; validation peaks at 24,206. Across the splits the full-file label audit checked 108,541 assistant spans. All 155,792 image references resolved. Row IDs, episode IDs, scene seeds and image paths have zero train/validation overlap. [Action and split audit](../../../../runs/frontier-astra/v6c/revised/content-audit.json) · [Unfiltered source-probe audit](../../../../runs/frontier-astra/v6c/revised/probe-sources.json) · [Image audit](../../../../runs/frontier-astra/v6c/revised/image-audit.json) · [Gemma label and length audit](../../../../runs/frontier-astra/v6c/revised/labels.json)

## Reproduction

From `abc-halo/`, run `bash experiments/frontier/astra/v6c/revise.sh`. The command uses the pinned fixed splits, existing v6c source and teacher record files, the original Gemma warm perception pool and the three published v7 stage records. It rebuilds locally and verifies content, source probe signatures, image references, seed separation, exact Gemma lengths, training label spans, and the event-order recovery counts. The training host uses the explicit-pair loader in the [previous report](README.md) with image roots from the [source mapping](sources.py) for every retained stage plus the original gwarm perception images.
