# Corrected unaided robot training mix

Stage 2b adds verified recoveries from both teacher wrist exports. The report reconciles every one of the revised teacher’s 735 negative-then-pass episodes and measures the full-task ceiling. [Stage 2b results](STAGE-2B.md)

The second stage uses teacher-v7w2 with native checks for every added episode. The lead retained Stage 1 for v6e after reviewing recovery coverage. [Stage 2 results](STAGE-2.md)

The first published wrist-recovery stage has a separate audited candidate. [Stage 1 results](STAGE-1.md)

The held base restores all original goal-start records. The third review measures the camera prior under perturbation and compares every retained cell and observation with its source. [Third review and held base](REVIEW-3.md)

The second review produced a separate, expanded candidate. Its report includes per-source restoration decisions, executed miss and recovery counts, and the outstanding teacher-data dependency. [Second review](REVIEW-2.md)

The [training rows](../../../../runs/frontier-astra/v6c/fixed/train.jsonl.xz) and [validation rows](../../../../runs/frontier-astra/v6c/fixed/validation.jsonl.xz) are two XZ-compressed JSONL files containing 14,163 and 812 rows. Use them as an explicit pair. [Build manifest and SHA-256 digests](../../../../runs/frontier-astra/v6c/fixed/build.json)

The earlier v6d job uses the separate `optimized/` directory and the builder at private commit `30b02e8a`. This candidate has a different task distribution. Of 260 full-task training trajectories, 224 are put-relative and 36 are grab-from-clutter. It has **zero end-to-end training trajectories for handover, bottle placement or bottle throw**. It contains rung supervision for these families. Evaluate each full task separately before treating this as a candidate for deployment.

## Decisions made from the review

1. **First move.** Every action episode starts with three local calibration motions relative to logged tool poses. The first cell collects images and tool positions. The following cell fits the image-to-workspace map. The builder excludes the 167 old wrist replays and source stages whose initial strategy could depend on a hidden restored pose or target. The teacher used simulator reachability to select an executable probe and the side of the target to pick one probe direction.
2. **Metric corrections.** No old injected-offset example enters the mix. The original correction code calculates image displacement, compensates for the difference in height, and converts the displacement to metres using the measured map. Probe distances and lift distances are chosen actions. The teacher's pixel positions, object orientations and approximate heights are supervised visual labels. In particular, the generator rounds object height from simulator truth. This is a working height estimate for projection. The exact physical height is not uniquely observable from an uncalibrated image.
3. **Decision before motion.** The correction code retains both outcomes of its error test. A model can execute a correction if its measured error exceeds tolerance. The audit distinguishes an advance declaration that alignment is within tolerance from conditional instructions describing what to do if it is. It parses every episode cell and inspects the model-facing text.
4. **Stop checks.** Grasp-lift stops re-read the live finger gap. An extra 882 carry cells previously allowed a holding claim on position alone. On the success path they now read the gap and require it to exceed 5 mm. Otherwise they print the uncertainty and request a wrist view. That edit requires an already delivered gap above the threshold and a motion-free path from that observation to the original stop. Falling outside the position tolerance retains the original corrective action. These newly added empty-grip fallbacks were not executed in the recorded demonstrations. A nonzero finger gap alone cannot identify which object is held.
5. **Wrist images.** The mix uses the teacher's v7 scratch recordings of actual wrist views around grasping, lifting and release. It contains 3,866 wrist-camera episodes among 8,136 action episodes. The other 6,839 rows are single-turn perception questions. This build generated no new simulated wrist frames. [Teacher generation and selection procedure](../../../../infra/sft/build_v7.sh)
6. **Authentic demonstrations.** Both seeds from the earlier interleaved Astra session are excluded as a source of demonstrations. Every action trajectory is teacher-generated. There are 5,123 distinct action-episode seeds in training and 269 in validation. Those counts do not constitute evidence about the success rate of an independently acting model.

## Whole-file results

| Content check | Training | Validation |
|---|---:|---:|
| Action episodes | 7,700 | 436 |
| Rows with an absolute first XYZ target | 0 | 0 |
| Rows claiming a scripted lateral correction in cm | 0 | 0 |
| Rows containing an assertion or a premature alignment verdict | 0 | 0 |
| Correction cells retaining both branches | 28,588 | 1,619 |
| Holding claim sites with a live gap check | 3,451 | 232 |
| Holding claim sites lacking that check | 0 | 0 |
| Episodes with wrist images | 3,634 | 232 |
| Episodes without wrist images | 4,066 | 204 |
| Wrist frames | 10,947 | 677 |
| Assistant spans checked against the training mask | 62,711 | 3,600 |
| Maximum tokens at training time | 24,564 | 24,206 |

The audit found no shared seed, episode, row ID or image path across the splits. Every row matched the unaided v3 system prompt. The conditional phrase “within tolerance” still appears in 1,297 training turns and 83 validation turns, describing both possible outcomes. Across both files all 95,107 image references resolved. Local image headers were checked individually. Remote checks covered every object's presence and nonempty size, each source's renderer dimensions, and sample headers per camera and source. Exact tokens were checked for every row against the pinned Gemma tokenizer and template. Halo adds one runtime token to each row. [Content](../../../../runs/frontier-astra/v6c/fixed/content-audit.json) · [Images](../../../../runs/frontier-astra/v6c/fixed/image-audit.json) · [Gemma labels](../../../../runs/frontier-astra/v6c/fixed/labels.json)

## Reproduce and load

From the `abc-halo/` directory run

```bash
bash experiments/frontier/astra/v6c/rebuild.sh
```

The command uses local CPU workers, the project’s two existing Python environments, the cached Gemma processor and read access to the existing project image buckets. It checks the hashes of the two source datasets, rebuilds the splits, then runs content, image and Gemma label checks. [Builder](build.py) · [Content audit](verify_content.py) · [Image audit](verify_images.py) · [Exact counts and training-label audit](verify_labels.py)

For training, decompress each split into its own JSONL file on the training host. Point the standard image root at `gwarm`, `v6-scratch` and `v6b-reach` from v6c and add `v7-scratch` from `gs://abc-teacher-v6-0/teacher-v7/scratch/sft-c3/images/`. Set `DATA` to the fixed build directory and `OUT` to a fresh training directory. From the private checkout root run

```bash
mkdir -p "$OUT"
for split in train validation; do
    xz -dc "$DATA/$split.jsonl.xz" > "$OUT/$split.jsonl"
    python3 abc-halo/infra/sft/relocate_rows.py "$OUT/$split.jsonl" "$IMAGE_ROOT"
done
python abc-halo/baseline-sample/warmstart/split_rows.py \
    --rows "$OUT/train.jsonl=$OUT/validation.jsonl" --out "$OUT/split" --shuffle --seed 0
```

The candidate requires a separate compute decision from the lead. Its training and evaluation are outside this rebuild.
