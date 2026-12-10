# selfwin phase 0: how RL step 70's judged failures end

Source: the per-episode records already held from the judged eval (cap-20 contract, seeds 1-3, 200 items per seed): RL step 70 (`gs://abc-ggrpo-ckpt-0/long12/checkpoint-70` on the merged `one-3980` start) and, for comparison, `one-3980`. Nothing was re-run and no GPU was used.

Command (from `abc-halo/`):

```
R=runs/judged3
python3 experiments/selfwin/failures.py \
  rl70=$R/rl-long12-70/seed1,$R/rl-long12-70/seed2,$R/rl-long12-70/seed3 \
  one3980=runs/one/abc-one/judged/step3980-merged,$R/one-3980/seed2,$R/one-3980/seed3 \
  --json experiments/selfwin/results/phase0-failures.json
```

Every judged item is a `reach` or `reach_above` rung, so the record carries the final grasp-point distance to the target, the target box, both grasp points and the largest object displacement.

## How each failure ended

| | RL step 70 | one-3980 |
|---|---|---|
| episodes / failures | 600 / 261 | 600 / 287 |
| called done() while not there | 211 (0.808) | 224 (0.780) |
| met the target, lost it on the settle after the episode ended | 48 (0.184) | 60 (0.209) |
| ran to the 20-turn cap | 2 (0.008) | 3 (0.010) |
| physics budget | 0 | 0 |
| invalid, or any non-ok cell or no-code turn | 0 | 0 |
| target met at some point in the episode | 74 (0.284) | 87 (0.303) |
| an object moved more than 3 cm | 12 (0.046) | 12 (0.042) |

"Lost on settle": the env ended the episode on success (`terminal_reason: success`) and the settled check after it failed, ending just over 3 cm.

## How far from the target it ended (failures)

| final grasp-point distance | RL step 70 | one-3980 |
|---|---|---|
| < 3 cm | 1 | 3 |
| 3-5 cm | 90 (0.345) | 106 (0.369) |
| 5-10 cm | 34 (0.130) | 44 (0.153) |
| 10-20 cm | 44 (0.169) | 50 (0.174) |
| >= 20 cm | 92 (0.352) | 84 (0.293) |
| median | 11.3 cm | 8.5 cm |

## Wrong object or wrong side

- Each done() failure states an error in its done message. For RL step 70 the stated median is 1.1 cm and the measured median is 17.1 cm. The model believes it is there.
- 136 failures end 10 cm or more from the target. The 12 sampled by hand (seed 2) each name the instructed object in the done message, with an error under 2 cm, while the grasp point sits over another spot.
- For 59 of all failures (0.226; one-3980: 46, 0.160), every arm that moved ended on the other side of the table (sign of y) from a target that sits clearly to one side. These are wrong-object or wrong-arm choices, not precision misses. 59 of the 136 failures at 10 cm or more are of this kind.
- By family (RL step 70): spell 65, bottles 56, handover 46, clutter 42, relative 38, lego_sorting 14.

## Within the model's reach

On the 100 fixed items, which repeat across the three seeds, 55 items fail at least once. 40 of those 55 are met in at least one other seed.

## Reading

- The failures are not unfinished or broken episodes: 0 invalid, 0 bad cells, 2 cap runs.
- About half are precision misses: ending 3-5 cm away, or lost on the settle. The model's own wins on the same rungs show the margin these misses lack.
- About half end 10 cm or more away, a good share of them at the wrong object or on the wrong side. Wins on fresh scenes do show the right identification, but they teach it only indirectly.
- Most fixed-item failures are met in another seed, so sampling the model's own wins can sharpen them.

This does not meet the stop condition, so phase 1 goes ahead.
