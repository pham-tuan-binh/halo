# Astra-style v6c training mix

Use the [training rows](../../../../runs/frontier-astra/v6c/optimized/split/train.jsonl) and [validation rows](../../../../runs/frontier-astra/v6c/optimized/split/validation.jsonl) as an explicit file pair. The [combined export](../../../../runs/frontier-astra/v6c/optimized/train.jsonl) contains both partitions. The image directories added by this build are under [optimized/images](../../../../runs/frontier-astra/v6c/optimized/images). The [manifest](../../../../runs/frontier-astra/v6c/optimized/manifest.json), [per-row edits](../../../../runs/frontier-astra/v6c/optimized/edits.jsonl), [split report](../../../../runs/frontier-astra/v6c/optimized/split/summary.json) and [replay outcomes](../../../../runs/frontier-astra/v6c/replay/attempts.jsonl) accompany the local files.

## Build measurements

| Measure | Result |
|---|---:|
| Train / validation rows | 21,384 / 1,158 |
| Original teacher episodes with revised assistant cells | 13,786 |
| Correction cells with their executed action selected | 13,429 |
| Verified direct stops | 13,704 |
| Direct stops with measured lift and finger gap | 3,049 |
| Teacher episodes replaced by passing wrist replays | 167 |
| Authentic bridge episodes added | 10 |
| Perception questions retained | 7,870 |
| Gemma tokens across both partitions | 188,009,005 |
| Median / p95 / maximum row tokens | 8,727 / 15,270 / 24,513 |

The original full mix contained 195,990,120 tokens. The 167 accepted replays include 47 reach, 43 reach-above, 43 touch and 34 grasp-lift episodes. There are 368 replay wrist frames and 41 authentic wrist frames. In 85 replays the expert corrected a deliberately coarse lateral approach. Across the other 25 attempts, 12 had an empty lift and 13 failed the settled evaluator.

A row-by-row comparison verified the inherited prompts and observations, and confirmed that the complete file contains zero seeds in the reserved eval and held-out bands. The published v6c image references are reused. All 8,303 distinct local perception image paths exist. I checked one remote teacher image per source stage and verified every newly packaged image locally. Halo's Gemma collator reproduced all 13 assistant spans in the authentic bottle-throw smoke row and all four in the wrist-replay smoke row, with zero image tokens carrying loss in either. The reported lengths use the repository's pinned counting convention. The training recipe's additional eight-token margin fits every row.

Full-file SHA-256 is `ac7996ee03e6d1ca585a915188f3749a071de0b576bf8278e5dd8e4596f3a0a7`. Original v6c SHA-256 is `b42b956ed2d93a08f48adc2880aba73f36ebffc29971f53f4ea83cebbe5f328d`. Policy improvement remains to be measured in independent rollouts.

## Source and changes

The original v6c builder selects teacher episodes by stage, outcome, correction count and token length. It mixes complete trajectories with individual perception questions. In the original Astra study, successful traces often put the open hand near the target, requested a wrist view, then used the new image and actual gripper state to choose the next action. The direct handover and clutter demonstrations also show recovery after a failed grip. The [Astra episode report](../README.md) and [original v6c builder](../../../../infra/sft/build_v6b.sh) give the source evidence.

* **Recorded corrections.** In a deterministic half-sample of eligible episodes, an intermediate teacher cell can show the single correction that actually ran. Eligibility requires an explicit printed branch marker in the following successful cell result, an unredacted observation and the known numeric tolerance test. The revised cell checks that same precondition. Its selected motion, exception handlers, output and persistent variables match the recorded path. The build checks the parsed Python for each replacement. Other trajectories retain the full conditional procedure. All inherited system messages, user observations and images are preserved.
* **Recorded stops.** A direct stop requires a positive agent-issued report, settled success, a matching number of turns, and zero additional physics steps between the final observation and the episode end. Its text retains source evidence. Where recorded low and high poses and the current tool state agree, grasp-lift stops explicitly state the measured rise and remaining finger gap. For example, the `grab_from_clutter.grasp_lift` seed 8216 history reports heights of 0.0484 and 0.1281 m and a final opening of 58.9 mm. The terminal target now cites the 8.0 cm rise and that opening before calling `done`. The 108 explicit teacher failure reports remain in the mix.
* **Wrist trajectories.** For 192 train-seed scenes sampled across 24 task/rung combinations, a scripted expert reran the simulator from reset. It used a previously successful teacher tool pose, requested the actual arm camera, and in part of the mix made a coarse lateral approach followed by a correction. A successful rerun replaces its source row. An empty lift or failed settled evaluation keeps the original. These examples teach camera requests and physically executed transitions. Their target coordinates come from the earlier expert trajectory, so their success rate does not measure autonomous visual localization. The 10 authentic Astra rows contain the original bridge messages and actions on seeds 7123 and 7124. Full-task bottle placement still relies on teacher data.
* **Independent validation scenes.** A stable hash assigns a scene seed to one partition across rungs, tasks and perception questions. The splitter verifies that neither episode identifiers nor referenced image paths cross the boundary. The same rule can partition the v6c control when comparing validation losses. For a policy comparison, use matched, independent simulator scenes and the same rollout contract for both checkpoints.

## Train with the existing Halo recipe

Use the pinned Gemma v6c model, training template, context limit and original image mounts. Add the two image directories `astra-v6c` and `astra-frontier` alongside the existing eight under the training host's `IMAGE_ROOT/images`. The v6c paths and mounts are in the [training configuration](../../../gemma-v6c/gemma-v6c.sky.yaml). The two row files contain portable `/MIX/images/...` references. On the training host, copy the row files to the run directory, resolve the references against the assembled image root, and use the existing split loader with its explicit validation-file argument. From the private checkout root, with `DATA` pointing to this build’s optimized directory and `OUT` pointing to a fresh run directory, run

```bash
mkdir -p "$OUT"
cp "$DATA/split/train.jsonl" "$OUT/train.jsonl"
cp "$DATA/split/validation.jsonl" "$OUT/validation.jsonl"
python3 abc-halo/infra/sft/relocate_rows.py "$OUT/train.jsonl" "$IMAGE_ROOT"
python3 abc-halo/infra/sft/relocate_rows.py "$OUT/validation.jsonl" "$IMAGE_ROOT"
python abc-halo/baseline-sample/warmstart/split_rows.py \
  --rows "$OUT/train.jsonl=$OUT/validation.jsonl" --out "$OUT/split" --shuffle --seed 0
```

The normal v6c training entry point consumes `$OUT/split/dataset`. This preparation also checks every image reference on the training host. For a model change, use that model’s processor, template and length counts.

## Reproduce locally

From `abc-halo/`, place the original `gs://abc-gwarm-data-c3-0/v6cmix/train.jsonl` at `runs/frontier-astra/v6c/source.jsonl`. The [bridge exporter](../build_sft.py) supplies `runs/frontier-astra/sft`. Its `tokens.json` is the exact per-row report produced with the pinned Gemma revision and [token counter](../../../../infra/sft/count_tokens.py). Source stage records are under `data/teacher-v6b/records/`. The replay uses CPU MuJoCo with OSMesa.

```bash
base=runs/frontier-astra/v6c
export ABC_ROOT="$PWD/../../.abc" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$PWD/runs/frontier-astra/gl/unpack/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv/bin/python experiments/frontier/astra/v6c/replay.py "$base/source.jsonl" "$base/replay" --workers 4
HF_HUB_OFFLINE=1 .venv-halo/bin/python experiments/frontier/astra/v6c/build.py
.venv/bin/python experiments/frontier/astra/v6c/split.py "$base/optimized/train.jsonl" "$base/optimized/split"
```

A local worker pool stalled after the initial centered pilot. The resumed generator skipped logged attempts. The audit contains a single outcome per sampled source ID. Training and validation files, camera frames and intermediate artifacts are git-ignored.
