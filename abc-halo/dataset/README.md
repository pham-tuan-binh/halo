# The training set, in one command

```bash
bash abc-halo/dataset/generate.sh abc-halo/dataset/teacher.yaml OUT          # N from the config
N=500 bash abc-halo/dataset/generate.sh abc-halo/dataset/teacher.yaml OUT    # a small run
```

One scripted teacher plays seeded episodes drawn from one config (`teacher.yaml`). It sees the simulator but
writes only what the images and the robot state show. The same command keeps the episodes that pass the
selection rules and cuts them into training rows. It adds single-image perception questions from the same
frames, splits by seed, and writes a report. Nothing comes from earlier runs, buckets or another model.

The eight steps, and the function that does each:

1. **Draw a scene.** `draw.draw_specs`: the config's mix of start kinds, rungs and families becomes one spec per
   episode (task, seed, perturbation, start, landing offset, a stale first reading or not). Episode i depends
   only on (`generator_seed`, i), so any N is a prefix of a larger run and shards can run on different machines.
2. **Peek.** `abc_rl.teacher.TeacherPolicy.act` reads the truth for the image the model sees: where the target
   and the grasp point appear, projected into the image (`_absorb_images`, the readings).
3. **Decide the next step.** The teacher's phase (probe, go, check, wrist check, grasp, carry, place, verify,
   stop) picks what this turn does from the previous cell's printed result, as a model would read it.
4. **Write the turn as plan + cell.** The plan text (`teacher/plans.py`) states the readings; the cell
   (`teacher/cells.py`) computes from them in code.
5. **Run it for real.** `play.play_episodes`: every cell executes through the harness in the simulator, and the
   next turn sees the feedback it produced.
6. **Check for cheating.** `generate.stage_check`: leak scan (no privileged number in any cell), causal replay
   (changing a reading changes the cell's action), contamination against the eval and held-out seed bands, and
   the wording scans (`scans.py`: "between the fingers" after an empty close, the stop rule stated twice, a goal
   region as a sentence's subject, "Fresh look:" twice) over the plans as played.
7. **Keep the good ones.** `select.select_episodes`:
   - settled successes, and honest give-ups after a real attempt, at most 10 % per rung × family;
   - at most 5 checks per pickup approach;
   - no recovery that re-read an object that had already moved;
   - no assert, no check without a correcting branch, no claim without a live check;
   - no number the model has not seen (`select.privileged_numbers`): before the object's height is first
     measured, no literal height equal to its true top plus a teacher constant, and no plan stating a
     distance in cm to an object (a restored start's first cell rises from the start pose instead).
8. **Cut into training examples.** `revise.revise_episodes` first writes `revised/<id>`: the played plans with
   the wording fixes applied, exactly as the current teacher writes them (a no-op for episodes it played), so a
   wording fix needs no replay. `rows.make_rows`: one row per kept episode under the training contract;
   exact Gemma tokens; rows over the token limit or reading an image past the image cap are dropped.
   `rows.make_perception` adds the perception questions, and `rows.split_by_seed` writes
   `data/train.jsonl` / `data/validation.jsonl`. `report.write_report` writes `data/report.json`, with the
   wording scans over the final rows (all 0).

Each stage is a function with its inputs and outputs on disk (`specs.jsonl`, `episodes.jsonl` and `episodes/`,
`checks/`, `selected.jsonl`, `data/`). `STAGE=<draw|play|check|select|rows>` reruns one stage from the previous
one's files.
