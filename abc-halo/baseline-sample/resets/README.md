# Diverse resets: does starting mid-task give GRPO a signal?

The owner's question: do diverse reset states (OmniReset, arXiv 2603.15789) put
the base model inside the 20-80 % pass band somewhere, so GRPO can start without
a supervised warm start, or is a warm start still required first?

## Answer

**Only for the last step of a task.** Starting with the object already held near
its goal (`near_goal`) puts base Qwen3.5-9B in the band, with or without the
training aids: 0.39 / 0.29 / 0.21 pass rate unaided by offset bin (n = 112 each),
with reward variance in 33 of 42 groups. **Nothing that needs the model to reach
or grasp gets a signal.** A gripper 1-25 cm from the object (`near_object`):
0 passes in 528 episodes. An object already held anywhere in the workspace
(`stable_grasp`): 1 in 240. Random arm poses (`reaching`): 0 in 176. The plain
task on the same scenes: 0 in 160.

So resets do not replace the warm start. The skill that blocks every task,
turning what the top image shows into a workspace position and closing the
gripper there, gets no gradient from any reset type, because the model never
completes a grasp from any start we can give it. A supervised warm start (the
teacher's demonstrations) is still required first for reaching and grasping.
Resets add one thing GRPO can learn from the first step: carry a held object a
few centimetres and release it over the goal. Use `near_goal` rows in the first
GRPO stage beside the warm-started skills, not instead of them.

## What was measured

Base `Qwen/Qwen3.5-9B` served by vLLM (`infra/serve.sh`), image observation,
groups of 8 per row, through `abc_code` and Halo's own eval episode loop
(`rollouts/rollouts.py`). Contract: the frozen `minimal_v2` contract
(`signal/configs/signal-v2-frozen.yaml`: T=0.7, 7 turns, 15k-token episodes)
unless marked T=1.0 (`configs/resets-v2-t10.yaml`, same with T=1.0, run by
signal on `abc-signal`). Aided = `minimal_v2` (painted fingers,
`marker_position`); unaided = `minimal_v2_unaided` (the deployment profile).
Rows: `rows/study.jsonl` (6 groups per type and bin over the five core tasks, train
seeds 0-9, `mild`, plus one plain row per task) and `rows/ext.jsonl` (8 more
groups per near_goal bin and for stable_grasp, seeds 10-39, run unaided only).
Bottle_placement rows of the T=1.0 run and of an earlier T=0.7 aided run failed at
reset (cross-machine snapshot mismatch, fixed in 881d9e14) and are left out of
those runs' numbers.

Pass rate (passes / episodes) and groups with non-zero reward variance:

| Type and bin | aided T=0.7 | aided T=1.0 | unaided T=0.7 (study + ext) |
| --- | --- | --- | --- |
| near_goal 0-2 cm | 27/48 = 0.56, 6/6 | 25/40 = 0.62, 4/5 | 44/112 = 0.39, 13/14 |
| near_goal 2-8 cm | 15/48 = 0.31, 6/6 | 6/32 = 0.19, 4/4 | 32/112 = 0.29, 10/14 |
| near_goal 8-15 cm | 5/48 = 0.10, 4/6 | 5/32 = 0.16, 4/4 | 24/112 = 0.21, 10/14 |
| stable_grasp | 0/48, 3/6 | 0/40, 1/5 | 0/112, 4/14 |
| near_object 1-5 cm | 0/48, 1/6 | 0/40, 1/5 | 0/48, 1/6 |
| near_object 5-10 cm | 0/48, 0/6 | 0/40, 1/5 | 0/48, 1/6 |
| near_object 10-25 cm | 0/48, 1/6 | 0/40, 1/5 | 0/48, 1/6 |
| reaching | 0/48, 0/6 | 0/40, 1/5 | 0/48, 0/6 |
| plain task (no reset) | 0/40, 1/5 | 0/40, 2/5 | 0/40, 1/5 |

The earlier aided T=0.7 run (bottle_placement excluded) agrees: near_goal 28/104,
stable_grasp 1/40, near_object 0/120. Full tables, per task and split by whether
a bare release solves the state: `results/*.json` (`analyze.py`).

Near_goal by task (aided T=0.7 + T=1.0 / unaided): bottle_placement 18/40 / 41/88,
bottle_throw 33/64 / 31/80, handover 21/64 / 18/56, grab_from_clutter 2/32 / 8/64,
put_relative 9/48 / 2/48. Groups with variance in stable_grasp come from partial
native reward, not passes (handover pays for travel toward the far side, mean
objective 0.13-0.17 there with no pass).

Aided vs unaided: the gap is small where the gripper already holds the object
(near_goal 47/144 = 0.33 aided vs 100/336 = 0.30 unaided over all bins at T=0.7) and invisible where
nothing passes. The recommendation below holds for unaided rows.

## What the model does (trajectories read: 5+ per condition, `excerpts.py`)

- **near_object**: the first cell throws the head start away. The frozen SDK text
  teaches "measure s with one 5 cm x move" first, and the model does it from
  anywhere: `robot.move(right=(0.20, 0.0, 0.10)); g0 = marker_position(...);
  robot.move(right=(0.25, 0.0, 0.10))`, lifting the gripper off a bottle it
  started 3 cm from. Unaided it maps the image straight to metres: "Can is at
  (380, 460) in the image, which is approximately (0.38, 0.46) in workspace",
  then `robot.gripper(left=0.0)` on air and "The left gripper is now closed and
  grasping the can".
- **reaching**: the same probe-then-guess pattern from wherever the arms start;
  `target = (420, 300)` read by eye, one servo step, then a grasp that misses.
- **stable_grasp**: the model opens the gripper early: after the feedback
  "something is between the fingers" it writes `robot.gripper(left=1.0)  # Open
  the left gripper to release the mustard`, far from the goal; drives to a guessed bin position (`robot.move(left=(0.5, 0.0, 0.1))  #
  Move towards the bin, roughly center-right`), then loops on unverified grasps
  of the dropped bottle for the remaining turns. In the one pass (handover,
  aided) it does a real exchange: the right gripper closes on the can held by
  the left, the left opens, the right carries it.
- **near_goal**: passes are deliberate releases over the goal ("The left arm is
  holding a bottle near the bin." then `robot.move(left=(0.30, 0.05, 0.15))  #
  Move left arm over the bin to drop the bottle it's holding`), and some are
  incidental: the arm is driven toward the bin, the feedback warns it is blocked
  about 8 cm from its commanded pose, and the bottle falls in. Failures
  drop the object short (clutter: the yogurt lands beside the box) and then
  cannot pick it up again, which is the near_object skill it lacks. In handover
  near_goal the model several times reruns a full handover instead of setting the
  object down.

## What resets cannot fix

Reading a target in the image and moving the gripper there (signal measures the
closed-loop target reading at median 94 units off on the 0-1000 scale), and
closing on it. No start state we can build shortens that skill to one the model
completes: from 1-5 cm away it still moves away first and guesses. Resets also do
not fix the habits seen in every condition: claiming success without checking,
opening the gripper before the goal, and spending turns on the scale probe after
the state is already favourable.

## Recommended reset mix for the first GRPO stage

Run it after (or beside) the teacher's SFT warm start, with rows at least half
unaided (`minimal_v2_unaided`):

| Rows | Share | Why |
| --- | --- | --- |
| near_goal 2-8 cm, release fails | 35 % | in the band (0.29-0.35), most groups carry gradient, needs a carry before the release |
| near_goal 8-15 cm | 30 % | 0.10-0.21, the harder end of the same skill |
| near_goal 0-2 cm | 15 % | 0.39-0.62; mostly states a bare release solves, so capped |
| stable_grasp | 20 % | no passes yet; the frontier once near_goal is learnt, and the transfer check |
| near_object, reaching | 0 % (eval only) | no gradient: 0/528 and 0/176 |

States a bare release solves (`reset.release_success`) at most 15 % of reset
rows. Leave put_relative out of near_goal (2/48 unaided, and its 24 cm acceptance
cone makes the offset meaningless: a release solves 11 of 15 of its states) and
prefer bottles and handover, which carry most of the passes. Revisit near_object
after the warm start: if the SFT model passes it at 20-80 %, it becomes the next
stage. Watch handover's partial travel reward on reset rows (a held object
carried across the line earns up to ~0.9 improvement without being set down):
grade reset rows by success, or monitor the share of reward that comes without
success (Q17).

## Anti-gaming audit

`audit/` (all 193 near_goal and stable_grasp states of seeds 0-9, one cell each
through `AbcCodeEnv`, `minimal`): `done()` at once succeeds 0/193. Opening both
grippers then `done()` succeeds on near_goal 0-2 cm (handover 5/6, bottle_throw
3/3, put_relative 5/5, bottle_placement 0/1), on put_relative's wider bins (4/5,
2/5), on 1/8 clutter 2-8 cm, and never from stable_grasp (0/117). The generator
records the same outcome per state (`release_success`).

## Reproduce

```bash
# states and rows (CPU, ~20 s per scene and 4 types; seeds 0-9 x 5 tasks ~20 min on one core)
ABC_ROOT=... uv run python scripts/make_reset_states.py --out runs/resets/local-yield --seeds 0-9 --per-type 3
uv run python baseline-sample/resets/make_study_rows.py --rows runs/resets/local-yield/rows.jsonl \
    --per-bin 6 --controls 1 --sdk-profile minimal_v2 --out baseline-sample/resets/rows/study.jsonl
# audit (CPU, ~6 min for 193 states)
ABC_ROOT=... uv run python baseline-sample/resets/audit.py --states runs/resets/audit_states.jsonl --out runs/resets/audit
# rollouts on one H100 VM with Qwen3.5-9B served (infra/sky/gpu.sky.yaml, infra/serve.sh)
bash baseline-sample/resets/run_study.sh minimal_v2 study           # 424 episodes, 10-15 min
bash baseline-sample/resets/run_study.sh minimal_v2_unaided study   # 424 episodes, 10-15 min
bash baseline-sample/resets/run_study.sh minimal_v2_unaided ext     # 256 episodes, ~8 min
uv run python baseline-sample/resets/analyze.py <run dir> --rows baseline-sample/resets/rows/<rows>.jsonl
```

Snapshots are format 2 (881d9e14); `refresh_rows.py` rebuilds a rows file's
states after a format change (deterministic: parameters must come out equal).

Cost: one spot H100 (a3-highgpu-1g) for 57 min, SkyPilot estimate $2.77, covering
serving, four runs (1,528 episodes) and setup. The T=1.0 run shared signal's VM.
