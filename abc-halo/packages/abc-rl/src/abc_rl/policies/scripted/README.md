# Scripted controllers

`abc_rl.policies.scripted` holds controllers that drive the robot only through
the public SDK. Each one is a `contract.Policy` whose `act()` returns Python
cells, the same kind a model would write. The cells run through
`AbcCodeEnv.step` → `HarnessSession` → sandbox → `AbcBackend`, via the shared
`run_episode` loop. The cells use only what the SDK returns: RGB-D frames with
calibration, proprioception (`gripper_width_m`, poses) and `MotionResult`
feedback. The policy object branches only on the observation's feedback text
and cell status. No simulator state is read anywhere.

| Spec | Task | Purpose |
|---|---|---|
| `scripted:handover` | `handover` | Mid-air bimanual transfer of a lying object, then a place on the far side |
| `scripted:handover_drop` | `handover` | The same controller with an injected fault: the giver opens before the receiver closes |
| `scripted:bottle_place` | `bottle_placement` | Bring-up: find the bin and the bottles, drop bottles in the bin, command one unreachable target on purpose |

All three set `env_overrides = {"enable_depth": True}`; `run_episode` applies
it before reset. The top camera is RGB-D, like the D405 on the real robot.

## Quickstart

```bash
uv run abc-rl run --task handover --policy scripted:handover --seed 5 --out runs/scripted_handover_seed5
# terminal_reason='success' native_reward=1.0 handover_verdict='completed' turns=7 physics_steps=21590
uv run abc-rl run --task handover --policy scripted:handover_drop --seed 5 --out runs/scripted_handover_drop_seed5
# terminal_reason='agent_done' native_reward=0.72 handover_verdict='dropped_during_transfer'
uv run abc-rl run --task bottle_placement --policy scripted:bottle_place --seed 0 --out runs/scripted_bottle_seed0
# native_reward=0.67 (4 of 6 bottles in the bin)
uv run abc-rl rerun runs/scripted_handover_seed5          # reproduced=True n_diffs=0
uv run abc-rl batch --task handover --policy scripted:handover --seeds 0-39 --batch-id scripted_handover_batch
```

Each run directory holds `episode.json`, `images/`, `video.mp4` and
`replay.html`. The annotated top views shown by the cells are the
`t*_image.png` files.

Tests: `uv run pytest packages/abc-rl/tests/test_scripted.py` (7, no
simulator, under 1 s) and `abc-rl/tests/test_scripted_sim.py` (3, `slow`, about
75 s).

## Layout

The cells are plain files in `cells/`. `load_cell(name)` returns the file text
without its `# ruff:` line, so the replay shows exactly that text.

| Cell | Content |
|---|---|
| `perception.py` | `cloud`, `find_objects`, `describe`, `overlay`: depth segmentation in numpy |
| `motion.py` | `park`, `grasp_quats`, `approach_along`, `gap_m`, `quat_z`, `other` |
| `handover.py` | `plan_handover`, `giver_candidates`, `receiver_quats`, `locate_receiver_station` |
| `handover_look/pick/exchange/place.py` | One cell per stage; `handover_relook.py` for a retry, `handover_abort.py` when the exchange cell stops early |
| `handover_exchange_drop.py` | The fault-injected exchange |
| `bottles.py`, `bottle_look/place/check.py` | Bin and bottle detection, pick, carry, release |

The cells print `key=value` status lines, for example `pick arm=right
gap_m=0.0394 holding=True` and `released transfer_holding=True`.
`base.parse_feedback` reads those lines back from `obs.feedback`. A model
reading the same feedback has the same information.

## Perception

The arms are first raised to a park pose: tool at (−0.025, ±0.40, 0.61) m.
At the reset pose the arms hide objects near y = ±0.35 from the top camera.
After parking, `robot.look("top", depth=True)` is deprojected into a
workspace-frame cloud. Points 3 mm–0.32 m above the table inside the table
rectangle are labelled after a 2 px dilation. The dilation joins thin parts
such as whisk wires. Each component is then described:

- Centre: the midpoint of the extent along the principal axes for lying
  objects. Standing objects use the centroid of their top 25 %, because the
  camera looks down at 60° and sees one side.
- Axis yaw: PCA of the xy points.
- Height: 98th percentile of z.
- Width and height profile: 1 cm stations along the axis.

Accuracy against simulator ground truth, measured in
`runs/scripted_scratch/perc_eval.py` (analysis only, not part of the
controller), with the arms parked:

| Objects | Detected | Centre error (median / p90 / max) | Yaw error | Height error |
|---|---|---|---|---|
| Handover, lying (21, seeds 0–39) | 21/21 | 1.4 / 6.9 / 12.5 mm | 0.9 / 1.6 / 3.7° | 2.3 / 8.1 / 9.3 mm |
| Handover, standing (17) | 17/17 | 7.6 / 9.9 / 27.2 mm | – | 1.1 / 5.1 / 15.5 mm |
| Bottles (51, seeds 0–9) | 49/51 | 1.5 / 2.3 / 3.1 mm | 0.7 / 1.6 / 2.2° | 1.0 / 1.7 / 2.2 mm |
| Bin (10) | 9/10 | 18.7 / 21.8 / 22.3 mm (rim-ring centre) | – | – |

Ground truth is the centre of the collision-mesh extent. Lying ladles and
whisks show the largest centre errors because the 5 mm handles are 1–2 px wide
at 0.4 m. The two missed bottles touch the bin and merge with it.

## Handover strategy

1. **Plan** (`plan_handover`). The giver is the arm on the object's side.
   Stations are 1 cm slices of the width profile narrower than 7.5 cm. Station
   pairs are 10–16 cm apart. Each pair is ranked by `|s_giver| + 0.5
   |s_receiver|`, plus penalties for parts thinner than 2 cm (they slip) or
   wider than 5 cm (they fill the gripper). Standing objects are refused, and
   so are objects without such a pair; the controller then calls `done()`
   with the reason.
2. **Pick** (`handover_pick`). Candidates are the station pair, an approach
   lean along the object axis (0°, 20°, 34°) and the finger sign. Each
   candidate is one `move_waypoints` call: exchange pose with the empty
   gripper → hover → descend → grasp → close → lift. The IK checks every
   waypoint before anything moves. A grasp is therefore taken only if the
   wrist can still turn it to the exchange pose; wrist roll (joint 6) is
   limited to ±120°. The leans reach objects beyond x = 0.43 m, where
   straight-down grasps hit the joint 4 limit.
3. **Exchange** (`handover_exchange`). The giver carries the object to
   (0.28, ±s/2, 0.10) m, turned so that the receiver's station points at the
   receiver. Up to 20° of extra yaw is allowed. The top camera then finds
   the free end of the object, which sags by up to 5 cm in a one-hand pinch.
   The receiver comes in from 6 cm back along its approach axis, leaning 75°
   outward (60° and 45° as fallbacks). Both wrist cameras face the middle, and
   the lean keeps them apart: 2.7 cm clearance at 10 cm spacing, measured with
   the arm collision geoms. The receiver closes and its gap is read; then the
   giver opens and backs out 6 cm along its approach.
4. **Place** (`handover_place`). The receiver moves so that the object
   *centre*, not the hand, lands at |y| = 0.24. It keeps its orientation and
   only yaws: tilting the hand would push the object's far end into the
   table. It releases 1 cm above the table. A final parked look reports the
   object centre and side.
5. **Retry.** If the final look shows the object short of the far side, the
   whole attempt is repeated once from a fresh look with the same roles. The
   retry needs at least 5 turns and 24k physics steps left. If the exchange
   cell stops early (unreachable receiver), `handover_abort` sets the object
   down. Without that step the giver would carry the object off in one hand.

Parameters: `EXCHANGE_X_M = 0.28`, `EXCHANGE_Z_M = 0.10`, `MIN_SPACING_M =
0.10`, `MAX_SPACING_M = 0.16`, `RECEIVER_TILTS_RAD = 75°, 60°, 45°`,
`GIVER_TILTS_RAD = 0, 0.35, 0.6`, `MAX_PINCH_WIDTH_M = 0.075`,
`PLACE_CENTER_ABS_Y_M = 0.24`. A first attempt uses about 22k physics steps
(44 s simulated) and 7 turns.

## Handover results

`abc-rl batch --task handover --policy scripted:handover --seeds 0-39`, with
the merged table in `runs/scripted_handover_batch/summary.json`. On the first
pass, seeds 16–25 failed at reset with `SandboxCrashed` while harness files
were being edited; they were re-run unchanged and copied in. *Completed*
means the native evaluator's success **and** the diagnostics verdict
`completed`: both arms held the object in the air, the giver released, and
the receiver kept it.

| Category | Seeds | In scope | Completed | Native success |
|---|---|---|---|---|
| whisk | 5 | 5 | 3 | 3 |
| rolling_pin | 3 | 3 | 2 | 2 |
| pizza_cutter | 4 | 4 | 2 | 2 |
| dish_brush | 3 | 3 | 1 | 3 |
| ladle | 4 | 4 | 1 | 1 |
| water_bottle (lying) | 1 | 1 | 1 | 1 |
| water_bottle (standing) | 4 | 0 | 0 | 0 |
| can | 9 | 0 | 0 | 0 |
| salt_and_pepper_shaker | 1 | 0 | 0 | 0 |
| cream_cheese_stick | 3 | 0 | 0 | 0 |
| cheese_grater (lost at reset) | 3 | 0 | 0 | 0 |
| **all** | **40** | **20** | **10** | **12** |

In-scope seeds (lying, two pinchable stations 10–16 cm apart): 10/20
completed. Completed seeds: 5, 8, 12, 14, 15, 25, 30, 31, 34, 35. Seed 14
completes on the retry.

Two native successes are not handovers, and diagnostics show this:

- Seed 23 (dish_brush): on the retry the object dropped onto the table at
  the exchange, and the receiver took it from there. Verdict
  `pushed_or_thrown`. The cell feedback said `transfer_holding=True`, because
  the gripper gap cannot tell a lift from the table apart from a transfer in
  the air.
- Seed 27 (dish_brush): verdict `transferred_not_placed` although the native
  evaluator latched success.

The other failures:

- `transferred_not_placed` (11, 16, 19, 28, 29, 37, 39): the transfer
  happened, but the receiver's side pinch let go during the carry, so the
  object lies near y = 0.
- `dropped_during_transfer` (7): a ladle handle pinched at 7.6 mm pivots out.

Out-of-scope seeds end in 5 turns with `done("not attempting a handover:
...")` and the reason. Determinism: `abc-rl rerun runs/scripted_handover_seed5`
gives `reproduced=True n_diffs=0`. Two runs of seed 5 both used 21,590 physics
steps.

## Failed transfer (`scripted:handover_drop`)

The exchange cell is identical up to the receiver's approach. Then the giver
opens, backs out and waits 0.5 s, and only then does the receiver close.
On seed 5 the trace shows `released transfer_holding=False
receiver_gap_m=0.0012`, a final centre at y = −0.02 and native reward 0.72.
The progress term still rewards the distance the giver carried the object.
The diagnostics verdict is `dropped_during_transfer`, against `completed`
for `scripted:handover` on the same seed. On seed 30 the object falls before
the receiver touches it, and the verdict is `grasped_no_transfer`. No retry
is attempted for the injected fault.

## Bottle placement

`bottle_look` parks the arms and segments the scene. The bin is the only
object taller than 15 cm; its centre is the middle of the rim ring. Every
other component lower than 10 cm is a bottle. The cell shows the top view with
each detection labelled by its workspace x, y. It then commands
`Pose((0.75, 0.55, 0.05), top_down())` for the left arm on purpose and
prints the `UnreachableError` text: "position (+0.750, +0.550, +0.050) is out
of reach (0.79 m from the arm base) ...". Nothing moves. Each `bottle_place`
cell takes the bottle nearest the bin with the arm on its side, falling back
to the other arm. The motion is one atomic call: hover → grasp → close →
lift → tuck over the arm's own base at carry height → above the rim. The
gripper is turned about its closing axis (bottle tipped toward upright) and
yawed so the approach points away from the arm base. The cell then opens and
reports `outcome=dropped_over_bin` when the gap showed a bottle at release.
The tuck keeps the arm from sweeping through the 0.27 m bin, which tipped
the bin over in an earlier version.

`abc-rl batch --task bottle_placement --policy scripted:bottle_place --seeds 0-4`
(`runs/scripted_bottle_batch/`):

| Seed | Bottles | In bin (native) | Per-bottle outcomes from the gripper gap |
|---|---|---|---|
| 0 | 6 | 4 | 4 `dropped_over_bin`, 1 `unreachable`; 1 bottle merged with the bin and was never seen |
| 1 | 4 | 0 | The first carry knocked the bin off the table; the next cell found no bin and stopped |
| 2 | 6 | 6 (native success) | 6 `dropped_over_bin` |
| 3 | 6 | 5 | 5 `dropped_over_bin`, 1 `unreachable` |
| 4 | 5 | 4 | 4 `dropped_over_bin`, 1 `grasp_missed` |

19 of 27 bottles ended in the bin. A `dropped_over_bin` outcome means the gap
showed a bottle at release; the native count is lower when a bottle hits the
rim.

## Known failure modes

- **Standing objects** (can, salt shaker, standing water bottle; 17 of 40
  seeds) are refused with `plan ok=False reason=object_stands_...`. A
  top-down pinch on the top plus a side pinch below would be needed, and
  there is little room for two hands on an 11 cm can.
- **cream_cheese_stick** (6 cm × 7 mm) is too short for two hands; on 2 of
  3 seeds it is too small to segment at all (`nothing_on_the_table`).
- **cheese_grater** seeds 1, 6, 9 are launched at spawn upstream
  (`object_lost_at_reset`). Exclude them.
- **Receiver slip.** The receiver's side pinch pivots under the object's
  weight when it holds near one end or on a wide round part (whisk cage,
  brush head, ladle bowl). The object falls 1–2 s into the carry and lands
  near y = 0 (`transferred_not_placed`). The retry recovers some of these.
- **Thin handles.** Ladle handles are 5 mm thick; the giver's pinch closes
  to 6–10 mm and the object pivots (`dropped_during_transfer`).
- **Bin collisions.** On bottle seed 1 the carry still knocked the bin over.
- **IK.** The backend IK misses some right-arm poses that have exact
  in-limit solutions (reported on the Board at 10:40). The bottle cells work
  around it with the tuck waypoint.
- The parameters were tuned on seeds 0–39 of the same task. The success rate
  is a training-set number, not a held-out one.
