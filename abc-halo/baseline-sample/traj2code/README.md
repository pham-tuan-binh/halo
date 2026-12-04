# Demonstrations from ABC expert trajectories (traj2code study)

Question: can ABC's published expert simulation episodes be turned into
code-as-policy demonstrations for the `abc_code` environment, covering what the
privileged teacher lacks (real grasps, hand-overs and placements), with every
demonstration verified by execution? Code: `packages/abc-rl/src/abc_rl/traj2code/`
and `scripts/make_traj_dataset.py`; the method is summarised in
`abc-halo/README.md`, "Demonstrations from ABC trajectories".

All numbers below were measured on the run `traj-v1` (GCP n4-standard-48 via
`traj.sky.yaml`, ABC fork 2ed89fe, sim_224 manifest of 2026-09-17) unless marked
"local" (this host, 40 streamed handover recordings). `report.md` and
`report.json` in this folder are the run's own summaries.

## Source and scene rebuild

<!-- table filled from report.json -->
| task | fetched | chunked | rebuilt exactly | refused | successful at the source | scripts (recordings) | start states rejected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| handover | 1,061 | 1,061 | 1,060 | 1 seed inside the catalogue bands | 996 (990 completed transfers by our contact diagnostics) | 948 (945) | 53 |
| grab_from_clutter | 2,318 | 2,318 | 1,384 | 934 record mismatch | 1,357 | 624 (565) | 72 |
| put_relative | 3,062 | 3,062 | 487 | 2,560 mismatch, 14 unbuildable, 1 seed band | 460 | 374 (369) | 34 |
| bottle_placement | 5,875 | 500 | 499 | 1 seed band | 491 | 1,409 (479) | 4 |
| bottle_throw | 2,600 | 500 (250 used) | 488 | 10 mismatch, 2 seed band | 487 | 1,710 (487) | 19 |

"Successful at the source": the native evaluator on the posed last frame (handover
rows also need the `completed` verdict of the contact diagnostics over all posed
frames). A script is one object handled in a canonical way: pick and place, or
pick, hand over and place; a regrasp, a re-grasp in the air or two arms on one
bottle give none. Start states are rejected when an object moves more than 1 cm
while the posed scene settles.

- The randomizer reproduces a recording's scene from its seed when its record
  (object poses, scales, variants, prompt metadata) is equal; otherwise the
  recording is refused. Clutter and put_relative lose many recordings there: the
  release was cut with a newer sampler (same seed, other object count or other
  directive), and 14 put_relative scenes cannot be built at all by our pinned
  randomizer ("could not place non-overlapping objects").
- Posed frames render like the dataset video: grey-level MAE 3.0-4.0 on the same
  frame against 9.5-21 on other frames of the same episode, 12 recordings over the
  five tasks (`render_check.json`; 224x168 top view, 4x downsampled).
- Recorded actions re-simulated open loop in our fork end in success 6/6 (local),
  so physics agree; the abstraction (key poses, our IK and min-jerk controller)
  is what can fail.

## Stage A: the exact expert segments through our SDK

Every segment between two gripper events is one `move_waypoints` over both arms'
key poses (RDP 1.5 cm + 0.05 m/rad), at the expert's pace (half the pace while
holding), finger pre-shaping kept, grasps 5 mm deeper.

| task | success / runs | notes |
| --- | --- | --- |
| handover | 549 / 985 | 533 completed transfers |
| grab_from_clutter | 426 / 1,314 | |
| put_relative | 316 / 443 | |
| bottle_placement | 148 / 491 | the whole recording, every bottle in the bin |
| bottle_throw | 18 / 248 | throws need more speed than the SDK allows |

- Handover failures: the giver drops the object during the carry (245), the
  receiver drops it before the far side (108), no transfer (57), never grasped (26).
- A denser fit helps stage A (local, 37 successful handover recordings): RDP
  1.5 cm 19/37 completed transfers, 0.75 cm 27/37. For the demonstrator's own
  carry keys the denser fit changes little (noise-free 11/33 vs 12/33), so the
  demonstrations keep 1.5 cm keys and fewer tokens per row.
- Throws cannot be reproduced: the expert releases faster than the SDK's 0.25 m/s
  tool speed limit stretches it to.

## Stage B: student-plausible demonstrations, verified by execution

Each script was demonstrated several times (handover, clutter, relative 6;
placement 3; throw 2), each with its own reading noise (scale 0.5, 0.75 or 1.0
of the teacher's measured model), writing style and profile (60 % unaided).
Success = native evaluator (handover: `completed`; bottle sub-episodes: their own
bottle in the bin).

| task | verified / runs | aided `minimal_v2` | unaided `minimal_v2_unaided` |
| --- | --- | --- | --- |
| handover | 1,086 / 5,454 (19.9 %) | 529 / 2,190 | 557 / 3,264 |
| grab_from_clutter | 428 / 3,510 (12.2 %) | 194 / 1,427 | 234 / 2,083 |
| put_relative | 916 / 2,010 (45.6 %) | 398 / 825 | 518 / 1,185 |
| bottle_placement | 568 / 4,152 (13.7 %) | 178 / 1,676 | 390 / 2,476 |
| bottle_throw | 200 / 1,622 (12.3 %) | 66 / 639 | 134 / 983 |

Failure causes (turn after which the demonstrator stopped honestly):

| task | after check (corrections did not settle, grasp missed twice) | after carry (receiver missed / dropped) | after place (released outside the goal) | sub-episode ended outside the bin |
| --- | --- | --- | --- | --- |
| handover | 1,459 | 2,435 | - | - |
| grab_from_clutter | 1,362 | 1,231 | 365 | - |
| put_relative | 367 | 369 | 344 | - |
| bottle_placement | 1,232 | 753 | 617 | 945 |
| bottle_throw | 485 | 445 | 175 | 291 |

Most losses are reading noise: the first approach inherits a persistent bias of
the by-eye gripper reading (~4-7 cm at the measured noise), corrections from the
side-by-side offset converge in one or two turns, and grasps of thin objects
fail at 1-2 cm of residual error. Noise-free, the demonstrator matches stage A
on handover (local: 13/24 against 54 % for stage A).

## Off-path starts (SimScale analogue)

Off-path starts at the full measured noise (scale 1.0), presets none 0.2 / mild 0.4 /
strong 0.4, one to three per script:

| task | all | nudge | displaced | misread |
| --- | --- | --- | --- | --- |
| handover | 258 / 2,695 | 68 / 940 | 78 / 896 | 112 / 859 |
| grab_from_clutter | 92 / 1,674 | 22 / 524 | 33 / 597 | 37 / 553 |
| put_relative | 253 / 1,001 | 77 / 311 | 61 / 333 | 115 / 357 |
| bottle_placement | 107 / 1,349 | 32 / 468 | 34 / 438 | 41 / 443 |
| bottle_throw | 60 / 759 | 23 / 232 | 16 / 259 | 21 / 268 |

Every kept misread episode re-reads the target and corrects (`misread_fixed`,
321 kept episodes); the kept set holds 795 off-path episodes (nudge 230,
displaced 244, misread 321) and 648 under `mild`/`strong`.

## What is derived and what is not

Derived inside the cell from what the student sees and logs: the image map (four
logged gripper poses and their image positions), the grasp point (grasp-spot
reading and its side-by-side offset from the gripper, at a judged height), the
grasp yaw (a reading of the object's long-axis angle in the image, turned into a
workspace direction by the map), every correction, the release point over a
goal (goal reading plus a judged goal height), the place correction, whether
something is held (finger gap from the robot state).

Chosen constants (5 mm grid, directions to 0.05; free choices a student could
make, here taken from the expert): the grasp direction relative to the object's
axis, the pre-grasp distance and finger pre-shape, the probe moves, the held
motion as displacements from where the fingers closed, durations, the
hand-over pose of the receiving arm, the far-side spot of a handover.

Not justifiable from a top view, written in the least-bad honest form:

- grasp height: a by-eye height judgement (the teacher's assumed 20 % log-normal
  error), descending 1.5-2.5 cm below it and confirming by the finger gap; a miss
  re-opens and tries 1 cm deeper;
- the receiver's meeting pose in a hand-over is the expert's (no visual check of
  where the object sits in the giver's hand; one retry 1.5 cm deeper);
- which object to take first (bottles) follows the expert's order.

## Checks and diversity

- Leak scan (the teacher's: no cell constant off the 5 mm grid within 1 mm of a
  privileged value: grasp, release, goal, every free body, camera pose and focal
  length): 0 flagged of 3,531 kept episodes.
- Causal replay (the teacher's, from each episode's own start state: a turn's
  readings swapped for other plausible ones must change the motion): handover
  19/20 episodes (66/67 turns), clutter 19/20 (93/99), put_relative 17/20 (102/110),
  bottle placement 17/20 (100/103), throw 19/20 (103/104).
- Diversity over the 3,531 kept episodes (the teacher's `diversity`, numbers
  normalised): mean 5-gram Jaccard between episodes 0.461 (p90 0.574); between two
  demonstrations of the same recording 0.565, of different recordings 0.460 (1,056
  recordings with several). For comparison: the earlier scripted handover data
  0.976, the teacher's `minimal` set 0.41. Distinct cell skeletons: probe
  3,486/3,531, approach 3,505/3,531, check 1,614/5,233, carry 3,378/3,470, hand-over
  second turn 1,052/1,286, place 545/1,858 (ignoring identifier names: 185, 32, 17,
  1,120, 405, 9); 4,911 distinct plan openings. Per episode the writing style is
  drawn: names, helpers or inline code, map estimator, waypoints as dicts, an
  `at()` helper or a steps table, keyword spellings, check-branch order, plan
  wording and sentence order.
- Row labels through Halo's SFT-VLM row map and collator (`infra/sft/inspect_labels.py`):
  `labels_ok` (only the assistant replies carry loss).
- `tests/test_traj_dataset.py` reads the built rows: every seed lies above the
  catalogue's train/eval/held-out bands (0-29,999), no held-out task, no `heldout`
  preset (19,055 rows).

## Dataset

`abc-halo/runs/traj2code/traj-v1/` on the lead's host (git-ignored): `rows/`
(`train.jsonl`, `val.jsonl`, `images/`, `manifest.json`, `README.md` = the card),
`traj-v1-rows.tar.zst` (2.7 GB, the same, compressed), `traj-v1-kept-episodes.tar.zst`
(3.1 GB, the raw traces of the kept episodes, to rebuild rows under another
config), `records/` (every stage's summaries, indexes and records).

| split | episodes | rows | images | tokens per row (estimate: chars/4 + 300 per image) |
| --- | --- | --- | --- | --- |
| train | 3,372 | 18,209 | 24,953 | mean 5,708, max 9,644 |
| val (5 % of source recordings) | 159 | 846 | 1,164 | mean 5,720, max 9,483 |

3,531 episodes from 1,600 source recordings: handover 1,250 (6,812 rows), put_relative
820 (4,428), bottle placement 708 (3,907), clutter 472 (2,370), throw 281 (1,538);
2,074 unaided (58.7 %) and 1,457 aided; 2,736 from recorded starts and 795 off-path;
3,178 successes and 353 honest failures (10.0 %); 4-7 turns (175 / 2,025 / 1,079 / 250
with 4 / 5 / 6 / 7 turns). At most three successes per recording and object are
kept. Image paths are absolute; `infra/sft/relocate_rows.py <rows> <root>` moves
them (done for the copy on this host).

## Commands, time and cost

The commands are in `abc-halo/README.md` ("Demonstrations from ABC trajectories").
Measured on GCP n4-standard-48 (48 vCPU, 192 GB, $2.18/h on demand, us-central1-a):

| stage | wall time | notes |
| --- | --- | --- |
| VM setup (`host_setup.sh cpu`) | not timed here | repro measured 4 min for the same setup |
| fetch | 16 min | 29 GB, five tars, SHA-256 checked (placement 560 s, throw 228 s, clutter 90 s, relative 50 s, handover 34 s) |
| chunk | 12 min for handover, clutter, relative (6,441 recordings, 44 workers) | the 1,000 bottle recordings ran inside jobs that were cancelled and resumed, not timed separately |
| verify | last invocation 64 min (clutter's rest, put_relative, both bottle tasks) | earlier invocations (handover's ~6,400 episodes) were interrupted and resumed |
| perturb | 70 min | 7,478 episodes, one invocation |
| check | 11 min | leak scan of all, 100 causal replays in the pool |
| rows | 20 min | 3,531 episodes through `AbcCodeEnvironment` |
| copy to this host | 313 s + 329 s | 2.7 GB rows and 3.1 GB kept traces, zstd |

The VM ran 6 h 13 min, $13.55 (SkyPilot's estimate), including the cancelled and
resumed jobs of development; no GPU, no model call, no paid API.

## Example (one kept handover episode, every turn)

Task `handover`, profile `minimal_v2_unaided`, start `episode_019e48ae-9244-79a4-9ea8-7e3e049cd435`.

Instruction: Bimanual handover. One object lies on the table on one side (left or right half). Pick it up with the arm on the object's side, lift it, hand it over in the air to the other arm (the receiving gripper must take hold of it before the first gripper lets go), then set it down on the table on the other side of the table centre line. Success: the object ends resting on the table surface, at least 10 cm past the centre line on the side opposite to where it started, within the table edges. Pushing, sliding or throwing it across does not count as a handover. Call done() when you are finished.

**Turn 1 (probe)**

The ladle lies at about (346, 494) in the top view; I will take it there. The left gripper is at image coordinates (197, 467). That is the left half of the table: the left arm. Nothing tells me how image units map to metres here, so I move the gripper by known steps and look. Probe plan at 12 cm (the object is about 6 cm tall): lower toward it and show A, go 12 cm to the robot's right and show B, then 14 cm away from the robot so the last view has gripper and object side by side.

```python
# Probe: log the pose of every image, then fit the map from them next turn.
ARM = 'left'
YAW = None
track = []
pix = {}
Q = None  # orientation for the next moves; None lets the robot choose
def step_to(p, grip=None, q=None, arm=None):
    arm = arm or ARM
    q = Q if q is None else q
    extra = {} if grip is None else {arm + '_gripper': grip}
    target = tuple(float(v) for v in p) if q is None else Pose(tuple(float(v) for v in p), q)
    return robot.move(**{arm: target}, **extra)
def tool():
    return tuple(float(v) for v in getattr(robot.state(), ARM).pose.position)
def record_view(label):
    track.append(tool())
    show(robot.look('top'), label)
obj_px = (346, 494)
track.append(tool())
pix[0] = (197, 467)  # gripper in the first image, at its start pose
s = track[0]
step_to((s[0] - 0.05, s[1] + 0.06, 0.12), grip=1.0)
record_view('A')
p = track[-1]
step_to((p[0], p[1] - 0.12, p[2]))
record_view('B')
p = track[-1]
step_to((p[0] + 0.145, p[1], p[2]))
track.append(tool())
print('track:', [tuple(round(v, 4) for v in p) for p in track])
```

Feedback (first lines):

```text
Cell 1 status: ok
stdout:
track: [(0.2036, 0.3147, 0.3492), (0.1534, 0.375, 0.1197), (0.1535, 0.2546, 0.1197), (0.2987, 0.2546, 0.1202)]
```

**Turn 2 (approach)**

The gripper reads image coordinates (203, 625), x=306, y=644, image coordinates (321, 506) in images A, B and the latest view. In the latest view the grasp spot is (20, 1) from the gripper tip; I weight that side-by-side offset three times as much as the absolute readings. I judge the grasp height at 3.0 cm. The ladle runs at about -101 degrees in the image (from the image x axis), and I grasp it across that axis. With the map from the probe the spot becomes a grasp point; first I go to 6.0 cm before it along the approach direction (fingers at 50 %) and look again.

```python
# Fit the image map, turn the readings into a grasp, go to the pre-grasp.
pix[1] = (203, 625)
pix[2] = (306, 644)
pix[3] = (321, 506)
GZ = 0.030  # grasp height judged from the image
X = np.array([track[i] for i in sorted(pix) if i < 4], dtype=float)
U = np.array([pix[i] for i in sorted(pix) if i < 4], dtype=float)
jac = np.linalg.lstsq(X[:-1] - X[-1], U[:-1] - U[-1], rcond=None)[0].T
def xy_under(px, z, ref_p, ref_px):
    d = np.asarray(px, float) - np.asarray(ref_px, float) - jac[:, 2] * (z - ref_p[2])
    return np.asarray(ref_p[:2], float) + np.linalg.solve(jac[:, :2], d)
rel = (20, 1)  # grasp spot minus gripper tip in the latest view
dd = np.asarray(rel, float) - jac[:, 2] * (GZ - track[3][2])
g_rel = np.asarray(track[3][:2]) + np.linalg.solve(jac[:, :2], dd)
g_abs = xy_under(obj_px, GZ, track[3], pix[3])
gx, gy = 0.75 * g_rel + 0.25 * np.asarray(g_abs)  # the side-by-side offset is the better reading
A_OBJ, C_OBJ = np.array((0.4, -0.15, -0.9)), np.array((0.05, 1, -0.15))
AXIS = -101.000  # long axis of the object in the image, degrees
d = np.linalg.solve(jac[:, :2], [math.cos(math.radians(AXIS)), math.sin(math.radians(AXIS))])
yaw = math.atan2(d[1], d[0])
rz = lambda v, a: np.array([math.cos(a) * v[0] - math.sin(a) * v[1], math.sin(a) * v[0] + math.cos(a) * v[1], v[2]])
A, C = rz(A_OBJ, yaw), rz(C_OBJ, yaw)
A = A / np.linalg.norm(A)
Q = quat_from_axes(approach=tuple(A), closing=tuple(C))
PRE = 0.06  # start the descent this far back along the approach
G = np.array([gx, gy, GZ])
P = G - PRE * A
print('grasp point', np.round(G, 3).tolist(), 'pre-grasp', np.round(P, 3).tolist())
try:
    step_to(P, grip=0.5)
except UnreachableError as e:
    print('cannot reach:', e)
track.append(tool())
print('track:', [tuple(round(v, 4) for v in p) for p in track])
```

Feedback (first lines):

```text
Cell 2 status: ok
stdout:
grasp point [0.349, 0.265, 0.03] pre-grasp [0.323, 0.265, 0.084]
track: [(0.2036, 0.3147, 0.3492), (0.1534, 0.375, 0.1197), (0.1535, 0.2546, 0.1197), (0.2987, 0.2546, 0.1202), (0.3234, 0.2646, 0.0838)]
```

**Turn 3 (check)**

In the latest view the grasp spot is (18, 5) from the gripper tip. If the error to the pre-grasp is under 1.5 cm I move in along the approach and close; otherwise I correct and look again.

```python
# Where is the grasp spot relative to the gripper now?
rel = (18, 5)  # grasp spot minus gripper tip, latest view
dd = np.asarray(rel, float) - jac[:, 2] * (GZ - track[4][2])
e = np.linalg.solve(jac[:, :2], dd)
err = e - PRE * A[:2]  # the pre-grasp sits back along the approach
print(f'error {np.hypot(*err) * 100:.1f} cm', np.round(err, 3).tolist())
if np.hypot(*err) < 0.015:
    print('close enough')
    p = track[4]
    G = np.array([p[0] + err[0] + PRE * A[0], p[1] + err[1] + PRE * A[1], max(0.005, GZ - 0.02)])
    try:
        step_to(G)
    except UnreachableError as e:
        print('cannot reach:', e)
    robot.gripper(**{ARM: 0.0})
    print('finger gap (mm):', round(getattr(robot.state(), ARM).gripper_width_m * 1000, 1))
    track.append(tool())
else:
    print('correcting')
    p = track[4]
    try:
        step_to((p[0] + 1 * err[0], p[1] + 1 * err[1], p[2]))
    except UnreachableError as e:
        print('cannot reach:', e)
    track.append(tool())
print('track:', [tuple(round(v, 4) for v in p) for p in track])
```

Feedback (first lines):

```text
Cell 3 status: ok
stdout:
error 0.1 cm [-0.001, -0.0]
close enough
finger gap (mm): 31.9
track: [(0.2036, 0.3147, 0.3492), (0.1534, 0.375, 0.1197), (0.1535, 0.2546, 0.1197), (0.2987, 0.2546, 0.1202), (0.3234, 0.2646, 0.0838), (0.3546, 0.2692, 0.0281)]
```

**Turn 4 (carry)**

The fingers stopped 31.9 mm apart, so the ladle is held. Hand-over: the left arm lifts and brings it to the middle, the right arm meets it there and closes. I let go with the left gripper only after the right fingers report a gap; if they miss I try once 1.5 cm further in.

```python
# Holding it: the fingers stopped apart.
print('finger gap (mm):', round(getattr(robot.state(), ARM).gripper_width_m * 1000, 1))
p0 = np.asarray(tool())  # where it closed
r = robot.move_waypoints([  # lift, carry, and the other gripper meets it
    {'left': Pose(tuple(p0 + np.array((0, 0, 0.01))), quat_from_axes(approach=(0.45, 0, -0.9), closing=(-0.25, 0.95, -0.15))), 'right': Pose((0.295, -0.3, 0.195), quat_from_axes(approach=(0.9, 0, -0.45), closing=(0.2, 0.9, 0.4))), 'right_gripper': 0.7, 'duration_s': 0.5},
    {'left': Pose(tuple(p0 + np.array((0, 0, 0.01))), quat_from_axes(approach=(0.45, 0, -0.9), closing=(-0.25, 0.95, -0.15))), 'right': Pose((0.295, -0.3, 0.195), quat_from_axes(approach=(0.9, 0.05, -0.45), closing=(0.2, 0.9, 0.4))), 'right_gripper': 0.7, 'duration_s': 0.2},
    {'left': Pose(tuple(p0 + np.array((0.015, -0.01, 0.045))), quat_from_axes(approach=(0.55, -0.1, -0.85), closing=(-0.2, 0.95, -0.25))), 'right': Pose((0.305, -0.275, 0.205), quat_from_axes(approach=(0.9, 0.15, -0.4), closing=(0.05, 0.9, 0.45))), 'right_gripper': 0.7, 'duration_s': 0.4},
    {'right': Pose((0.31, -0.245, 0.205), quat_from_axes(approach=(0.9, 0.3, -0.4), closing=(-0.05, 0.9, 0.45))), 'right_gripper': 0.7, 'left': Pose(tuple(p0 + np.array((0.035, -0.035, 0.09))), quat_from_axes(approach=(0.65, -0.15, -0.75), closing=(-0.15, 0.95, -0.3))), 'duration_s': 0.3},
    {'right': Pose((0.31, -0.17, 0.21), quat_from_axes(approach=(0.8, 0.45, -0.4), closing=(-0.25, 0.85, 0.45))), 'right_gripper': 0.6, 'left': Pose(tuple(p0 + np.array((0.05, -0.08, 0.155))), quat_from_axes(approach=(0.75, -0.25, -0.6), closing=(-0.05, 0.9, -0.45))), 'duration_s': 0.5},
    {'right': Pose((0.29, -0.025, 0.245), quat_from_axes(approach=(0.65, 0.7, -0.3), closing=(-0.6, 0.7, 0.4))), 'right_gripper': 0.6, 'left': Pose(tuple(p0 + np.array((0.06, -0.135, 0.18))), quat_from_axes(approach=(0.75, -0.4, -0.5), closing=(0, 0.75, -0.65))), 'duration_s': 1.1},
    {'right': Pose((0.295, 0.015, 0.245), quat_from_axes(approach=(0.6, 0.7, -0.3), closing=(-0.6, 0.7, 0.4))), 'right_gripper': 0.6, 'left': Pose(tuple(p0 + np.array((0.055, -0.155, 0.19))), quat_from_axes(approach=(0.75, -0.45, -0.5), closing=(0, 0.75, -0.65))), 'duration_s': 0.5},
    {'right': Pose((0.295, 0.04, 0.235), quat_from_axes(approach=(0.7, 0.65, -0.35), closing=(-0.55, 0.75, 0.35))), 'right_gripper': 0.5, 'left': Pose(tuple(p0 + np.array((0.055, -0.155, 0.19))), quat_from_axes(approach=(0.75, -0.4, -0.5), closing=(-0.05, 0.75, -0.65))), 'duration_s': 0.5},
    {'right': Pose((0.31, 0.065, 0.205), quat_from_axes(approach=(0.75, 0.55, -0.4), closing=(-0.45, 0.85, 0.3))), 'right_gripper': 0.5, 'left': Pose(tuple(p0 + np.array((0.055, -0.15, 0.2))), quat_from_axes(approach=(0.8, -0.35, -0.5), closing=(-0.05, 0.75, -0.65))), 'duration_s': 1.2},
    {'right': Pose((0.32, 0.08, 0.19), quat_from_axes(approach=(0.75, 0.5, -0.45), closing=(-0.4, 0.85, 0.3))), 'right_gripper': 0.3, 'left': Pose(tuple(p0 + np.array((0.055, -0.145, 0.2))), quat_from_axes(approach=(0.8, -0.35, -0.5), closing=(-0.1, 0.75, -0.65))), 'duration_s': 1.8},
    {'right': Pose((0.32, 0.08, 0.19), quat_from_axes(approach=(0.75, 0.5, -0.45), closing=(-0.4, 0.85, 0.3))), 'right_gripper': 0.3, 'left': Pose(tuple(p0 + np.array((0.055, -0.145, 0.205))), quat_from_axes(approach=(0.8, -0.35, -0.5), closing=(-0.1, 0.75, -0.65))), 'duration_s': 1.3},
    {'left': Pose(tuple(p0 + np.array((0.05, -0.145, 0.21))), quat_from_axes(approach=(0.8, -0.35, -0.5), closing=(-0.1, 0.75, -0.65))), 'right': Pose((0.325, 0.08, 0.19), quat_from_axes(approach=(0.75, 0.45, -0.45), closing=(-0.35, 0.9, 0.3))), 'right_gripper': 0.3, 'duration_s': 0.9},
])
print(r.status, r.message[:200])
robot.gripper(right=0.0)
wr = robot.state().right.gripper_width_m
print('right finger gap (mm):', round(wr * 1000, 1))
if wr <= 0.005:  # missed: open, 1.5 cm further in along the approach, close again
    robot.gripper(right=0.3)
    pr = robot.state().right.pose
    a = np.array((0.75, 0.45, -0.45))
    try:
        robot.move(right=Pose(tuple(np.asarray(pr.position) + 0.015 * a / np.linalg.norm(a)), pr.quat))
    except UnreachableError as e:
        print('cannot reach:', e)
    robot.gripper(right=0.0)
    wr = robot.state().right.gripper_width_m
    print('right finger gap after the retry (mm):', round(wr * 1000, 1))
if wr > 0.005:
    r = robot.move_waypoints([  # both hold it: settle the hand-over
        {'right': Pose((0.325, 0.075, 0.19), quat_from_axes(approach=(0.75, 0.45, -0.45), closing=(-0.35, 0.9, 0.3))), 'duration_s': 0.5},
    ])
    print(r.status, r.message[:200])
    robot.gripper(left=1.0)  # the right gripper holds it: let go
else:
    print('the right gripper missed; keeping hold')
track.append(tool())
```

Feedback (first lines):

```text
Cell 4 status: ok
stdout:
finger gap (mm): 31.9
ok Executed 12 waypoint(s) in 11.08 s. waypoint 0: duration stretched from 0.50 s to 1.74 s; waypoint 3: duration stretched from 0.30 s to 0.41 s; waypoint 4: duration stretched from 0.50 s to 0.60 s; wa
right finger gap (mm): 1.3
right finger gap after the retry (mm): 16.0
```

**Turn 5 (second)**

The hand-over worked (right finger gap 14.2 mm). Now the right arm takes it to the far side, lowers it and opens; the left arm backs off at the same time.

```python
# The right gripper has it; take it to the far side.
r = robot.move_waypoints([  # carry to the release point
    {'right': Pose((0.325, 0.075, 0.195), quat_from_axes(approach=(0.75, 0.45, -0.45), closing=(-0.4, 0.9, 0.3))), 'left': Pose((0.39, 0.115, 0.255), quat_from_axes(approach=(0.85, -0.35, -0.45), closing=(-0.05, 0.75, -0.65))), 'duration_s': 0.2},
    {'right': Pose((0.34, 0.04, 0.185), quat_from_axes(approach=(0.8, 0.4, -0.45), closing=(-0.35, 0.9, 0.25))), 'left': Pose((0.365, 0.175, 0.3), quat_from_axes(approach=(0.95, -0.15, -0.35), closing=(-0.1, 0.8, -0.6))), 'duration_s': 1.1},
    {'right': Pose((0.34, 0.035, 0.19), quat_from_axes(approach=(0.8, 0.4, -0.45), closing=(-0.3, 0.9, 0.25))), 'left': Pose((0.36, 0.18, 0.3), quat_from_axes(approach=(0.95, -0.15, -0.35), closing=(-0.1, 0.8, -0.6))), 'duration_s': 0.2},
    {'right': Pose((0.365, -0.03, 0.195), quat_from_axes(approach=(0.8, 0.35, -0.45), closing=(-0.25, 0.9, 0.3))), 'duration_s': 0.5},
    {'right': Pose((0.385, -0.125, 0.205), quat_from_axes(approach=(0.85, 0.25, -0.5), closing=(-0.15, 0.95, 0.3))), 'duration_s': 0.4},
    {'right': Pose((0.38, -0.27, 0.225), quat_from_axes(approach=(0.85, 0.15, -0.45), closing=(0.05, 0.9, 0.4))), 'duration_s': 0.7},
    {'right': Pose((0.39, -0.335, 0.22), quat_from_axes(approach=(0.9, 0.15, -0.45), closing=(0.1, 0.85, 0.5))), 'duration_s': 0.5},
    {'right': Pose((0.405, -0.395, 0.115), quat_from_axes(approach=(0.8, 0.15, -0.55), closing=(0.25, 0.75, 0.6))), 'duration_s': 1.1},
    {'right': Pose((0.41, -0.415, 0.08), quat_from_axes(approach=(0.75, 0.15, -0.6), closing=(0.3, 0.75, 0.6))), 'duration_s': 1.0},
    {'right': Pose((0.4, -0.43, 0.065), quat_from_axes(approach=(0.7, 0.1, -0.7), closing=(0.4, 0.75, 0.5))), 'duration_s': 1.6},
])
print(r.status, r.message[:200])
robot.gripper(right=1.0)
p = robot.state().right.pose.position
try:
    robot.move(right=(p[0] + -0.045, p[1] + -0.03, p[2] + 0.035))  # back off
except UnreachableError as e:
    print('cannot reach:', e)
track.append(tool())
```

Feedback (first lines):

```text
Cell 5 status: ok
stdout:
ok Executed 10 waypoint(s) in 8.43 s. waypoint 3: duration stretched from 0.50 s to 0.53 s; waypoint 4: duration stretched from 0.40 s to 0.73 s; waypoint 5: duration stretched from 0.70 s to 1.11 s. The
```

Result: {"settled_success": true, "improvement": 1.0}, handover verdict completed

