"""Model-facing SDK description, specialised to a backend and session limits."""

from __future__ import annotations

from . import contract as C

_INTRO = """\
# Robot SDK (Python)

You control a bimanual robot (two arms, `left` and `right`, each with a parallel
gripper) by writing Python cells. Each cell runs in a persistent interpreter:
variables and helper functions you define stay available in later cells, unless
a timeout, memory error or interpreter crash restarts the interpreter and clears
them. After each cell you get its `print()` output, the value of its last
expression, its error, and the images it passed to `show()`. `np` (numpy) and
`math` are preloaded. Allowed imports: math, cmath, numpy, itertools,
functools, collections, dataclasses, typing, random, statistics, json, re,
time, copy, heapq, bisect, fractions. Not available: files, network,
subprocesses, `open`, `eval`/`exec`, `time.sleep` (use `robot.wait`), private
`_name` attributes of library objects, and most `__dunder__` attributes.

"""

_FRAMES = """\
## Frames and units
- Workspace frame W, metres, right-handed: +x forward (away from the robot bases,
  across the table), +y to the robot's left (the left arm is at +y), +z up.
  z = 0 is the table surface; x = 0 is the line through the two arm bases;
  y = 0 is midway between them. Angles are radians. Time is simulated seconds.
- Tool frame (per arm): origin at the grasp point, centred between the finger
  pads; tool +z = approach direction (out through the fingertips); tool +y =
  finger closing axis; tool +x completes the right-handed frame.
- Pose(position, quat): position = tool origin in W (metres); quat = (w, x, y, z)
  rotating tool axes into W. A position target given as a plain (x, y, z) tuple
  keeps the arm's current orientation (or the previous waypoint's).
- Gripper opening: 0.0 = fully closed, 1.0 = fully open (in between is allowed).
  A gripper closed on an object stops at the object's width (`gripper_width_m`).

"""

_ORIENTATION = """\
## Orientation helpers
- top_down(yaw=0.0) -> quat: approach straight down (tool +z = W -z). yaw=0:
  fingers close along W y (left-right); yaw=pi/2: fingers close along W x
  (forward-back). Positive yaw = counter-clockwise seen from above.
- quat_from_axes(approach, closing=None) -> quat: tool +z along `approach` (W
  vector), fingers closing along `closing` (made perpendicular). Example:
  approach horizontally forward with fingers closing vertically:
  quat_from_axes(approach=(1, 0, 0), closing=(0, 0, 1)).
- rpy(roll, pitch, yaw) -> quat for Rz(yaw) @ Ry(pitch) @ Rx(roll) applied to a
  W-aligned tool (approach up); top_down(yaw) == rpy(0, math.pi, yaw).
- quat_multiply(a, b) (apply b then a), quat_conjugate(q), quat_to_matrix(q)
  (columns = tool x, y, z in W), quat_from_matrix(R), rotate(q, v).
- Pose methods: p.offset(dx, dy, dz), p.with_position(xyz), p.with_quat(q),
  p.matrix(), p.approach (tool +z in W), p.closing_axis (tool +y in W).

"""

_SENSING_FULL = """\
## Sensing (no simulated time passes)
- robot.state() -> state with state.left / state.right, each having
  .pose (Pose), .gripper (0..1 measured), .gripper_width_m (gap between the
  pads, m), .joints (6 angles, rad); plus state.time_s and state.physics_steps.
- robot.look(camera="top", depth=False) -> Frame with:
  .rgb (H x W x 3 uint8), .depth (H x W float32 metres along the optical axis,
  or None), .width, .height, .camera, .intrinsics (fx, fy, cx, cy),
  .cam_to_workspace (4x4; camera axes: +x right, +y down, +z forward), .time_s,
  and geometry helpers (scalars or arrays; pixel (u, v) = (column, row) from
  the top-left):
    frame.pixel_to_world(u, v, z=0.0) -> xyz where the pixel's ray hits the
        horizontal plane at height z (use the expected height of the point you
        clicked, e.g. object top). NaN if it misses.
    frame.deproject(u, v) -> xyz using depth (needs depth=True).
    frame.project(xyz) -> (u, v) pixel of a W point ((N,3) -> (N,2)).
    frame.ray(u, v) -> (origin, unit direction) in W.
- robot.info() -> dict describing this robot: cameras, image_size,
  workspace_bounds, max_tool_speed_m_s, gripper_max_width_m, notes.
- show(frame_or_array, label="") attaches an image to this cell's result; you see
  it after the cell. At most {max_images} images per cell (extra ones are dropped
  with a note in the output). Arrays may be HxWx3 uint8 or HxW (depth or mask,
  auto-scaled), at most 2048 px per side.
- annotate(frame_or_array, points=[(u, v, "A"), ...], grid=False) -> new image
  with labelled markers and (grid=True or a pixel spacing) a labelled pixel grid;
  use it to check pixel coordinates: show(annotate(f, grid=True)).

"""

_MOTION = """\
## Motion (simulated time passes; costs physics steps)
- robot.move(left=None, right=None, left_gripper=None, right_gripper=None,
  duration=None) -> MotionResult. `left`/`right` are a Pose or an (x, y, z)
  tuple; None = hold that arm. Both arms and both grippers arrive together.
  duration=None = fastest safe motion; too-short durations are stretched.
- robot.move_waypoints([{{"left": .., "right": .., "left_gripper": ..,
  "right_gripper": .., "duration": ..}}, ...]) -> MotionResult: several timed
  waypoints executed as one motion (each duration is relative to the previous
  waypoint; omitted keys hold).
- robot.gripper(left=None, right=None, duration=None): grippers only.
- robot.wait(seconds): hold position (lets objects settle).
- robot.home(): both arms to the start pose, grippers open.
- MotionResult fields: .status ("ok"), .message, .physics_steps, .duration_s,
  .waypoints_completed, .state (state after the motion), .tracking_error
  ({{arm: {{"pos_m", "rot_rad"}}}}; large = arm blocked by contact or not settled).
- Unreachable targets: if any waypoint has no IK solution or violates limits, the
  whole call is rejected BEFORE moving (nothing executes) and UnreachableError
  is raised. str(err) says which waypoint and arm failed and why; err.failure is
  a dict with at least "waypoint" and "arm"; err.result is the MotionResult.
  Motions earlier in the same cell did execute. Catch it to try another pose:
      try: robot.move(left=p)
      except UnreachableError as e: print(e)
- BudgetExhausted is raised when the episode's physics budget runs out (motion
  stops where it is); later motion calls raise it again without moving.
- done(message="") declares the task finished; call it when you believe the task
  is complete. The episode ends after this cell; motion after done() raises
  EpisodeOver.

"""

_LIMITS = """\
## Limits
- Cell length <= {max_chars} characters; printed output is truncated to
  {max_stdout} characters; compute time per cell <= {timeout:g} s (time spent
  executing motions or rendering is not counted). On timeout the interpreter is
  restarted and all variables and helpers are lost.

"""

_EXAMPLE_FULL = """\
## Example
```python
s = robot.state()
print(s.left.pose, s.left.gripper)
f = robot.look("top")
show(annotate(f, grid=True), "top view with pixel grid")
p = f.pixel_to_world(f.width / 2, f.height / 2, z=0.02)  # image centre, 2 cm above the table
grasp = Pose(p, top_down(yaw=0.0))
try:
    robot.move(left=grasp.offset(dz=0.10), left_gripper=1.0)   # pre-grasp above
    robot.move(left=grasp, duration=1.5)                         # descend
    robot.gripper(left=0.0)                                      # close
    r = robot.move(left=grasp.offset(dz=0.15))                   # lift
    print(r.state.left.gripper_width_m)                          # > 0 if holding
except UnreachableError as e:
    print("cannot reach:", e)
```
"""

_SENSING_MINIMAL = """\
## Sensing (no simulated time passes)
- robot.state() -> state with state.left / state.right, each having
  .pose (Pose), .gripper (0..1 measured), .gripper_width_m (gap between the
  pads, m), .joints (6 angles, rad); plus state.time_s and state.physics_steps.
  Tool poses are exact, in the workspace frame.
- robot.look(camera="top") -> CameraImage with .rgb (H x W x 3 uint8), .width,
  .height, .camera and .time_s. Pixel (u, v) = (column, row) from the top-left.
  There is no depth image and no camera calibration.
- The cameras are uncalibrated: their pose and field of view are unknown and
  may differ between episodes, so no fixed rule turns a pixel into a workspace
  position. Infer positions from what the cameras show. For example, move a
  gripper to known workspace positions (robot.state() reports where it is),
  find where it appears in the image, and fit the pixel-to-workspace mapping
  from those correspondences; or bring the gripper next to an object and
  correct the position from what you see.
- show(image_or_array, label="") attaches an image to this cell's result; you
  see it after the cell. At most {max_images} images per cell (extra ones are
  dropped with a note in the output). Arrays may be HxWx3 uint8 or HxW
  (auto-scaled), at most 2048 px per side.

"""

_EXAMPLE_MINIMAL = """\
## Example
```python
s = robot.state()
print(s.left.pose.position, s.left.gripper)
before = robot.look("top").rgb.astype(int)
robot.move(left=s.left.pose.offset(dz=0.05))               # a known 5 cm lift
after = robot.look("top").rgb.astype(int)
moved = np.argwhere(np.abs(after - before).sum(axis=2) > 60)  # pixels that changed
if len(moved):
    print("left gripper seen near pixel (row, col)", moved.mean(axis=0).round())
show(robot.look("top"), "top view after the lift")
try:
    robot.move(left=(0.35, 0.15, 0.10), left_gripper=1.0)
except UnreachableError as e:
    print("cannot reach:", e)
```
"""

_SENSING_MINIMAL_DEPTH = """\
## Sensing (no simulated time passes)
- robot.state() -> state with state.left / state.right, each having
  .pose (Pose), .gripper (0..1 measured), .gripper_width_m (gap between the
  pads, m), .joints (6 angles, rad); plus state.time_s and state.physics_steps.
  Tool poses are exact, in the workspace frame.
- robot.look(camera="top", depth=False) -> CameraImage with .rgb (H x W x 3
  uint8), .depth, .width, .height, .camera and .time_s. Pixel (u, v) =
  (column, row) from the top-left.
- .depth is None unless depth=True. With depth=True it is an H x W float32
  map of estimated distance in metres along the camera's viewing axis, made
  from the RGB image as a monocular depth model would on a real robot. It is
  an estimate, not a measurement: it is noisy, smoothed across object edges,
  may miss thin parts such as gripper fingers, and its scale and offset can be
  wrong and can change from one image to the next. Relative depth within one
  image (what is nearer, what sticks up from the table) is more reliable than
  absolute distance. Each depth=True call costs extra compute time.
- The cameras are uncalibrated: their pose and field of view are unknown and
  may differ between episodes, so no fixed rule turns a pixel into a workspace
  position, and no camera intrinsics or pose are provided. Infer positions
  from what the cameras show. For example, move a gripper to known workspace
  positions (robot.state() reports where it is), find where it appears in the
  image, and fit the pixel-to-workspace mapping from those correspondences; or
  bring the gripper next to an object and correct the position from what you
  see.
- show(image_or_array, label="") attaches an image to this cell's result; you
  see it after the cell. At most {max_images} images per cell (extra ones are
  dropped with a note in the output). Arrays may be HxWx3 uint8 or HxW
  (auto-scaled), at most 2048 px per side.

"""

_EXAMPLE_MINIMAL_DEPTH = """\
## Example
```python
s = robot.state()
print(s.left.pose.position, s.left.gripper)
img = robot.look("top", depth=True)
d = img.depth
table = np.median(d)                                 # most pixels are table
raised = np.argwhere(d < table - 0.02)               # pixels clearly nearer than the table
if len(raised):
    print("something sticks up near pixel (row, col)", raised.mean(axis=0).round())
show(d, "estimated depth (dark = near)")
try:
    robot.move(left=(0.35, 0.15, 0.10), left_gripper=1.0)
except UnreachableError as e:
    print("cannot reach:", e)
```
"""

_INTRO_V2 = """\
# Robot SDK (Python)

You control a bimanual robot (two arms, `left` and `right`, each with a parallel
gripper) by writing Python cells. Each cell runs in a persistent interpreter:
variables and helper functions you define stay available in later cells, unless
a timeout or crash restarts the interpreter and clears them. After each cell you
get its `print()` output, its error, and the images it passed to `show()`.
`np` (numpy) and `math` are preloaded. Allowed imports: math, cmath, numpy,
itertools, functools, collections, dataclasses, typing, random, statistics,
json, re, time, copy, heapq, bisect, fractions. Not available: cv2, scipy,
skimage, PIL, matplotlib, torch, traceback, files, network, `open`,
`eval`/`exec`, `time.sleep` (use `robot.wait`).

"""

_FRAMES_V2 = """\
## Frames and units
- Workspace frame W, metres, right-handed: +x forward (away from the robot bases,
  across the table), +y to the robot's left (the left arm is at +y), +z up.
  z = 0 is the table surface; x = 0 is the line through the two arm bases;
  y = 0 is midway between them.
- Positions are plain (x, y, z) tuples of floats: add numbers to them
  (`(x + 0.05, y, z)`); `.offset()` exists only on Pose objects.
{gripper}- Gripper opening: 0.0 = fully closed, 1.0 = fully open.

"""

_IMAGES_V2 = """\
## Images and image coordinates
- robot.look(camera="top") -> CameraImage with .rgb (H x W x 3 uint8 array),
  .width, .height, .camera, .time_s. Cameras: "top" and "left_wrist",
  "right_wrist" (on each wrist, looking at the fingers). The top camera is
  mounted above and behind the arm bases, looking forward and down, so in the
  top image +x (forward) points roughly up and +y (the robot's left) roughly
  left. It sits near the centre line y = 0, so a target in the left half of
  the top image (x < 500) is on the robot's left: use the left arm; in the
  right half, the right arm. How many image units a centimetre is, and the
  exact directions, must be measured.
- Image coordinates are (x, y) on a 0-1000 scale of the image, whatever its
  pixel size: x = 0 at the left edge and 1000 at the right edge, y = 0 at the
  top edge and 1000 at the bottom edge.
- Read positions from the images by eye and write them as numbers, for
  example "the bowl is at (612, 455)". This is more reliable than thresholding
  the array with numpy, which picks up the arms, shadows and table edges. In a
  .rgb array, pixel column = x * width / 1000 and row = y * height / 1000.
- The cameras are uncalibrated: their exact pose and field of view differ
  between episodes, and no camera parameters are provided. How image
  positions map to workspace positions has to be measured by moving a gripper
  (next section).
- show(image, label="") attaches an image to this cell's result; you see it
  after the cell. Use at most two per cell: you see three images per turn, the
  shown ones first and then the top view after the cell, added automatically.

"""

_METHOD_V2 = """\
## Getting a gripper to a target you see (visual servoing)
The camera is uncalibrated, so steer by what you see:
1. Read the target's image coordinates from the top image by eye.
2. Move the gripper on the target's side near the target, about 10 cm above
   the table, and get its image position with marker_position.
3. Measure s, the image units per metre, once: move the gripper 5 cm along x
   and divide how far marker_position moved by 0.05.
4. Turn the offset between target and grasp point into a step. In the top
   image +x (forward) is up and +y (the robot's left) is left, so
   step x = -(target y - grasp y) / s and step y = -(target x - grasp x) / s.
   Make the whole step in one move.
5. Look again, re-read the target near the gripper by eye, and repeat until
   they coincide (within about 10 units).
6. A point higher above the table appears farther up in the top image than the
   table point below it, so a hovering gripper that looks on top of an object
   is really behind it. Do the final alignment with the grasp point 2-3 cm
   above the object's top, then change only z: x and y stay exact.

"""

_MOTION_V2 = """\
## Motion (simulated time passes; costs physics steps)
- robot.move(left=None, right=None, left_gripper=None, right_gripper=None,
  duration=None). `left`/`right` are an (x, y, z) position or a Pose; None
  holds that arm. Both arms arrive together. Given only a position, the robot
  chooses the gripper orientation itself: pointing straight down where it can,
  tilted forward where straight down cannot reach. Pass a Pose to fix the
  orientation: Pose((x, y, z), top_down(yaw)) points straight down with the
  fingers closing along W y (yaw=0) or W x (yaw=math.pi/2).
- robot.move_waypoints([{{"left": .., "right": .., "left_gripper": ..,
  "right_gripper": .., "duration": ..}}, ...]): several waypoints as one motion.
- robot.reachable(arm, position) -> bool: whether `arm` can move there; plans
  only, nothing moves and no time passes.
- robot.gripper(left=None, right=None): grippers only. robot.wait(seconds):
  hold still. robot.home(): both arms to the start pose, grippers open.
- An unreachable target raises UnreachableError before anything moves; str(e)
  says why. Catch it: `try: robot.move(left=p) except UnreachableError as e:
  print(e)`.
- done(message="") ends the episode after this cell. Call it only after you
  have checked the result in the image.

"""

_LIMITS_V2 = """\
## Limits
- Cell length <= {max_chars} characters; printed output is truncated to
  {max_stdout} characters; compute time per cell <= {timeout:g} s.

"""

_EXAMPLE_V2 = """\
## Example (made-up numbers)
Cell 1, measure s near the target:
```python
robot.move(left=(0.30, 0.10, 0.10))
g0 = marker_position(robot.look("top"), "left")
robot.move(left=(0.35, 0.10, 0.10))             # +5 cm in x
g1 = marker_position(robot.look("top"), "left")
s = math.dist(g0, g1) / 0.05                    # image units per metre
print(g0, g1, round(s))
```
Cell 2, the target read by eye at (380, 470) in the latest image:
```python
target = (380, 470)
g = marker_position(robot.look("top"), "left")
dx, dy = -(target[1] - g[1]) / s, -(target[0] - g[0]) / s
x, y, z = robot.state().left.pose.position
robot.move(left=(x + dx, y + dy, z))
print(g, round(dx, 3), round(dy, 3), marker_position(robot.look("top"), "left"))
```
"""

_GRIPPER_AIDED = """\
- The grasp point (the tool position) is the point centred between the finger
  pads; robot.state() reports it exactly for each arm. In the images, the left
  gripper's two fingers are magenta and the right gripper's are cyan.
- marker_position(image, arm) -> (x, y) or None: where `arm`'s grasp point
  appears in `image` (image coordinates, below), found from its coloured
  fingers; within about 20 units when the gripper points down and is in view.
"""
_GRIPPER_UNAIDED = """\
- The grasp point (the tool position) is the point centred between the finger
  pads; robot.state() reports it exactly for each arm. In the images it lies
  between the tips of the gripper's two fingers; find it there by eye.
"""
_METHOD_UNAIDED = (
    _METHOD_V2.replace(
        "   the table, and get its image position with marker_position.",
        "   the table, and read where its grasp point (between the fingertips)\n"
        "   appears in the top image by eye.",
    )
    .replace(
        "   and divide how far marker_position moved by 0.05.",
        "   and divide how far its grasp point moved in the image by 0.05.",
    )
    .replace(
        "5. Look again, re-read the target near the gripper by eye, and repeat until",
        "5. Look again, re-read the target and the grasp point by eye, and repeat until",
    )
)
_EXAMPLE_UNAIDED = """\
## Example (made-up numbers)
Cell 1, measure s near the target:
```python
robot.move(left=(0.30, 0.10, 0.10))
show(robot.look("top"), "left at x=0.30")
robot.move(left=(0.35, 0.10, 0.10))             # +5 cm in x; the top view after the cell shows it
```
Cell 2, after reading the grasp point at (420, 610) and then (424, 540), so
s = 70 / 0.05 = 1400 units per metre, and the target at (380, 470) in the
latest image:
```python
s = 1400.0
grasp, target = (424, 540), (380, 470)
dx, dy = -(target[1] - grasp[1]) / s, -(target[0] - grasp[0]) / s
x, y, z = robot.state().left.pose.position
robot.move(left=(x + dx, y + dy, z))
show(robot.look("top"), "after the step")
print(round(dx, 3), round(dy, 3))
```
"""

MINIMAL_V2_SDK_DESCRIPTION = (
    _INTRO_V2
    + _FRAMES_V2.replace("{gripper}", _GRIPPER_AIDED)
    + _IMAGES_V2
    + _METHOD_V2
    + _MOTION_V2
    + _LIMITS_V2
    + _EXAMPLE_V2
)
#: ``minimal_v2`` without the training aids: natural finger colour, no ``marker_position``;
#: the deployment and evaluation interface.
MINIMAL_V2_UNAIDED_SDK_DESCRIPTION = (
    _INTRO_V2
    + _FRAMES_V2.replace("{gripper}", _GRIPPER_UNAIDED)
    + _IMAGES_V2
    + _METHOD_UNAIDED
    + _MOTION_V2
    + _LIMITS_V2
    + _EXAMPLE_UNAIDED
)

_KINEMATICS_V3 = """\
## Kinematics (plan only: nothing moves, no time passes)
Each arm has 6 revolute joints (joint1 at the base .. joint6 at the wrist); joint angles
are in radians, in the order robot.state().left.joints lists them. These calls answer
questions about the robot itself; they know nothing about the objects or the cameras.
- robot.ik(arm, position, quat=None) -> IKSolution: joint angles that put the grasp point
  at `position` (with `quat`, or the orientation `move` would choose itself, reported in
  .quat). Truthy when .ok; then .joints holds the 6 angles. When not ok, .reason is
  "out_of_reach", "orientation_unreachable", "joint_limit", "below_table" or
  "no_orientation", .message explains it, and .nearest_reachable_position is the closest
  point the grasp point can reach in that direction when known. Solved from the arm's
  current joints, as `move` would. The planner does not check collisions with objects,
  the table or the other arm, so a solved pose can still be blocked when moving there
  (the motion feedback then warns that the arm is away from its commanded pose); far out,
  beyond about x = 0.6 m, that happens even with nothing in the way.
- robot.fk(arm, joints) -> Pose: where the grasp point would be with those joint angles.
- robot.joint_limits(arm) -> (lower, upper): the joint angles the arm can be commanded to.
- robot.quality(arm, joints=None) -> dict for `joints` (default: the current ones):
  "manipulability" (m^3; near 0 the arm is close to a singular pose and small moves need
  large joint motions), "min_singular_value" (m/rad), "limit_margin_rad" and
  "closest_limit_joint" (how close the nearest joint is to its limit).
- robot.orientations(arm, position) -> names of the orientations `move` can choose that
  reach `position`: "down", "down_yaw180", "down_yaw90", "down_yaw-90", "tilt30",
  "tilt45", "tilt60", "forward" (tilted toward +x by that many degrees).
- robot.move_joints(arm, joints, gripper=None, duration=None): move one arm straight in
  joint space (simulated time passes; the other arm holds). Joint angles outside the
  limits raise UnreachableError before anything moves.
Use them to choose an arm and an approach before moving, to check a whole path (above the
object, down, lifted, over the goal) before starting it, and to read why a target is out
of reach instead of guessing.

"""

_EXAMPLE_KIN_V3 = """\
Checking a path before moving (made-up numbers):
```python
path = [(0.42, 0.12, 0.10), (0.42, 0.12, 0.03), (0.42, 0.12, 0.12), (0.30, 0.25, 0.12)]
for p in path:
    sol = robot.ik("left", p)
    print(p, sol.ok, sol.reason, round(robot.quality("left", sol.joints)["limit_margin_rad"], 2) if sol else "")
```
"""

#: ``minimal_v2_unaided`` plus the robot's own kinematics (``minimal_v3_unaided``).
MINIMAL_V3_UNAIDED_SDK_DESCRIPTION = (
    _INTRO_V2
    + _FRAMES_V2.replace("{gripper}", _GRIPPER_UNAIDED)
    + _IMAGES_V2
    + _METHOD_UNAIDED
    + _MOTION_V2
    + _KINEMATICS_V3
    + _LIMITS_V2
    + _EXAMPLE_UNAIDED
    + _EXAMPLE_KIN_V3
)

SDK_DESCRIPTION = (
    _INTRO + _FRAMES + _ORIENTATION + _SENSING_FULL + _MOTION + _LIMITS + _EXAMPLE_FULL
)
MINIMAL_SDK_DESCRIPTION = (
    _INTRO + _FRAMES + _ORIENTATION + _SENSING_MINIMAL + _MOTION + _LIMITS + _EXAMPLE_MINIMAL
)
MINIMAL_DEPTH_SDK_DESCRIPTION = (
    _INTRO
    + _FRAMES
    + _ORIENTATION
    + _SENSING_MINIMAL_DEPTH
    + _MOTION
    + _LIMITS
    + _EXAMPLE_MINIMAL_DEPTH
)
_TEMPLATES = {
    "full": SDK_DESCRIPTION,
    "minimal": MINIMAL_SDK_DESCRIPTION,
    "minimal_depth": MINIMAL_DEPTH_SDK_DESCRIPTION,
    "minimal_v2": MINIMAL_V2_SDK_DESCRIPTION,
    "minimal_v2_unaided": MINIMAL_V2_UNAIDED_SDK_DESCRIPTION,
    "minimal_v3_unaided": MINIMAL_V3_UNAIDED_SDK_DESCRIPTION,
}


def describe_sdk(
    info: C.BackendInfo | None = None,
    limits: C.SessionLimits | None = None,
    profile: str = "full",
) -> str:
    """The exact SDK text shown to the model at reset, specialised to a backend and profile.

    The ``minimal`` text describes RGB-only cameras without calibration and leaves out the
    workspace bounds and backend notes, which carry scene geometry; ``minimal_depth``
    adds an estimated depth map and says the same whatever the depth source is.
    """
    lim = limits or C.SessionLimits()
    template = _TEMPLATES.get(profile)
    if template is None:
        raise ValueError(f"Expected profile in {sorted(_TEMPLATES)}, got {profile!r}")
    text = template.format(
        max_images=lim.max_images_per_cell,
        max_chars=lim.max_cell_chars,
        max_stdout=lim.max_stdout_chars,
        timeout=lim.cell_compute_timeout_s,
    )
    if info is None:
        return text
    if profile in ("minimal_v2", "minimal_v2_unaided", "minimal_v3_unaided"):
        lines = ["", "## This robot"]
        facts = info.extra.get("operator_notes")
        if facts:
            lines += [f"- {line}" for line in facts]
        lines.append(
            f"- Max tool speed {info.max_tool_speed_m_s:.2f} m/s; gripper max opening "
            f"{info.gripper_max_width_m * 1000:.0f} mm."
        )
        return text + "\n".join(lines) + "\n"
    if profile in ("minimal", "minimal_depth"):
        images = "RGB only" if profile == "minimal" else "RGB and estimated depth"
        lines = [
            "",
            "## This robot",
            f"- Backend: {info.name}. Cameras: {', '.join(info.cameras)} (images {info.image_size[1]}x{info.image_size[0]} WxH, {images}, uncalibrated).",
            f"- Max tool speed {info.max_tool_speed_m_s:.2f} m/s; gripper max opening {info.gripper_max_width_m * 1000:.0f} mm.",
            f"- Physics step {info.physics_dt_s * 1000:.1f} ms, control step {info.control_dt_s * 1000:.1f} ms.",
        ]
        return text + "\n".join(lines) + "\n"
    b = info.workspace_bounds
    bounds = ", ".join(f"{k} in [{lo:.2f}, {hi:.2f}]" for k, (lo, hi) in b.items())
    lines = [
        "",
        "## This robot",
        f"- Backend: {info.name}. Cameras: {', '.join(info.cameras)} (images {info.image_size[1]}x{info.image_size[0]} WxH).",
        f"- Depth images: {'available (look(..., depth=True))' if info.has_depth else 'NOT available (frame.depth is None; use pixel_to_world)'}.",
        f"- Nominal reachable workspace (W, metres): {bounds}.",
        f"- Max tool speed {info.max_tool_speed_m_s:.2f} m/s; gripper max opening {info.gripper_max_width_m * 1000:.0f} mm.",
        f"- Physics step {info.physics_dt_s * 1000:.1f} ms, control step {info.control_dt_s * 1000:.1f} ms.",
    ]
    if info.notes:
        lines.append(f"- Notes: {info.notes.strip()}")
    return text + "\n".join(lines) + "\n"
