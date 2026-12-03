# ruff: noqa: F821
# Receiver sets the object down on its own side, then check with the camera.
side = plan["side"]
here = robot.state().arm(receiver).pose
# Only yaw the held object (about z): leaning the hand would tip the object
# and push its far end into the table.
quats = [quat_multiply(quat_z(yaw), here.quat) for yaw in (0.0, 0.3, -0.3, 0.6, -0.6)]
placed = None
# The receiver holds the object off-centre; put the centre, not the hand, at
# |y| = 0.24 (wider placements if the IK refuses).
hand_abs_y_m = PLACE_CENTER_ABS_Y_M - option["center_past_receiver_m"]
for y_abs in (hand_abs_y_m, hand_abs_y_m + 0.04, hand_abs_y_m - 0.04, hand_abs_y_m + 0.08):
    # Pads hold the object at mid-thickness; release it 1 cm above the table.
    xyz = np.array([PLACE_X_M, -side * y_abs, option["receiver_z"] + 0.01])
    try:
        q = approach_along(receiver, xyz, quats, back_m=0.0, duration_s=2.5)
        placed = xyz
        break
    except UnreachableError:
        continue
robot.gripper(**{receiver: OPEN}, duration=0.5)
if placed is not None:
    robot.move(**{receiver: Pose(tuple(placed + [0.0, 0.0, 0.06]), q)}, duration=0.8)
park()
frame = robot.look("top", depth=True)
objects, mask = find_objects(frame)
show(overlay(frame, mask, objects[:1], ["object"]), "after placing")
print(
    f"place reached={placed is not None} at={None if placed is None else placed.round(3).tolist()}"
)
if objects:
    x, y = objects[0]["center"]
    print(
        f"final center={x:.3f},{y:.3f} other_side={y * side <= -0.10} on_table={objects[0]['height_m'] < 0.10}"
    )
else:
    print("final center=none other_side=False")
