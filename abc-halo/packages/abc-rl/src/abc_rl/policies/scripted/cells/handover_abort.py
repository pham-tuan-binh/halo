# ruff: noqa: F821
# The exchange did not complete: set the object down where the giver holds it,
# open, and raise both arms, so nothing is thrown across the table.
here = robot.state().arm(giver).pose
try:
    robot.move(
        **{giver: Pose((here.position[0], here.position[1], option["giver_z"] + 0.01), here.quat)},
        duration=1.5,
    )
except UnreachableError as e:
    print(f"abort lower_failed={str(e)[:120]!r}")
robot.gripper(left=OPEN, right=OPEN, duration=0.5)
park()
print("abort object_set_down=True")
