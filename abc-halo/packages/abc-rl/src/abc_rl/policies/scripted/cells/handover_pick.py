# ruff: noqa: F821
# Giver picks the object.  Each candidate (station pair x approach lean x finger
# orientation) is one motion call that first visits the exchange pose with the
# empty gripper: the IK checks every waypoint before anything moves, so a
# grasp is only taken if the wrist can also turn it to the exchange pose
# (wrist roll is limited to +-120 deg).
giver, receiver = plan["giver"], plan["receiver"]
option, grasp, exchange = None, None, None
tried = 0
for opt in plan["options"]:
    for g, ex in giver_candidates(plan, opt):
        tried += 1
        approach = quat_to_matrix(g.quat)[:, 2]
        hover = Pose(tuple(np.array(g.position) - 0.08 * approach), g.quat)
        near = Pose(tuple(np.array(g.position) - 0.02 * approach), g.quat)
        lift = g.offset(dz=0.10)
        try:
            robot.move_waypoints(
                [
                    {giver: ex, f"{giver}_gripper": OPEN, "duration": 3.0},
                    {giver: hover, "duration": 2.5},
                    {giver: near, "duration": 0.8},
                    {giver: g, "duration": 0.6},
                    {f"{giver}_gripper": CLOSED, "duration": 0.8},
                    {giver: lift, "duration": 1.2},
                ]
            )
        except UnreachableError:
            continue
        option, grasp, exchange = opt, g, ex
        break
    if option is not None:
        break
if option is None:
    print(f"pick arm={giver} holding=False reason=no_reachable_grasp tried={tried}")
else:
    gap = gap_m(giver)
    tilt = math.degrees(math.acos(min(1.0, -quat_to_matrix(grasp.quat)[2, 2])))
    # Fully closed pads are 1 mm apart; anything wider means something is held.
    print(
        f"pick arm={giver} station={option['giver_xy']} tilt_deg={tilt:.0f} gap_m={gap:.4f} holding={gap > 0.003}"
    )
