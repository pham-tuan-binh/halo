# ruff: noqa: F821
# Carry the object to the exchange pose.  FAULT INJECTED ON PURPOSE: the giver
# opens before the receiver has closed, so the object falls during the exchange.
robot.move(**{giver: exchange}, duration=2.5)
robot.wait(0.5)
frame = robot.look("top", depth=True)
station, n = locate_receiver_station(frame, plan, option, exchange.position[1])
planned = (EXCHANGE_X_M, -plan["side"] * option["spacing_m"] / 2, EXCHANGE_Z_M)
print(f"free_end n_points={n} station={station} planned={planned}")
station = station or planned
approach_along(receiver, station, receiver_quats(plan), gripper=OPEN)
robot.gripper(**{giver: OPEN}, duration=0.3)
back = np.array(exchange.position) - 0.06 * quat_to_matrix(exchange.quat)[:, 2]
robot.move(**{giver: Pose(tuple(back), exchange.quat)}, duration=0.8)
robot.wait(0.5)
robot.gripper(**{receiver: CLOSED}, duration=0.8)
robot.wait(0.3)
r_gap = gap_m(receiver)
print(f"released transfer_holding={r_gap > 0.003} receiver_gap_m={r_gap:.4f}")
