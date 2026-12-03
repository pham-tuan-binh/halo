# ruff: noqa: F821
# Full-profile reference: depth segmentation (perception cell), approach and grasp.
RECEPTACLE_MIN_M = (0.16, 0.10)  # length and width of a bin or box footprint


def detect():
    """Park, look with depth, mark receptacles; returns the object list."""
    park_arms()
    frame = robot.look("top", depth=True)
    objects, mask = find_objects(frame)
    for o in objects:
        o["receptacle"] = o["length_m"] > RECEPTACLE_MIN_M[0] and o["width_m"] > RECEPTACLE_MIN_M[1]
    show(overlay(frame, mask, objects), "detected objects")
    return objects


def orientations(obj):
    yaw = obj["axis_yaw"] if obj["lying"] else 0.0
    return [q for tilt in (0.0, 0.35, 0.6) for q in grasp_quats(yaw, tilt)]


def reach(arm, obj, rung):
    goal = goal_point(rung, obj)
    q = approach_along(arm, goal, orientations(obj), back_m=0.08, gripper=OPEN)
    s = robot.state().arm(arm).pose.position
    print(
        f"reached arm={arm} goal={tuple(round(v, 3) for v in goal)} tool={tuple(round(v, 3) for v in s)}"
    )
    return q


def grasp_lift(arm, obj):
    h = obj["height_m"]
    for z in (max(min(0.5 * h, h - 0.015), MIN_GRASP_Z_M), max(0.3 * h, MIN_GRASP_Z_M)):
        approach_along(
            arm,
            (obj["center"][0], obj["center"][1], z),
            orientations(obj),
            back_m=0.08,
            gripper=OPEN,
        )
        robot.gripper(**{arm: CLOSED}, duration=0.6)
        robot.wait(0.3)
        if gap_m(arm) > 0.004:
            p = robot.state().arm(arm).pose
            robot.move(**{arm: p.offset(dz=0.12)}, duration=1.5)
            print(f"lifted arm={arm} gap_m={gap_m(arm):.4f} holding={gap_m(arm) > 0.004}")
            return True
        robot.move(**{arm: robot.state().arm(arm).pose.offset(dz=0.08)}, **{f"{arm}_gripper": OPEN})
    print(f"lifted arm={arm} holding=False reason=empty_grasp")
    return False
