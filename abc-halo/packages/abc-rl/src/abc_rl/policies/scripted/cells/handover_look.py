# ruff: noqa: F821
# Look at the table with both arms raised, find the object, plan the handover.
park()
frame = robot.look("top", depth=True)
objects, mask = find_objects(frame)
if not objects:
    print("plan ok=False reason=nothing_on_the_table")
else:
    obj = objects[0]
    plan, reason = plan_handover(obj)
    show(overlay(frame, mask, objects[:1], ["object"]), "top view, object centre in W (m)")
    print(
        f"object center={obj['center'][0]:.3f},{obj['center'][1]:.3f} axis_yaw_rad={obj['axis_yaw']:.2f} "
        f"length_m={obj['length_m']:.3f} width_m={obj['width_m']:.3f} height_m={obj['height_m']:.3f} "
        f"lying={obj['lying']}"
    )
    if plan is None:
        print(f"plan ok=False reason={reason.replace(' ', '_')}")
    else:
        print(
            f"plan ok=True giver={plan['giver']} receiver={plan['receiver']} "
            f"options={len(plan['options'])} spacing_m={plan['options'][0]['spacing_m']:.3f}"
        )
