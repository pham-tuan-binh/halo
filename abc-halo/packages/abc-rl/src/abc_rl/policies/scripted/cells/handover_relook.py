# ruff: noqa: F821
# Retry: the object did not end up on the receiver's side.  Look again and plan
# a new handover with the same giver and receiver.
park()
frame = robot.look("top", depth=True)
objects, mask = find_objects(frame)
if not objects:
    print("plan ok=False reason=object_not_seen_on_the_table")
else:
    obj = objects[0]
    plan, reason = plan_handover(obj, giver=giver)
    show(overlay(frame, mask, objects[:1], ["object"]), "retry: object position in W (m)")
    print(f"object center={obj['center'][0]:.3f},{obj['center'][1]:.3f} lying={obj['lying']}")
    print(f"plan ok={plan is not None} reason={reason.replace(' ', '_')}")
