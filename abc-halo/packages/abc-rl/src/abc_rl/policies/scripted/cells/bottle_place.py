# ruff: noqa: F821
# Put the bottle nearest to the bin in it, then report from the gripper width.
park()
frame = robot.look("top", depth=True)
bin_, bottles, mask = find_bin_and_bottles(frame)
todo = [b for b in bottles if not any(math.dist(b["center"], s) < 0.03 for s in skipped)]
if bin_ is None or not todo:
    print(f"next=none remaining={len(bottles)}")
else:
    b = min(todo, key=lambda o: math.dist(o["center"], bin_["center"]))
    arm = arm_for(b["center"])
    outcome = put_in_bin(arm, b, bin_)
    if outcome == "unreachable":
        arm = other(arm)
        outcome = put_in_bin(arm, b, bin_)
    if outcome != "dropped_over_bin":
        skipped.append(b["center"])
    print(
        f"bottle center={b['center'][0]:.3f},{b['center'][1]:.3f} arm={arm} outcome={outcome} remaining={len(todo) - 1}"
    )
