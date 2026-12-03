# ruff: noqa: F821
# Resolve a target designator against detected objects. An object is a dict with
# "center" (W x, y in metres), "height_m" and "receptacle" (True for a bin or box).
_DESIGNATOR_KEYS = {
    "max_y": lambda o, r: o["center"][1],
    "min_y": lambda o, r: -o["center"][1],
    "min_x": lambda o, r: -o["center"][0],
    "max_x": lambda o, r: o["center"][0],
    "min_abs_y": lambda o, r: -abs(o["center"][1]),
    "max_abs_y": lambda o, r: abs(o["center"][1]),
    "near_receptacle": lambda o, r: -math.hypot(o["center"][0] - r[0], o["center"][1] - r[1]),
}


def resolve(objects, target):
    """The object a designator names, or None when it cannot be resolved here."""
    cands = [o for o in objects if not o.get("receptacle")]
    if target.get("half") == "left":
        cands = [o for o in cands if o["center"][1] >= 0.03]
    elif target.get("half") == "right":
        cands = [o for o in cands if o["center"][1] <= -0.03]
    if not cands:
        return None
    kind = target["kind"]
    if kind == "only":
        return cands[0] if len(cands) == 1 else None
    receptacles = [o for o in objects if o.get("receptacle")]
    if kind == "near_receptacle" and not receptacles:
        return None
    ref = receptacles[0]["center"] if receptacles else None
    return max(cands, key=lambda o: _DESIGNATOR_KEYS[kind](o, ref))


# Raised poses beside each arm base, outside the top camera's view of the table; the
# highest one hits a joint limit from some start poses, so lower ones are fallbacks.
PARK_QUATS = {"left": (-0.206, 0.064, -0.534, 0.817), "right": (0.193, 0.072, 0.532, 0.821)}
PARK_POSITIONS = ((-0.025, 0.40, 0.61), (-0.025, 0.40, 0.55), (0.0, 0.40, 0.50))


def park_arms():
    """Both arms to the first reachable raised pose, grippers open."""
    for x, y, z in PARK_POSITIONS:
        try:
            robot.move(
                left=Pose((x, y, z), PARK_QUATS["left"]),
                right=Pose((x, -y, z), PARK_QUATS["right"]),
                left_gripper=1.0,
                right_gripper=1.0,
                duration=2.0,
            )
            return
        except UnreachableError as e:
            last = e
    raise last


def arm_for(center):
    return "left" if center[1] >= 0 else "right"


def goal_point(rung, obj):
    """Where the grasp point should end for a reach rung, W metres."""
    h = obj["height_m"]
    if rung in ("reach_above", "reach_both"):
        return (obj["center"][0], obj["center"][1], h + 0.075)
    return (obj["center"][0], obj["center"][1], max(0.7 * h, 0.015))
