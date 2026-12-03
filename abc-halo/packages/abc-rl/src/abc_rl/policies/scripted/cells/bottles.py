# ruff: noqa: F821
# Bottle placement helpers: find the bin and the bottles, carry a bottle over the
# bin and let it fall in.

# The bin is the only object taller than 15 cm (bins are 0.21-0.28 m tall,
# bottles lie on their side, 4-6 cm high).
BIN_MIN_HEIGHT_M = 0.15
# Release height above the rim: the gripper holds the bottle tipped upright,
# so its lower half (up to 11 cm) hangs below the pads.
RELEASE_ABOVE_RIM_M = 0.12
# Turning the closed gripper about its closing axis tips the bottle toward
# upright; the arm reaches above the rim only with the approach near level
# and pointing away from its base.
CARRY_TURNS_RAD = (math.pi / 2, -math.pi / 2, math.radians(60), math.radians(-60))


def find_bin_and_bottles(frame):
    """Split the scene into the bin (tallest object) and bottles (everything else).

    Returns (bin, bottles, mask).  ``bin`` has ``center``, ``height_m`` and
    ``radius_m`` (rim radius seen from above); bottles are ``describe()`` dicts.
    """
    objects, mask = find_objects(frame)
    tall = [o for o in objects if o["height_m"] > BIN_MIN_HEIGHT_M]
    if not tall:
        return None, objects, mask
    b = max(tall, key=lambda o: o["n_px"])
    P = cloud(frame)
    c = np.array(b["center"])
    # Rim radius: horizontal spread of the points within 3 cm of the bin top.
    near = (
        mask
        & (np.hypot(P[..., 0] - c[0], P[..., 1] - c[1]) < 0.2)
        & (P[..., 2] > b["height_m"] - 0.03)
    )
    rim = P[near]
    radius = (
        float(np.percentile(np.hypot(rim[:, 0] - c[0], rim[:, 1] - c[1]), 90)) if len(rim) else 0.1
    )
    # Re-centre on the rim ring: the near wall hides part of the opening.
    if len(rim) > 20:
        c = 0.5 * (rim[:, :2].min(axis=0) + rim[:, :2].max(axis=0))
    bin_ = {
        "center": (round(float(c[0]), 4), round(float(c[1]), 4)),
        "height_m": b["height_m"],
        "radius_m": round(radius, 3),
        "uv": b["uv"],
    }
    # Bottles touching the bin merge with it; anything else short is a bottle.
    bottles = [o for o in objects if o is not b and o["height_m"] < 0.10]
    return bin_, bottles, mask


def arm_for(xy):
    """The arm on the bottle's side of the table."""
    return "left" if xy[1] >= 0 else "right"


def carry_poses(arm, grasp_quat, above_xyz):
    """Poses above the bin: the gripper turned about its closing axis (bottle
    tipped toward upright), then yawed so the approach points away from the arm
    base, which is where the arm can reach high.  Best candidates first."""
    closing = quat_to_matrix(grasp_quat)[:, 1]
    base = np.array([0.0, 0.31 if arm == "left" else -0.31, 0.0])
    outward = np.array(above_xyz) - base
    outward[2] = 0.0
    outward /= np.linalg.norm(outward)
    scored = []
    for turn in CARRY_TURNS_RAD:
        h = math.sin(turn / 2)
        q_turn = (math.cos(turn / 2), h * closing[0], h * closing[1], h * closing[2])
        q = quat_multiply(q_turn, grasp_quat)
        for yaw in np.radians(np.arange(0, 360, 30)):
            qy = quat_multiply(quat_z(yaw), q)
            score = float(quat_to_matrix(qy)[:, 2] @ outward)
            if score > 0.5:
                scored.append(
                    (-score, abs(math.remainder(yaw, 2 * math.pi)), Pose(tuple(above_xyz), qy))
                )
    scored.sort(key=lambda t: t[:2])
    return [p for _, _, p in scored[:8]]


def put_in_bin(arm, bottle, bin_):
    """Pick one bottle and release it above the bin.  Returns a status string."""
    x, y = bottle["center"]
    z = max(MIN_GRASP_Z_M, 0.5 * bottle["height_m"])
    base = np.array([0.0, 0.31 if arm == "left" else -0.31])
    quats = []
    for tilt in (0.0, 0.35, 0.6):
        quats += grasp_quats(bottle["axis_yaw"], tilt, toward=np.array([x, y]) - base)
    above = (bin_["center"][0], bin_["center"][1], bin_["height_m"] + RELEASE_ABOVE_RIM_M)
    for q in quats:
        g = Pose((x, y, z), q)
        approach = quat_to_matrix(q)[:, 2]
        hover = Pose(tuple(np.array(g.position) - 0.08 * approach), q)
        for carry in carry_poses(arm, q, above):
            # Pull back over the arm's own base at carry height before moving
            # over the bin: a direct joint-space path from the table sweeps
            # the arm through the 0.27 m tall bin and tips it over.  The IK
            # also finds the carry pose more reliably from there.
            tuck = Pose((0.22, base[1], above[2] - 0.05), carry.quat)
            try:
                # One call: the IK accepts the grasp and the carry pose before
                # anything moves, so an unreachable bin never strands a bottle.
                robot.move_waypoints(
                    [
                        {arm: hover, f"{arm}_gripper": OPEN, "duration": 2.0},
                        {arm: g, "duration": 0.8},
                        {f"{arm}_gripper": CLOSED, "duration": 0.8},
                        {arm: g.offset(dz=0.12), "duration": 1.0},
                        {arm: tuck, "duration": 1.5},
                        {arm: carry, "duration": 2.0},
                    ]
                )
            except UnreachableError:
                continue
            held = gap_m(arm) > 0.003
            robot.gripper(**{arm: OPEN}, duration=0.4)
            robot.wait(0.6)
            return "dropped_over_bin" if held else "grasp_missed"
    return "unreachable"
