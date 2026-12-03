# ruff: noqa: F821
# Handover planning: where each gripper holds the object and where they meet.

# Exchange in front of the robot, centred between the arms.  Straight-down
# grasps only reach about 0.15 m above the table at x = 0.3 (joint 4 limit),
# so the hand-off happens low.
EXCHANGE_X_M = 0.28
EXCHANGE_Z_M = 0.10
# Both wrist cameras face the middle (wrist roll limits), so the hands need
# 10 cm between grasp points with the receiver leaning 75 deg outward
# (2.7 cm between the wrist cameras, measured with the arm collision geoms).
MIN_SPACING_M = 0.10
MAX_SPACING_M = 0.16
RECEIVER_TILTS_RAD = (math.radians(75), math.radians(60), math.radians(45))
# Leaning the giver's approach along the object reaches objects beyond
# x = 0.43, where straight-down grasps run into the joint 4 limit.
GIVER_TILTS_RAD = (0.0, 0.35, 0.6)
# Open fingers leave 9.5 cm; keep 2 cm for position error.
MAX_PINCH_WIDTH_M = 0.075
# Parts thinner than 2 cm (rolling pin knobs) slip under the object's weight;
# parts wider than 5 cm (brush heads) leave little pad travel for grip force.
THIN_M = 0.02
WIDE_M = 0.05
# Final resting place of the object centre; native success needs |y| >= 0.10.
PLACE_X_M = 0.30
PLACE_CENTER_ABS_Y_M = 0.24


def grasp_height_m(top_m):
    """Tool height for pinching a lying object whose top is at ``top_m``."""
    return max(MIN_GRASP_Z_M, 0.5 * top_m)


def plan_handover(o, giver=None):
    """Choose giver, receiver and ranked pairs of grasp stations for object ``o``.

    Returns (plan, reason).  ``plan`` is None when the object is outside what
    this controller handles: standing, or no two pinchable stations 10-16 cm
    apart.
    """
    if not o["lying"]:
        return None, f"object stands {o['height_m']:.3f} m tall; only lying objects are handed over"
    stations = [(s, w, h) for s, w, h in o["profile"] if w < MAX_PINCH_WIDTH_M]
    pairs = []
    for sg, wg, hg in stations:
        for sr, wr, hr in stations:
            d = abs(sr - sg)
            if not MIN_SPACING_M <= d <= MAX_SPACING_M:
                continue
            # The giver alone carries the object first: keep its pinch near
            # the middle so the object does not pivot out.
            cost = abs(sg) + 0.5 * abs(sr) + 0.5 * (d - MIN_SPACING_M)
            cost += 0.1 * ((wg < THIN_M) + (wr < THIN_M) + (wg > WIDE_M) + (wr > WIDE_M))
            pairs.append((cost, sg, sr, hg, hr))
    if not pairs:
        return None, (
            f"no two pinchable stations {MIN_SPACING_M:.2f}-{MAX_SPACING_M:.2f} m apart "
            f"(length {o['length_m']:.3f} m, width {o['width_m']:.3f} m)"
        )
    pairs.sort()
    # The giver is the arm on the object's side, unless a retry keeps the roles.
    giver = giver or ("left" if o["center"][1] > 0 else "right")
    c = np.array(o["center"])
    a = np.array([math.cos(o["axis_yaw"]), math.sin(o["axis_yaw"])])
    options = []
    for _, sg, sr, hg, hr in pairs[:6]:
        options.append(
            {
                "giver_xy": (c + sg * a).round(4).tolist(),
                "giver_z": round(grasp_height_m(hg), 4),
                # Unit xy direction from the giver's station to the receiver's.
                "to_receiver": (np.sign(sr - sg) * a).round(4).tolist(),
                "receiver_z": round(grasp_height_m(hr), 4),
                "receiver_thickness_m": round(hr, 4),
                "spacing_m": round(abs(sr - sg), 3),
                # Object centre beyond the receiver's station, along the
                # direction pointing at the receiver (negative: back toward
                # the giver).  Used to place the centre, not the hand.
                "center_past_receiver_m": round(-sr * float(np.sign(sr - sg)), 3),
            }
        )
    plan = {
        "giver": giver,
        "receiver": other(giver),
        "side": 1.0 if giver == "left" else -1.0,
        "axis_yaw": o["axis_yaw"],
        "options": options,
    }
    return plan, "ok"


def giver_candidates(plan, option):
    """(grasp pose, exchange pose) pairs for one station option, most preferred first.

    The exchange pose is the grasp pose turned about z so that the receiver's
    station points straight at the receiver; the object stays level.
    """
    side = plan["side"]
    d = np.array(option["to_receiver"])
    turn = math.atan2(-side, 0.0) - math.atan2(d[1], d[0])
    x, y = option["giver_xy"]
    grasp_xyz = (x, y, option["giver_z"])
    ex_xyz = (EXCHANGE_X_M, side * option["spacing_m"] / 2, EXCHANGE_Z_M)
    # Lean outward, away from the giver's base.
    base = np.array([0.0, 0.31 * side])
    out = []
    # Up to 20 deg of yaw at the exchange is harmless (the receiver aims at what
    # it sees) and frees the wrist roll for objects lying next to the bases.
    for tilt in GIVER_TILTS_RAD:
        for q in grasp_quats(plan["axis_yaw"], tilt, toward=np.array([x, y]) - base):
            for yaw in (0.0, 0.35, -0.35):
                out.append((Pose(grasp_xyz, q), Pose(ex_xyz, quat_multiply(quat_z(turn + yaw), q))))
    return out


def receiver_quats(plan):
    """Receiver orientations at the exchange: closing along x, leaning outward."""
    side = plan["side"]
    out = []
    for t in RECEIVER_TILTS_RAD:
        approach = (0.0, side * math.sin(t), -math.cos(t))
        out += [quat_from_axes(approach, (c, 0.0, 0.0)) for c in (1.0, -1.0)]
    return out


def locate_receiver_station(frame, plan, option, giver_y_m):
    """Find the receiver's grasp point on the object held in the air.

    The object sags or slips in the giver's pinch, so the receiver aims at what
    the top camera sees, not at the planned point.  Returns (xyz, n_points) or
    (None, 0) when nothing is visible on the receiver's side.
    """
    P = cloud(frame)
    along = (P[..., 1] - giver_y_m) * -plan["side"]
    # The giver's own fingers reach 3.5 cm along the object; start beyond them.
    sel = (
        (np.abs(P[..., 0] - EXCHANGE_X_M) < 0.08)
        & (along > 0.035)
        & (along < option["spacing_m"] + 0.06)
        & (P[..., 2] > 0.01)
        & (P[..., 2] < EXCHANGE_Z_M + 0.06)
    )
    pts, a = P[sel], along[sel]
    if len(pts) < 10:
        return None, 0
    reach = min(option["spacing_m"], float(np.percentile(a, 98)) - 0.02)
    near = pts[np.abs(a - reach) < 0.012]
    if len(near) < 3:
        return None, 0
    top_m = float(np.percentile(near[:, 2], 95))
    x, y = float(np.median(near[:, 0])), float(np.median(near[:, 1]))
    # Pinch at mid-thickness, but never below the visible top's half.
    z = top_m - 0.5 * min(option["receiver_thickness_m"], top_m)
    return (round(x, 4), round(y, 4), round(z, 4)), int(len(pts))
