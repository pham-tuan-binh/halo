# ruff: noqa: F821
# Minimal-profile reference, part 2: probing, object detection, reaching. Uses the
# camera model and fingertip detection of part 1 (minimal_camera).

# Probe tool positions (W, m) for the left arm, mirrored for the right: spread over the
# near third of the table (bins and boxes stand from x = 0.3 on; an arm that pushes one
# pushes the objects next to it), 13 cm up so the fingertips pass over objects up to about
# 9 cm tall (a pinhole camera is determined by points on one plane), and with the two
# grippers at least 30 cm apart (closer, they hit each other).
PROBES_LEFT = (
    (0.12, 0.16, 0.13),
    (0.12, 0.40, 0.13),
    (0.22, 0.20, 0.13),
    (0.25, 0.42, 0.13),
    (0.18, 0.30, 0.13),
)
TABLE_SEARCH_M = ((0.12, 0.56), (-0.56, 0.56))  # x < 0.12: arm bases and their shadows
MIN_BLOB_PX = 60
RECEPTACLE_MIN_M = 0.12  # smaller horizontal extent of a bin or box footprint
MAX_CORRECTION_PX = 25  # a larger miss means the fingertips were not found, not a bias
OBJECT_Z_M = 0.04  # assumed height of a blob's centroid above the table
ASSUMED_HEIGHT_M = 0.055  # no height is measured; goals assume a low object


def calibrate(depth=False):
    """Park, take the empty background, probe the grasp point at known poses, fit the camera.

    With ``depth`` (minimal_depth profile) the background view's depth map is returned too.
    """
    park_arms()
    view = robot.look("top", depth=True) if depth else robot.look("top")
    background = view.rgb.astype(int)
    X, uv = [], []
    for x, y, z in PROBES_LEFT:
        targets = {"left": Pose((x, y, z), top_down(0.0)), "right": Pose((x, -y, z), top_down(0.0))}
        try:
            result = robot.move(**targets, left_gripper=1.0, right_gripper=1.0)
        except UnreachableError as e:
            print("probe skipped", (x, y, z), e.failure.get("reason"))
            continue
        # A tracking error means the arm is pressed against something: not a clean probe.
        free = [a for a in ("left", "right") if result.tracking_error[a]["pos_m"] < 0.005]
        for arm, p in grasp_pixels(free).items():
            X.append(robot.state().arm(arm).pose.position)
            uv.append(p)
    cam, residual, kept = fit_robust(X, uv, background.shape[:2])
    print(
        f"calibrated probes={len(X)} kept={kept} residual_px={residual:.1f} "
        f"camera_m={np.round(cam['C'], 3)} f_px={cam['f']:.0f}"
    )
    return (cam, background, view.depth) if depth else (cam, background)


def table_pixels(cam, shape):
    """Boolean image of pixels whose ray meets the table plane inside the search area."""
    v, u = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
    d = _rays(cam, u, v)
    t = -cam["C"][2] / d[..., 2]
    x, y = cam["C"][0] + t * d[..., 0], cam["C"][1] + t * d[..., 1]
    (x0, x1), (y0, y1) = TABLE_SEARCH_M
    return (t > 0) & (x > x0) & (x < x1) & (y > y0) & (y < y1)


def find_objects_rgb(cam, background):
    """Objects as dicts with W "center", "height_m", "extent_m", "receptacle", "uv"."""
    img = background.astype(float)
    table = table_pixels(cam, img.shape[:2])
    tc = np.median(img[table], axis=0)
    chroma = img / (img.sum(axis=2, keepdims=True) + 1.0)
    tchroma = tc / tc.sum()
    bright = img.sum(axis=2) / tc.sum()
    # Coloured, very dark or brighter than the table; plain shadows keep the table's
    # chroma and stay between 0.35 and 1.2 of its brightness.
    mask = table & (
        (np.abs(chroma - tchroma).sum(axis=2) > 0.06) | (bright < 0.35) | (bright > 1.2)
    )
    objects = []
    for pix in components(mask):
        if len(pix) < MIN_BLOB_PX:
            break
        rows, cols = pix[:, 0], pix[:, 1]
        center = on_plane_z(cam, float(cols.mean()), float(rows.mean()), OBJECT_Z_M)
        d = _rays(cam, cols.astype(float), rows.astype(float))
        xy = cam["C"][:2] + ((OBJECT_Z_M - cam["C"][2]) / d[:, 2])[:, None] * d[:, :2]
        extent = np.percentile(xy, 95, axis=0) - np.percentile(xy, 5, axis=0)
        objects.append(
            {
                "center": (float(center[0]), float(center[1])),
                "height_m": ASSUMED_HEIGHT_M,
                "extent_m": (float(extent[0]), float(extent[1])),
                # Bins and boxes are wide both ways; a lying bottle is long one way only.
                "receptacle": bool(extent.min() > RECEPTACLE_MIN_M),
                "uv": (int(cols.mean()), int(rows.mean())),
                "n_px": int(len(pix)),
            }
        )
    return objects


def corrected_goal(cam, arm, goal):
    """Hover over ``goal``, measure the grasp point's pixel, and shift ``goal`` by the
    local calibration error seen there (look, move, look again)."""
    hover = (goal[0], goal[1], max(goal[2], 0.10))
    if not move_to(arm, hover, duration=2.0):
        return goal  # tilted: the fingertips are no longer straight below the grasp point
    seen = grasp_pixels([arm]).get(arm)
    if seen is None:
        return goal
    tool = np.asarray(robot.state().arm(arm).pose.position) + np.array(FEATURE_OFFSET_M)
    predicted = project(cam, tool)
    if np.hypot(*(np.array(seen) - predicted)) > MAX_CORRECTION_PX:
        print(
            f"correction arm={arm} skipped pixel_error={np.hypot(*(np.array(seen) - predicted)):.0f}"
        )
        return goal
    # Where the camera model puts the pixel it actually saw, at the tool's height.
    xy_seen = on_plane_z(cam, seen[0], seen[1], tool[2])
    shift = tool[:2] - xy_seen
    print(
        f"correction arm={arm} pixel_error={np.hypot(*(np.array(seen) - predicted)):.1f} shift_m={np.round(shift, 3)}"
    )
    return (goal[0] + shift[0], goal[1] + shift[1], goal[2])


def tool_orientations():
    """Straight down first, then tilted forward: top-down reach ends near x = 0.45 m."""
    out = [top_down(0.0)]
    for tilt in (0.35, 0.6):
        out.append(quat_from_axes((math.sin(tilt), 0.0, -math.cos(tilt)), (0.0, 1.0, 0.0)))
    return out


def move_to(arm, position, duration=1.5):
    """Move ``arm``'s grasp point to ``position`` with the first reachable orientation;
    returns whether that orientation was straight down."""
    last = None
    for i, q in enumerate(tool_orientations()):
        try:
            robot.move(**{arm: Pose(tuple(position), q)}, duration=duration)
            return i == 0
        except UnreachableError as e:
            last = e
    raise last
