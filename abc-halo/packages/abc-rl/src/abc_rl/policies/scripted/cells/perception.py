# ruff: noqa: F821
# Perception helpers: segment objects on the table from the top RGB-D frame.
# Everything is in the workspace frame W (metres, z = 0 on the table).
# Only numpy is used, so the same code runs in the robot sandbox.

# Table area searched for objects.  x starts past the arm bases; the table edge
# is at x = 0.05 and y = +-0.65.
TABLE_X_M = (0.06, 0.64)
TABLE_Y_M = (-0.62, 0.62)
# Points at least 3 mm above the table count as object; the table depth is exact
# in simulation, and 3 mm keeps the 5 mm thick ladle and whisk handles.
MIN_HEIGHT_M = 0.003


def cloud(frame):
    """Deproject every pixel of a depth frame into W, shape (H, W, 3)."""
    depth = np.asarray(frame.depth, dtype=float)
    fx, fy, cx, cy = frame.intrinsics
    u = np.arange(depth.shape[1])[None, :]
    v = np.arange(depth.shape[0])[:, None]
    p_cam = np.stack([(u - cx) / fx * depth, (v - cy) / fy * depth, depth], axis=-1)
    T = frame.cam_to_workspace
    return p_cam @ T[:3, :3].T + T[:3, 3]


def dilate(mask, r_px=2):
    """Binary dilation by a (2r+1) square, to join thin parts such as whisk wires."""
    out = mask.copy()
    H, W = mask.shape
    for dy in range(-r_px, r_px + 1):
        for dx in range(-r_px, r_px + 1):
            out[max(dy, 0) : H + min(dy, 0), max(dx, 0) : W + min(dx, 0)] |= mask[
                max(-dy, 0) : H + min(-dy, 0), max(-dx, 0) : W + min(-dx, 0)
            ]
    return out


def label(mask):
    """4-connected components of a boolean image, returns (labels, count)."""
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=int)
    n = 0
    for y0, x0 in np.argwhere(mask):
        if labels[y0, x0]:
            continue
        n += 1
        labels[y0, x0] = n
        stack = [(y0, x0)]
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not labels[yy, xx]:
                    labels[yy, xx] = n
                    stack.append((yy, xx))
    return labels, n


def describe(P, pix):
    """Centre, long axis, size and a width profile of one object from its W points."""
    z = P[:, 2]
    height_m = float(np.percentile(z, 98))
    xy = P[:, :2]
    c = xy.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((xy - c).T))
    axis = evecs[:, 1] if evecs[0, 1] >= 0 else -evecs[:, 1]
    perp = np.array([-axis[1], axis[0]])
    s = (xy - c) @ axis
    t = (xy - c) @ perp
    elongation = float(np.sqrt(max(evals[1], 1e-12) / max(evals[0], 1e-12)))
    lying = elongation > 2.0 or height_m < 0.6 * float(s.max() - s.min())
    if lying:
        centre = c + axis * (s.max() + s.min()) / 2 + perp * (t.max() + t.min()) / 2
    else:
        # The camera looks down at 60 deg, so it sees one side of a standing
        # object; the top face is the unbiased part.
        centre = xy[z >= height_m - max(0.012, 0.25 * height_m)].mean(axis=0)
    # Width and height every 1 cm along the long axis, measured from the centre.
    s0 = float((s.max() + s.min()) / 2)
    profile = []
    for st in np.arange(s.min() + 0.005, s.max() - 0.004, 0.01):
        near = np.abs(s - st) < 0.007
        if near.sum() < 3:
            continue
        width_m = float(np.percentile(t[near], 97) - np.percentile(t[near], 3))
        profile.append(
            (round(float(st - s0), 3), round(width_m, 3), round(float(z[near].max()), 3))
        )
    return {
        "center": (round(float(centre[0]), 4), round(float(centre[1]), 4)),
        "axis_yaw": round(float(math.atan2(axis[1], axis[0])), 3),
        "length_m": round(float(s.max() - s.min()), 3),
        "width_m": round(float(t.max() - t.min()), 3),
        "height_m": round(height_m, 3),
        "lying": bool(lying),
        "n_px": int(len(P)),
        "uv": (int(np.median(pix[:, 1])), int(np.median(pix[:, 0]))),
        "profile": profile,
    }


def find_objects(frame, min_px=40, max_height_m=0.32):
    """Segment everything standing on the table, largest first.  Returns (objects, mask)."""
    P = cloud(frame)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    mask = (
        (x > TABLE_X_M[0])
        & (x < TABLE_X_M[1])
        & (y > TABLE_Y_M[0])
        & (y < TABLE_Y_M[1])
        & (z > MIN_HEIGHT_M)
        & (z < max_height_m)
    )
    labels, n = label(dilate(mask))
    objects = []
    for i in range(1, n + 1):
        sel = (labels == i) & mask
        if sel.sum() >= min_px:
            objects.append(describe(P[sel], np.argwhere(sel)))
    objects.sort(key=lambda o: -o["n_px"])
    return objects, mask


def overlay(frame, mask, objects, names=None):
    """Top image with the mask tinted green and each object marked with its W position."""
    img = frame.rgb.copy()
    img[mask] = (img[mask] // 2 + np.array([0, 110, 0])).astype(np.uint8)
    points = []
    for i, o in enumerate(objects):
        name = names[i] if names else f"{i}"
        points.append((*o["uv"], f"{name} {o['center'][0]:.2f},{o['center'][1]:.2f}"))
    return annotate(img, points=points)
