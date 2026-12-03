# ruff: noqa: F821
# minimal_depth reference, part 3: objects from the estimated depth map. Uses the
# fitted camera of part 1 and the probing of part 2.
#
# The depth image is an estimate of unknown scale and offset. The fitted camera says
# how far the table plane (z = 0) is along each pixel's ray, so an affine map from the
# estimate to that distance is fitted on table pixels; mapped depth then gives every
# pixel a workspace point. Objects are pixels standing out of the table plane by more
# than the fit's own noise (and the colour mask of part 2); their centre is the median
# of their top-surface points and their height a high percentile of the heights.

MIN_HEIGHT_M = 0.015  # a pixel this far above the table plane belongs to an object ...
RAISED_FIT_MULTIPLE = 3  # ... or this many times the table fit's median residual, if larger
HEIGHT_PERCENTILE = 90  # object height: robust top, not the single highest pixel
TABLE_FIT_ROUNDS = 6  # trimmed refits of the depth map onto the table plane
TABLE_FIT_KEEP_PERCENT = 60  # the share of table-area pixels kept per round: most are table


def table_depth(cam, shape):
    """Distance along the optical axis to the table plane z = 0 per pixel, and the W ray."""
    v, u = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
    d = _rays(cam, u, v)  # camera z = 1 per unit, so t below is depth along the optical axis
    t = -cam["C"][2] / d[..., 2]
    return t, d


def depth_to_table(cam, est, table):
    """Affine map (a, b) with a * est + b ~ table-plane depth, fitted on table pixels.

    Objects and arms also fall inside the table area, so each round refits on the
    pixels that agree best with the previous fit (a trimmed least squares); the first
    fit is a median line, which they cannot pull.
    """
    t, _ = table_depth(cam, est.shape)
    keep = table & np.isfinite(est) & (t > 0)
    e, tt = est[keep], t[keep]
    lo, hi = np.percentile(e, [25, 75]), np.percentile(tt, [25, 75])
    a = float((hi[1] - hi[0]) / max(lo[1] - lo[0], 1e-6))
    b = float(np.median(tt) - a * np.median(e))
    for _ in range(TABLE_FIT_ROUNDS):
        resid = np.abs(a * e + b - tt)
        inliers = resid <= np.percentile(resid, TABLE_FIT_KEEP_PERCENT)
        A = np.stack([e[inliers], np.ones(int(inliers.sum()))], axis=1)
        (a, b), *_ = np.linalg.lstsq(A, tt[inliers], rcond=None)
    resid = np.abs(a * e + b - tt)
    return float(a), float(b), float(np.median(resid))


def workspace_points(cam, est, a, b):
    """W point of every pixel from the mapped depth: (H, W, 3)."""
    _, d = table_depth(cam, est.shape)
    depth = a * est + b
    return cam["C"] + depth[..., None] * d


def find_objects_depth(cam, background, est):
    """Objects as in find_objects_rgb, with measured centres and heights."""
    img = background.astype(float)
    table = table_pixels(cam, img.shape[:2])
    a, b, fit_m = depth_to_table(cam, est, table)
    X = workspace_points(cam, est, a, b)
    height = X[..., 2]
    tc = np.median(img[table], axis=0)
    chroma = img / (img.sum(axis=2, keepdims=True) + 1.0)
    bright = img.sum(axis=2) / tc.sum()
    colour = (np.abs(chroma - tc / tc.sum()).sum(axis=2) > 0.06) | (bright < 0.35) | (bright > 1.2)
    # A noisy map leaves the table itself centimetres off the plane; only heights well
    # above that noise floor count as objects, the colour mask covers the rest.
    raised = height > max(MIN_HEIGHT_M, RAISED_FIT_MULTIPLE * fit_m)
    print(
        f"depth_map a={a:.3f} b={b:.3f} table_fit_m={fit_m:.3f} "
        f"raised_px={int((table & raised).sum())} colour_px={int((table & colour).sum())}"
    )
    objects = []
    for pix in components(table & (raised | colour)):
        if len(pix) < MIN_BLOB_PX:
            break
        rows, cols = pix[:, 0], pix[:, 1]
        h = height[rows, cols]
        top = h > np.percentile(h, 50)  # upper half: the visible top surface
        xy = np.median(X[rows[top], cols[top], :2], axis=0)
        h_obj = float(np.clip(np.percentile(h, HEIGHT_PERCENTILE), 0.01, 0.30))
        pts = X[rows, cols, :2]
        extent = np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0)
        objects.append(
            {
                "center": (float(xy[0]), float(xy[1])),
                "height_m": h_obj,
                "extent_m": (float(extent[0]), float(extent[1])),
                "receptacle": bool(extent.min() > RECEPTACLE_MIN_M),
                "uv": (int(cols.mean()), int(rows.mean())),
                "n_px": int(len(pix)),
            }
        )
    return objects
