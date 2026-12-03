# ruff: noqa: F821
# Minimal-profile reference: RGB images and tool poses only, no depth, no calibration.
#
# 1. Gripper in the image: close and open a gripper at a known pose; the pixels that
#    turn dark are the closed fingers, whose tips lie just below the grasp point.
# 2. Camera: a pinhole model fitted to grasp-point pixels at known tool positions.
# 3. Objects: pixels on the table that differ from the table colour; a blob's centre
#    is its centroid pixel's ray at 4 cm above the table. No height is estimated: the
#    goals assume a 5.5 cm tall object, within tolerance for tops from 0 to 11 cm.

import itertools

FINGER_DIFF = 90  # summed |RGB| change of a finger pixel between open and closed
FINGER_DARK = 80  # fingers are black; table shadows are lighter than this
# Where the fingertip feature sits relative to the grasp point, W metres, tool straight
# down at yaw 0: the near lower edge of the closed fingers. A property of the gripper,
# not of the camera; measured once against the full profile's calibration (13-15 px
# below and 2-4 px inward of the projected grasp point on every probe).
FEATURE_OFFSET_M = (-0.028, 0.0, -0.012)


def rgb():
    return robot.look("top").rgb.astype(int)


def components(mask):
    """4-connected components, largest first: list of (rows, cols) index arrays."""
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    for y0, x0 in np.argwhere(mask):
        if seen[y0, x0]:
            continue
        stack, pix = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            pix.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        out.append(np.array(pix))
    out.sort(key=lambda p: -len(p))
    return out


def _fingertips(blobs):
    pts = np.concatenate(blobs)
    tips = pts[pts[:, 0] >= pts[:, 0].max() - 4]
    return (float(tips[:, 1].mean()), float(tips[:, 0].mean()))


def grasp_pixels(arms):
    """Fingertip pixel (u, v) per arm, closing and opening one gripper at a time.

    The pixels that turn dark when the gripper closes are its closed fingers; their
    lowest rows are the fingertip feature (``FEATURE_OFFSET_M`` from the grasp point).
    Closing both grippers at once saves time but mixes their blobs.
    """
    out = {}
    for arm in arms:
        a = rgb()
        robot.gripper(**{arm: 0.0})
        b = rgb()
        robot.gripper(**{arm: 1.0})
        closed = (np.abs(a - b).sum(axis=2) > FINGER_DIFF) & (b.mean(axis=2) < FINGER_DARK)
        blobs = [p for p in components(closed)[:2] if len(p) >= 8]
        if blobs:
            out[arm] = _fingertips(blobs)
    return out


# Starting guess for the fit only: a camera somewhere behind and above the robot,
# looking forward and down at the table. The fit moves it to where the probes say.
CAMERA_GUESS = {"position_m": (-0.25, 0.0, 0.85), "pitch_rad": 0.95, "fovy_rad": 1.0}


def _rotation(w):
    """Rotation matrix of the rotation vector ``w`` (Rodrigues)."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3)
    k = np.asarray(w) / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * K @ K


def _base_rotation(pitch_rad):
    """Rows: camera x (image right = robot's right), y (image down), z (view direction)."""
    view = np.array([math.cos(pitch_rad), 0.0, -math.sin(pitch_rad)])
    right = np.array([0.0, -1.0, 0.0])
    return np.stack([right, np.cross(view, right), view])


def _camera(params, R0, shape):
    return {
        "R": _rotation(params[:3]) @ R0,
        "C": np.asarray(params[3:6], float),
        "f": math.exp(params[6]),
        "c": (shape[1] / 2.0, shape[0] / 2.0),
    }


def project(cam, X):
    """Pixel (u, v) of W points, shape (n, 2) for (n, 3) input or (2,) for one point."""
    X = np.asarray(X, float)
    Xc = (X.reshape(-1, 3) - cam["C"]) @ cam["R"].T
    uv = cam["f"] * Xc[:, :2] / Xc[:, 2:3] + np.array(cam["c"])
    return uv[0] if X.ndim == 1 else uv


def fit_camera(X, uv, shape, iterations=200):
    """Pinhole camera (rotation, position, focal length; principal point at the image
    centre) fitted to fingertip pixels at known grasp-point positions by
    Levenberg-Marquardt. The feature is ``FEATURE_OFFSET_M`` from the grasp point; the
    fit cannot measure that offset (a constant offset of every point is the same as
    moving the camera), so it is fixed."""
    X = np.asarray(X, float) + np.array(FEATURE_OFFSET_M)
    uv = np.asarray(uv, float)
    R0 = _base_rotation(CAMERA_GUESS["pitch_rad"])
    f0 = shape[0] / 2.0 / math.tan(CAMERA_GUESS["fovy_rad"] / 2.0)
    p0 = np.array([0.0, 0.0, 0.0, *CAMERA_GUESS["position_m"], math.log(f0)])
    p = p0.copy()

    def residual(q):
        # A weak pull towards the guess (2 px per 10 cm or per e-fold of focal length)
        # keeps few, noisy points from settling on a degenerate camera.
        prior = 20.0 * (q[3:6] - p0[3:6]), [2.0 * (q[6] - p0[6])]
        return np.concatenate([(project(_camera(q, R0, shape), X) - uv).ravel(), *prior])

    r, lam = residual(p), 1e-2
    for _ in range(iterations):
        J = np.empty((r.size, p.size))
        for k in range(p.size):
            dp = np.zeros_like(p)
            dp[k] = 1e-6
            J[:, k] = (residual(p + dp) - r) / 1e-6
        A = J.T @ J
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -J.T @ r)
        r_new = residual(p + step)
        if r_new @ r_new < r @ r:
            p, r, lam = p + step, r_new, lam / 3
            if np.abs(step).max() < 1e-9:
                break
        else:
            lam *= 3
    cam = _camera(p, R0, shape)
    return cam, np.hypot(*(project(cam, X) - uv).T)


def fit_robust(X, uv, shape, max_px=5.0, max_dropped=3):
    """Camera fit that tolerates a few wrong fingertip detections: tries leaving out
    0, 1, 2, ... correspondences and keeps the first fit whose worst residual is under
    ``max_px`` (else the best one found). Returns (camera, worst residual px, kept)."""
    n = len(X)
    best = None
    for k in range(min(max_dropped, n - 5) + 1):
        for dropped in itertools.combinations(range(n), k):
            keep = [i for i in range(n) if i not in dropped]
            cam, err = fit_camera([X[i] for i in keep], [uv[i] for i in keep], shape)
            if best is None or err.max() < best[1]:
                best = (cam, float(err.max()), len(keep))
        if best[1] <= max_px:
            break
    return best


def _rays(cam, u, v):
    d = np.stack([(u - cam["c"][0]) / cam["f"], (v - cam["c"][1]) / cam["f"], np.ones_like(u)], -1)
    return d @ cam["R"]  # camera directions to W


def on_plane_z(cam, u, v, z):
    """W (x, y) of the pixel's ray where it meets the horizontal plane at height z."""
    d = _rays(cam, np.asarray(float(u)), np.asarray(float(v)))
    t = (z - cam["C"][2]) / d[2]
    return cam["C"][:2] + t * d[:2]
