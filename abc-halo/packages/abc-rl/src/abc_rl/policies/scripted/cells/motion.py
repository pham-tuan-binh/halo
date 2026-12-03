# ruff: noqa: F821
# Motion helpers: park the arms out of the camera view and grasp from above.

# Raised pose next to each arm base; from here the arms are outside the top
# camera image, so nothing on the table is hidden behind them.
PARK = {
    "left": Pose((-0.025, 0.40, 0.61), (-0.206, 0.064, -0.534, 0.817)),
    "right": Pose((-0.025, -0.40, 0.61), (0.193, 0.072, 0.532, 0.821)),
}
# The tool origin sits 12 mm short of the fingertips; keep the tips 3 mm above
# the table.
MIN_GRASP_Z_M = 0.015
OPEN, CLOSED = 1.0, 0.0


def other(arm):
    return "right" if arm == "left" else "left"


def park(*arms):
    """Raise the given arms (default both) out of the top camera view, grippers open."""
    arms = arms or ("left", "right")
    targets = {arm: PARK[arm] for arm in arms}
    grippers = {f"{arm}_gripper": OPEN for arm in arms}
    robot.move(**targets, **grippers, duration=2.0)


def quat_z(angle_rad):
    """Rotation by ``angle_rad`` about W +z."""
    return (math.cos(angle_rad / 2), 0.0, 0.0, math.sin(angle_rad / 2))


def gap_m(arm):
    """Measured distance between the finger pads of one gripper."""
    return robot.state().arm(arm).gripper_width_m


def grasp_quats(axis_yaw, tilt_rad=0.0, toward=(1.0, 0.0)):
    """Both finger orientations for a pinch across a horizontal axis at ``axis_yaw``.

    The fingers close perpendicular to the object axis.  ``tilt_rad`` leans the
    approach away from vertical along the object axis, in the direction of
    ``toward`` (an xy vector); far objects are only reachable that way.
    """
    a = np.array([math.cos(axis_yaw), math.sin(axis_yaw), 0.0])
    if a[:2] @ np.asarray(toward) < 0:
        a = -a
    approach = np.array([0.0, 0.0, -math.cos(tilt_rad)]) + math.sin(tilt_rad) * a
    closing = np.array([-a[1], a[0], 0.0])
    return [quat_from_axes(approach, closing), quat_from_axes(approach, -closing)]


def approach_along(arm, position, quats, back_m=0.06, gripper=None, duration_s=2.5):
    """Go to ``back_m`` behind ``position`` along the approach axis, then onto it.

    Each orientation is tried for both waypoints in one call, so an orientation
    that fails at the end point moves nothing.  Returns the orientation used.
    """
    last = None
    for q in quats:
        behind = np.asarray(position) - back_m * quat_to_matrix(q)[:, 2]
        try:
            robot.move_waypoints(
                [
                    {
                        arm: Pose(tuple(behind), q),
                        f"{arm}_gripper": gripper,
                        "duration": duration_s,
                    },
                    {arm: Pose(tuple(position), q), "duration": 1.0},
                ]
            )
            return q
        except UnreachableError as e:
            last = e
    raise last
