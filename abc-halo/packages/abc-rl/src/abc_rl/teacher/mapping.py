"""Image-to-workspace maps fitted from gripper sightings, as the teacher's cells compute them.

The cells a teacher writes fit these maps inside the sandbox from the stated
pixel readings and the logged tool positions; the teacher runs the same
arithmetic here to know what the cell will do (and to write the numbers into
its plan). Units of the readings do not matter: pixels or a 0-1000 grid.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def fit_jacobian(
    positions: Sequence[Sequence[float]], readings: Sequence[Sequence[float]]
) -> np.ndarray:
    """2x3 image change per metre of tool motion, from differences to the last sighting."""
    x = np.asarray(positions, dtype=float)
    u = np.asarray(readings, dtype=float)
    if len(x) < 4:
        raise ValueError(f"Expected at least 4 sightings for a 3D map, got {len(x)}")
    dx, du = x[:-1] - x[-1], u[:-1] - u[-1]
    return np.linalg.lstsq(dx, du, rcond=None)[0].T


def fit_affine(
    positions: Sequence[Sequence[float]], readings: Sequence[Sequence[float]]
) -> np.ndarray:
    """2x4 affine map [x, y, z, 1] -> image, least squares over every sighting."""
    x = np.asarray(positions, dtype=float)
    u = np.asarray(readings, dtype=float)
    a = np.c_[x, np.ones(len(x))]
    return np.linalg.lstsq(a, u, rcond=None)[0].T


def xy_under(
    jac: np.ndarray,
    ref_position: Sequence[float],
    ref_reading: Sequence[float],
    target_reading: Sequence[float],
    target_z_m: float,
) -> np.ndarray:
    """Workspace xy of a point at height ``target_z_m`` seen at ``target_reading``.

    Linearised about a sighting of the gripper (``ref_position`` seen at
    ``ref_reading``): the height column removes the parallax between the gripper's
    height and the point's.
    """
    ref_position = np.asarray(ref_position, dtype=float)
    d = (
        np.asarray(target_reading, dtype=float)
        - np.asarray(ref_reading, dtype=float)
        - jac[:, 2] * (target_z_m - ref_position[2])
    )
    return ref_position[:2] + np.linalg.solve(jac[:, :2], d)
