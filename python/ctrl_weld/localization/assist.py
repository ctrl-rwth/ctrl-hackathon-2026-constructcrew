"""Operator-assisted prior: one clicked corner crossing fixes the bar indexing.

The cage is a periodic grid, so the survey alone can confuse it with the same
grid shifted by one bar pitch (``global_pose`` module docstring). The operator
clicks one known crossing in the fused cloud (RViz *Publish Point*): the prior
is moved so that crossing lies under the click, the shift search shrinks to
less than half a pitch and the yaw candidates turn about the click. The fit
still sets the exact pose from all points.

Units: m. Frames: world (robot base), cage.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.grid import grid_indices
from ctrl_weld.cage.model import Cage
from ctrl_weld.geometry import transform_points


def assist_corner(
    cage: Cage, T_world_cage: NDArray, base_xy: Sequence[float] = (0.0, 0.0)
) -> tuple[int, NDArray[np.float64]]:
    """Top-layer corner crossing nearest to ``base_xy`` (world) at the prior pose.

    Returns its id and its point in the cage frame.
    """
    g = grid_indices(cage)
    pts = {c.id: np.asarray(c.point, float) for c in cage.crossings}
    corners = [
        k
        for k, v in g.items()
        if v.layer == "top" and v.i in (0, v.ni - 1) and v.j in (0, v.nj - 1)
    ]
    if not corners:
        raise ValueError("cage has no top-layer grid corners")
    W = transform_points(T_world_cage, np.array([pts[k] for k in corners]))
    d = np.linalg.norm(W[:, :2] - np.asarray(base_xy, float)[:2], axis=1)
    k = corners[int(np.argmin(d))]
    return k, pts[k]


def prior_from_click(
    T_world_cage: NDArray, corner_cage: Sequence[float], click_world: Sequence[float]
) -> NDArray[np.float64]:
    """Prior moved in-plane so ``corner_cage`` lies under ``click_world``.

    Yaw and height stay (the bar directions give the yaw; the top height is
    measured from the cloud).
    """
    T = np.asarray(T_world_cage, float).copy()
    c = transform_points(T, np.asarray(corner_cage, float)[None])[0]
    T[:2, 3] += np.asarray(click_world, float)[:2] - c[:2]
    return T


__all__ = ["assist_corner", "prior_from_click"]
