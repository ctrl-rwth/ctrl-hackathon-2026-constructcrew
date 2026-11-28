"""Small synthetic grid cages for the localization tests."""

from __future__ import annotations

import numpy as np
from ctrl_weld.cage.model import Bar, Cage, Crossing

R = 0.006  # bar radius [m]
PITCH = 0.1  # m


def grid_cage(nx: int = 6, ny: int = 5, T=None) -> Cage:
    """Flat two-layer grid: bars along x (bottom), bars along y on top."""
    lx, ly = (nx - 1) * PITCH, (ny - 1) * PITCH
    bars, crossings = [], []
    for j in range(ny):
        y = j * PITCH - ly / 2
        bars.append(Bar(j, [[-lx / 2 - 0.05, y, R], [lx / 2 + 0.05, y, R]], R))
    for i in range(nx):
        x = i * PITCH - lx / 2
        bars.append(
            Bar(ny + i, [[x, -ly / 2 - 0.05, 3 * R], [x, ly / 2 + 0.05, 3 * R]], R)
        )
    k = 0
    for j in range(ny):
        for i in range(nx):
            p = [i * PITCH - lx / 2, j * PITCH - ly / 2, 2 * R]
            crossings.append(
                Crossing(k, (j, ny + i), p, [1, 0, 0], [0, 1, 0], [0, 0, 1])
            )
            k += 1
    return Cage(bars, crossings, T_world_cage=np.eye(4) if T is None else T)
