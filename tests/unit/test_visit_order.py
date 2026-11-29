import numpy as np
from ctrl_weld.localization.visit import HoverTarget, grid_order


def _t(k, x, y):
    T = np.eye(4)
    T[:3, 3] = [x, y, 0.0]
    return HoverTarget(k, T, T)


def test_grid_order_serpentine_columns_from_nearest_corner():
    ts, grid = [], {}
    for i in range(3):
        for j in range(2):
            k = 10 * i + j
            ts.append(_t(k, 0.1 * i, 0.1 * j))
            grid[k] = (i, j)
    ids = [t.model_id for t in grid_order(ts, grid, (0.3, 0.0, 0.0))]
    assert ids == [20, 21, 11, 10, 0, 1]
    rows = [t.model_id for t in grid_order(ts, grid, (0.0, 0.0, 0.0), by="row")]
    assert rows == [0, 10, 20, 21, 11, 1]
