import numpy as np
from ctrl_weld.geometry import transform_points
from ctrl_weld.localization.assist import assist_corner, prior_from_click
from loc_fixtures import grid_cage


def _T(x, y, yaw):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = (x, y)
    return T


def test_assist_corner_is_the_top_corner_nearest_the_robot():
    cage = grid_cage(6, 5)
    T = _T(1.0, 0.3, 0.0)
    cid, pc = assist_corner(cage, T)
    w = transform_points(T, pc[None])[0]
    corners = [
        transform_points(T, np.asarray(c.point)[None])[0]
        for c in cage.crossings
        if c.id in (0, 5, 24, 29)
    ]
    assert cid in (0, 5, 24, 29)
    assert np.linalg.norm(w[:2]) == min(np.linalg.norm(c[:2]) for c in corners)


def test_prior_from_click_puts_the_corner_under_the_click():
    cage = grid_cage(6, 5)
    T = _T(1.0, 0.3, 0.2)
    _, pc = assist_corner(cage, T)
    Tn = prior_from_click(T, pc, [0.5, -0.1, 9.0])
    w = transform_points(Tn, pc[None])[0]
    assert np.allclose(w[:2], [0.5, -0.1]) and np.isclose(Tn[2, 3], T[2, 3])
    assert np.allclose(Tn[:3, :3], T[:3, :3])
