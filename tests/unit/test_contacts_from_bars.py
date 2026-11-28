"""Crossings inferred from bar centrelines (no markers)."""

import numpy as np
from ctrl_weld.cage.contacts_from_bars import find_crossing_points

R = 0.006  # 12 mm bars [m]


def test_two_crossing_bars_give_one_point() -> None:
    a = np.array([[0.0, 0.0, R], [1.0, 0.0, R]])
    b = np.array([[0.5, -0.5, 3 * R], [0.5, 0.5, 3 * R]])  # on top of a
    pts = find_crossing_points([a, b], [R, R])
    np.testing.assert_allclose(pts, [[0.5, 0.0, 2 * R]], atol=1e-9)


def test_gap_and_parallel_bars_are_not_crossings() -> None:
    a = np.array([[0.0, 0.0, R], [1.0, 0.0, R]])
    far = np.array([[0.5, -0.5, 3 * R + 0.01], [0.5, 0.5, 3 * R + 0.01]])  # 10 mm gap
    lap = np.array([[0.2, 2 * R, R], [0.8, 2 * R, R]])  # touching, parallel
    assert len(find_crossing_points([a, far], [R, R], tol=0.005)) == 0
    assert len(find_crossing_points([a, lap], [R, R])) == 0


def test_c_bar_crosses_a_bar_twice() -> None:
    # C bar in the xz plane: bottom leg at z = R, top leg at z = 0.3 - R.
    c = np.array([[0, 0, R], [1.0, 0, R], [1.0, 0, 0.3 - R], [0, 0, 0.3 - R]])
    # Transverse C bar nested inside it at x = 0.5 (touching both legs).
    t = np.array(
        [
            [0.5, -0.3, 3 * R],
            [0.5, 0.3, 3 * R],
            [0.5, 0.3, 0.3 - 3 * R],
            [0.5, -0.3, 0.3 - 3 * R],
        ]
    )
    pts = find_crossing_points([c, t], [R, R])
    np.testing.assert_allclose(
        pts, [[0.5, 0.0, 2 * R], [0.5, 0.0, 0.3 - 2 * R]], atol=1e-9
    )


def test_hook_lap_is_one_crossing() -> None:
    # Closed stirrup whose two end legs overlap side by side (x = 0 and x = 2R)
    # under a cross bar that touches both legs: one physical crossing.
    loop = np.array(
        [
            [0.0, -0.4, R],
            [0.0, 0.4, R],
            [0.5, 0.4, R],
            [0.5, -0.45, R],
            [2 * R, -0.45, R],
            [2 * R, 0.3, R],
        ]
    )
    cross = np.array([[-0.2, 0.0, 3 * R], [0.8, 0.0, 3 * R]])
    pts = find_crossing_points([loop, cross], [R, R])
    assert len(pts) == 2  # the lap at x ~ 0 and the leg at x = 0.5
    assert np.sum(pts[:, 0] < 0.1) == 1


def test_order_is_stable() -> None:
    rng = np.random.default_rng(0)
    xs = [np.array([[x, -1.0, R], [x, 1.0, R]]) for x in (0.1, 0.2, 0.3)]
    ys = [np.array([[-1.0, y, 3 * R], [1.0, y, 3 * R]]) for y in (0.1, 0.2)]
    bars = xs + ys
    ref = find_crossing_points(bars, [R] * 5)
    perm = rng.permutation(5)
    got = find_crossing_points([bars[k] for k in perm], [R] * 5)
    np.testing.assert_allclose(got, ref, atol=1e-12)
    assert len(ref) == 6
