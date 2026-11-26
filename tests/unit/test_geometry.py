import numpy as np
import pytest
from ctrl_weld import geometry as g


def _brute_force_distance(p0, p1, q0, q1, n: int = 401) -> float:
    s = np.linspace(0, 1, n)[:, None]
    P = p0 + s * (p1 - p0)
    Q = q0 + s * (q1 - q0)
    return float(np.min(np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)))


def test_unit_and_zero_vector() -> None:
    assert np.allclose(g.unit([0, 3, 4]), [0, 0.6, 0.8])
    with pytest.raises(ValueError):
        g.unit([0, 0, 0])


@pytest.mark.parametrize("n", [[0, 0, 1], [1, 0, 0], [1, 2, 3], [-0.3, 0.1, -5]])
def test_orthonormal_basis(n) -> None:
    u, v, w = g.orthonormal_basis(n)
    M = np.stack([u, v, w], axis=1)
    assert np.allclose(M.T @ M, np.eye(3))
    assert np.linalg.det(M) == pytest.approx(1.0)
    assert np.allclose(w, g.unit(n))
    assert abs(g.any_perpendicular(n) @ g.unit(n)) < 1e-12


def test_rotation_about_axis() -> None:
    R = g.rotation_about_axis([0, 0, 2], np.pi / 2)
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(R @ R.T, np.eye(3))


def test_rpy_matches_urdf_convention() -> None:
    assert np.allclose(g.rpy_to_matrix([0, 0, np.pi / 2]) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(g.rpy_to_matrix([np.pi / 2, 0, 0]) @ [0, 1, 0], [0, 0, 1])
    assert np.allclose(g.rpy_to_matrix([0, np.pi / 2, 0]) @ [0, 0, 1], [1, 0, 0])
    rpy = np.array([0.3, -0.7, 2.1])
    Rx = g.rotation_about_axis([1, 0, 0], rpy[0])
    Ry = g.rotation_about_axis([0, 1, 0], rpy[1])
    Rz = g.rotation_about_axis([0, 0, 1], rpy[2])
    R = g.rpy_to_matrix(rpy)
    assert np.allclose(R, Rz @ Ry @ Rx)
    assert np.allclose(g.matrix_to_rpy(R), rpy)


def test_transform_roundtrip() -> None:
    T = g.transform_from_xyz_rpy([0.5, -0.2, 0.1], [0.1, 0.2, 1.3])
    pts = np.random.default_rng(0).normal(size=(10, 3))
    out = g.transform_points(T, pts)
    back = g.transform_points(g.invert_transform(T), out)
    assert np.allclose(back, pts)
    assert np.allclose(g.transform_points(T, pts[0]), out[0])
    assert np.allclose(g.transform_vectors(T, [1, 0, 0]), T[:3, 0])
    assert np.allclose(T @ g.invert_transform(T), np.eye(4))


def test_skew_segments() -> None:
    r = g.closest_points_segments([-1, 0, 0], [1, 0, 0], [0, -1, 1], [0, 1, 1])
    assert r.s == pytest.approx(0.5) and r.t == pytest.approx(0.5)
    assert np.allclose(r.p, [0, 0, 0]) and np.allclose(r.q, [0, 0, 1])
    assert r.distance == pytest.approx(1.0)


def test_clamped_endpoint() -> None:
    r = g.closest_points_segments([0, 0, 0], [1, 0, 0], [2, -1, 0], [2, 1, 0])
    assert r.s == pytest.approx(1.0) and r.t == pytest.approx(0.5)
    assert r.distance == pytest.approx(1.0)


def test_parallel_overlap_takes_middle() -> None:
    r = g.closest_points_segments([0, 0, 0], [2, 0, 0], [1, 1, 0], [3, 1, 0])
    assert r.distance == pytest.approx(1.0)
    assert r.p[0] == pytest.approx(1.5) and r.q[0] == pytest.approx(1.5)
    # antiparallel
    r = g.closest_points_segments([0, 0, 0], [2, 0, 0], [3, 1, 0], [1, 1, 0])
    assert r.p[0] == pytest.approx(1.5) and r.t == pytest.approx(0.75)


def test_parallel_disjoint() -> None:
    r = g.closest_points_segments([0, 0, 0], [1, 0, 0], [3, 1, 0], [4, 1, 0])
    assert np.allclose(r.p, [1, 0, 0]) and np.allclose(r.q, [3, 1, 0])
    assert r.distance == pytest.approx(np.sqrt(5))


def test_collinear_and_degenerate() -> None:
    r = g.closest_points_segments([0, 0, 0], [1, 0, 0], [0.5, 0, 0], [2, 0, 0])
    assert r.distance == pytest.approx(0.0)
    r = g.closest_points_segments([0, 0, 0], [0, 0, 0], [1, 1, 0], [1, 1, 0])
    assert r.distance == pytest.approx(np.sqrt(2))
    r = g.closest_points_segments([0.5, 1, 0], [0.5, 1, 0], [0, 0, 0], [1, 0, 0])
    assert r.t == pytest.approx(0.5) and r.distance == pytest.approx(1.0)
    r = g.closest_points_segments([0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 1, 0])
    assert r.s == pytest.approx(0.5) and r.distance == pytest.approx(1.0)


def test_random_segments_match_brute_force() -> None:
    rng = np.random.default_rng(42)
    for _ in range(200):
        p0, p1, q0, q1 = rng.normal(size=(4, 3))
        r = g.closest_points_segments(p0, p1, q0, q1)
        assert r.distance <= _brute_force_distance(p0, p1, q0, q1) + 1e-9
        assert r.distance == pytest.approx(
            _brute_force_distance(p0, p1, q0, q1), abs=2e-2
        )
        assert np.allclose(r.p, p0 + r.s * (p1 - p0))
        assert np.allclose(r.q, q0 + r.t * (q1 - q0))
        assert 0 <= r.s <= 1 and 0 <= r.t <= 1


def test_closest_point_on_segment() -> None:
    t, c = g.closest_point_on_segment([0.3, 2, 0], [0, 0, 0], [1, 0, 0])
    assert t == pytest.approx(0.3) and np.allclose(c, [0.3, 0, 0])
    t, c = g.closest_point_on_segment([5, 0, 0], [1, 1, 1], [1, 1, 1])
    assert t == 0.0 and np.allclose(c, [1, 1, 1])


def test_polyline_helpers() -> None:
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=float)
    segs = list(g.polyline_segments(pts))
    assert len(segs) == 2 and segs[1][0] == 1
    assert g.polyline_length(pts) == pytest.approx(2.0)
    i, t, c, d = g.polyline_closest_point(pts, [1.5, 0.5, 0])
    assert np.allclose(c, [1, 0.5, 0])
    assert i == 1 and t == pytest.approx(0.5) and d == pytest.approx(0.5)
    assert np.allclose(g.tangent_at(pts, [0.5, -0.1, 0]), [1, 0, 0])
    # at the joint the tangent is the average of both segment directions
    assert np.allclose(g.polyline_tangent(pts, 0, 1.0), g.unit([1, 1, 0]))
    assert np.allclose(g.polyline_tangent(pts, 0, 0.0), [1, 0, 0])  # open end


def test_closed_polyline_tangent_wraps() -> None:
    sq = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]], float)
    assert g.is_closed(sq) and not g.is_closed(sq[:-1])
    assert np.allclose(g.polyline_tangent(sq, 0, 0.0), g.unit([1, -1, 0]))
    assert np.allclose(g.polyline_tangent(sq, 3, 1.0), g.unit([1, -1, 0]))


def test_aabb() -> None:
    box = g.aabb([[0, 1, 2], [3, -1, 0]], pad=0.5)
    assert np.allclose(box, [[-0.5, -1.5, -0.5], [3.5, 1.5, 2.5]])


def test_points_to_polyline_matches_scalar() -> None:
    rng = np.random.default_rng(1)
    pl = rng.normal(size=(6, 3))
    q = rng.normal(size=(50, 3))
    feet, dist, seg = g.points_to_polyline(q, pl)
    for k in range(len(q)):
        _, _, c, d = g.polyline_closest_point(pl, q[k])
        assert d == pytest.approx(dist[k])
        assert np.allclose(c, feet[k])
    assert seg.shape == (50,)
    # degenerate segment (repeated point) is handled
    feet, dist, _ = g.points_to_polyline([[0, 1, 0]], [[0, 0, 0], [0, 0, 0], [1, 0, 0]])
    assert dist[0] == pytest.approx(1.0)
