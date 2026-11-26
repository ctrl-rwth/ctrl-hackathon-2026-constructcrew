import numpy as np
import pytest
from ctrl_weld.geometry import any_perpendicular, unit
from ctrl_weld.perception.bars import fit_bars, fit_cylinder, snap_radius


def half_cylinder(
    p0: np.ndarray,
    p1: np.ndarray,
    r: float,
    view: np.ndarray,
    rng: np.random.Generator,
    n: int,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Points on the camera-facing half of a cylinder, noise along the view."""
    d = unit(p1 - p0)
    u = any_perpendicular(d)
    w = np.cross(d, u)
    t = rng.uniform(0, 1, n)
    a = rng.uniform(0, 2 * np.pi, n)
    radial = np.outer(np.cos(a), u) + np.outer(np.sin(a), w)
    keep = radial @ view > 0.15
    pts = p0 + np.outer(t, p1 - p0) + r * radial
    pts, m = pts[keep], int(keep.sum())
    pts = pts + np.outer(rng.normal(0, sigma, m), view)
    return pts, np.tile(view, (m, 1))


def test_snap_radius() -> None:
    assert snap_radius(0.0047, (0.008, 0.010, 0.012)) == pytest.approx(0.005)
    assert snap_radius(0.0071, (0.008, 0.016)) == pytest.approx(0.008)


@pytest.mark.parametrize("use_views", [False, True])
def test_fit_cylinder_on_noisy_half_cylinder(use_views: bool) -> None:
    rng = np.random.default_rng(0)
    p0, p1, r = np.array([0.0, 0.0, 0.1]), np.array([0.3, 0.02, 0.1]), 0.006
    view = unit(np.array([0.0, -0.3, 1.0]))
    pts, views = half_cylinder(p0, p1, r, view, rng, 6000, 0.0004)
    c0 = p0 + np.array([0.0, 0.002, 0.002])
    d0 = unit(p1 - p0 + np.array([0.0, 0.01, 0.0]))
    c, d, rf, rms = fit_cylinder(
        pts, c0, d0, 0.008, view_dirs=views if use_views else None
    )
    assert abs(d @ unit(p1 - p0)) > np.cos(np.radians(0.5))
    off = np.linalg.norm(np.cross(c - p0, unit(p1 - p0)))
    assert off < 0.0008
    assert rf == pytest.approx(r, abs=0.0008)
    assert rms < 0.001


def test_fit_bars_two_crossing_bars() -> None:
    rng = np.random.default_rng(1)
    view = np.array([0.0, 0.0, 1.0])
    a, va = half_cylinder(
        np.array([0.0, -0.2, 0.008]),
        np.array([0.0, 0.2, 0.008]),
        0.008,
        view,
        rng,
        30000,
        0.0003,
    )
    b, vb = half_cylinder(
        np.array([-0.2, 0.0, 0.02]),
        np.array([0.2, 0.0, 0.02]),
        0.004,
        view,
        rng,
        20000,
        0.0003,
    )
    # Drop the parts of a hidden under b (a crude occlusion).
    hidden = (np.abs(a[:, 0]) < 0.004) & (a[:, 2] < 0.024)
    pts = np.vstack([a[~hidden], b])
    views = np.vstack([va[~hidden], vb])
    fit = fit_bars(pts, views)
    bars = sorted(fit.as_bars(), key=lambda bar: -bar.radius)
    assert len(bars) == 2
    assert bars[0].radius == pytest.approx(0.008)
    assert bars[1].radius == pytest.approx(0.004)
    assert abs(unit(bars[0].points[-1] - bars[0].points[0])[1]) > 0.999
    assert abs(unit(bars[1].points[-1] - bars[1].points[0])[0]) > 0.999
    assert bars[0].length == pytest.approx(0.4, abs=0.02)
    assert np.allclose(bars[1].points[:, 2], 0.02, atol=0.0008)
    assert all(fb.residual < 0.001 for fb in fit.bars)
