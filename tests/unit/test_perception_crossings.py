import numpy as np
from ctrl_weld.cage.model import Bar, CrossingState
from ctrl_weld.perception.crossings import (
    CrossingParams,
    corner_prior,
    detect_crossings,
    refine_contact,
)

R = 0.005
DENSITY = 0.45e6  # fused points per m^2 (1.5 mm voxels)


def bars() -> list[Bar]:
    return [
        Bar(0, [[-0.06, 0, R], [0.06, 0, R]], R),  # a: along x, lower
        Bar(1, [[0, -0.06, 3 * R], [0, 0.06, 3 * R]], R),  # b: along y, on top
    ]


def surface(rng: np.random.Generator, bar: Bar, others: list[Bar]) -> np.ndarray:
    """Upper half of a bar's surface, minus points hidden inside other bars."""
    p0, p1 = bar.points
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    u = np.cross(d, [0, 0, 1.0])
    n = int(DENSITY * np.pi * bar.radius * np.linalg.norm(p1 - p0))
    t, a = rng.uniform(0, 1, n), rng.uniform(0, np.pi, n)
    pts = (
        p0
        + np.outer(t, p1 - p0)
        + bar.radius * (np.outer(np.cos(a), u) + np.outer(np.sin(a), [0, 0, 1.0]))
    )
    for o in others:
        q0, q1 = o.points
        e = (q1 - q0) / np.linalg.norm(q1 - q0)
        rel = pts - q0
        dist = np.linalg.norm(rel - np.outer(rel @ e, e), axis=1)
        pts = pts[dist > o.radius + 0.0003]
    # Hidden from a camera above: under bar b.
    return pts


def cloud(kind: str, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b = bars()
    pts = [surface(rng, a, [b]), surface(rng, b, [a])]
    pts[0] = pts[0][~((np.abs(pts[0][:, 0]) < R) & (pts[0][:, 2] < 2 * R))]
    if kind == "tied":
        # Twisted pigtail straight up from the top of bar b, plus loop arcs.
        s = np.linspace(0, 0.02, 60)
        tail = np.column_stack([0.003 + 0.1 * s, 0.003 + 0.0 * s, 4 * R + 0.001 + s])
        ang = np.linspace(0, np.pi, 30)
        loop = np.column_stack(
            [
                (R + 0.0015) * np.cos(ang),
                np.full(30, 0.008),
                R + (R + 0.0015) * np.sin(ang),
            ]
        )
        pts += [tail, loop]
    if kind == "welded":
        p = CrossingParams()
        radii = p.bead_radii(R, R)
        n = 4000
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        e = v * radii + [0, 0, 2 * R + p.bead_center_rb * R]
        e = e[v[:, 2] > 0]
        # keep only bead surface outside both bars, thinned to the density
        for bar in (a, b):
            q0, q1 = bar.points
            dvec = (q1 - q0) / np.linalg.norm(q1 - q0)
            rel = e - q0
            dist = np.linalg.norm(rel - np.outer(rel @ dvec, dvec), axis=1)
            e = e[dist > R + 0.0005]
        # remove bar a top points now covered by the bead
        top = pts[0]
        k = np.linalg.norm((top - [0, 0, 2 * R + p.bead_center_rb * R]) / radii, axis=1)
        pts[0] = top[k > 1.0]
        pts.append(e[: int(0.5 * len(e))])
    out = np.vstack(pts)
    return out + rng.normal(0, 0.0002, out.shape)


def run(kind: str, view: tuple[float, float, float] = (0, 0, 1.0)):
    pts = cloud(kind)
    views = np.tile(np.asarray(view, float), (len(pts), 1))
    ranges = np.full(len(pts), 0.3)
    (dc,) = detect_crossings(bars(), pts, views, ranges=ranges)
    return dc


def test_open_crossing_geometry() -> None:
    dc = run("open")
    c = dc.crossing
    assert c.state is CrossingState.OPEN
    assert np.allclose(c.point, [0, 0, 2 * R], atol=1e-6)
    assert np.allclose(c.normal, [0, 0, 1], atol=1e-6)
    assert c.bar_ids == (0, 1)
    assert dc.confidence > 0.5 and not dc.needs_review


def test_tied_crossing() -> None:
    dc = run("tied")
    assert dc.state is CrossingState.TIED
    assert dc.features is not None and dc.features.n_high >= 6


def test_welded_crossing() -> None:
    dc = run("welded")
    assert dc.features is not None
    assert dc.features.bead_hits >= 8 and dc.features.bead_score > 0.3
    assert dc.state is CrossingState.WELDED


def test_normal_follows_the_cameras() -> None:
    dc = run("open", view=(0, 0, -1.0))
    assert np.allclose(dc.crossing.normal, [0, 0, -1], atol=1e-6)
    assert dc.crossing.bar_ids == (1, 0)  # normal points from a to b


def test_refine_contact_on_a_bend() -> None:
    """A stirrup bend wrapped around a corner bar: contact at the 45 deg diagonal."""
    ra, rb = 0.008, 0.004
    rho = ra + rb
    corner = Bar(0, [[-0.1, 0, 0], [0.1, 0, 0]], ra)
    ang = np.linspace(0, np.pi / 2, 25)
    arc = np.column_stack([np.zeros(25), rho * np.cos(ang), rho * np.sin(ang)])
    pts = np.vstack([[[0, rho, -0.1]], arc, [[0, -0.1, rho]]])
    stirrup = Bar(1, pts, rb)
    diag = np.array([0, 1, 1]) / np.sqrt(2)
    for rough in ([0, 0.011, 0.002], [0, 0.002, 0.011]):  # anywhere on the bend
        ref = refine_contact(np.array(rough, float), corner, stirrup, CrossingParams())
        assert ref is not None
        pt, n = ref
        assert np.degrees(np.arccos(np.clip(n @ diag, -1, 1))) < 3.0
        assert np.linalg.norm(pt - ra * diag) < 0.0005
        # the same from the other side: normal flips
        _, n2 = refine_contact(
            np.array(rough, float), stirrup, corner, CrossingParams()
        )
        assert np.allclose(n2, -n)


def test_corner_prior_turns_normal_towards_free_end() -> None:
    ra, rb = 0.008, 0.004
    corner = Bar(0, [[-0.1, 0, 0], [0.1, 0, 0]], ra)
    # vertical stirrup leg beside the corner bar (+y side), ending 6 mm below it
    leg = Bar(1, [[0, ra + rb, 0.2], [0, ra + rb, -0.006]], rb)
    p = CrossingParams()
    pt, n = corner_prior(np.array([0, ra, 0.0]), np.array([0, 1.0, 0]), corner, leg, p)
    diag = np.array([0, 1, -1]) / np.sqrt(2)
    assert np.allclose(n, diag)
    assert np.allclose(pt, ra * diag)
    # a leg that continues far past the bar is an ordinary crossing
    long_leg = Bar(1, [[0, ra + rb, 0.2], [0, ra + rb, -0.2]], rb)
    assert (
        corner_prior(np.array([0, ra, 0.0]), np.array([0, 1.0, 0]), corner, long_leg, p)
        is None
    )


def test_thinner_bar_side_is_the_torch_side() -> None:
    """Seen from below (inside a cage), the thin outer bar is still the torch side."""
    thick = Bar(0, [[-0.06, 0, 0.008], [0.06, 0, 0.008]], 0.008)
    thin = Bar(1, [[0, -0.06, 0.02], [0, 0.06, 0.02]], 0.004)
    rng = np.random.default_rng(0)
    pts = np.vstack([surface(rng, thick, [thin]), surface(rng, thin, [thick])])
    pts[:, 2] = 0.028 - pts[:, 2]  # mirror: thin bar now below, cameras above
    thick_m = Bar(0, [[-0.06, 0, 0.02], [0.06, 0, 0.02]], 0.008)
    thin_m = Bar(1, [[0, -0.06, 0.008], [0, 0.06, 0.008]], 0.004)
    views = np.tile([0, 0, 1.0], (len(pts), 1))
    (dc,) = detect_crossings([thick_m, thin_m], pts, views)
    assert dc.back_side and dc.needs_review
    assert np.allclose(dc.crossing.normal, [0, 0, -1], atol=1e-6)
    assert dc.crossing.bar_ids == (0, 1)
    (dv,) = detect_crossings(
        [thick_m, thin_m], pts, views, CrossingParams(torch_side="view")
    )
    assert not dv.back_side and np.allclose(dv.crossing.normal, [0, 0, 1], atol=1e-6)
