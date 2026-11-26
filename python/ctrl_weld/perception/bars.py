"""Fit rebars (cylinders, bent polylines) to a fused world-frame point cloud.

Algorithm (all lengths in metres, world frame):

1. **Local structure.** Voxel-average the cloud to a coarse grid
   (``coarse_voxel``) and run a PCA over each coarse point's neighbourhood
   (``pca_radius``): the principal direction ``e1`` and the linearity
   ``(l1 - l2) / l1``. Points on a bar are linear along the bar axis; points at
   crossings are planar and do not vote.
2. **Dominant directions.** Greedy mode seeking on the (sign-free) sphere of
   ``e1`` of linear points: the direction with the most neighbours within
   ``dir_angle_deg``, refined, removed, repeated while it holds at least
   ``dir_min_frac`` of the linear points. A mostly orthogonal cage gives 2-3.
3. **Candidates per direction.** Points whose ``e1`` is within
   ``dir_assign_deg`` of the direction are projected onto the plane
   orthogonal to it; parallel bars become small blobs (arcs) there, found as
   connected components of an occupancy grid (``cluster_cell``).
4. **Cylinder fit.** Per candidate: fine points near the candidate line, 2D
   circle fit for the initial axis, then robust least squares on axis and
   radius (soft-L1), the radius snapped to the nearest of ``nominal_diameters``
   and the axis refitted with the radius fixed.
5. **Segments.** Inliers (``|d - r| < inlier_dist``) are ordered along the axis
   and split at gaps > ``max_gap``; short or sparse runs are rejected, each
   run is refitted on its own inliers.
6. **Leftovers.** Sequential 1-point RANSAC on still unexplained linear points
   (hypothesis = point + its ``e1``) catches bars off the dominant directions.
7. **Clean-up and bends.** Collinear overlapping segments are merged. Two
   segments with the same radius whose lines meet near their ends at an angle
   are joined into one bent bar: a circular bend tangent to both legs,
   concentric with a perpendicular bar nested in the corner if there is one
   (stirrup around a corner bar), else of radius ``default_bend_factor * r``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from ctrl_weld.cage.model import Bar
from ctrl_weld.geometry import any_perpendicular, unit
from ctrl_weld.perception.fusion import voxel_keys

Vec3 = NDArray[np.float64]


@dataclass
class BarParams:
    coarse_voxel: float = 0.004  # coarse grid for local PCA [m]
    pca_radius: float = 0.02  # neighbourhood radius for local PCA [m]
    pca_max_nn: int = 48  # max neighbours for local PCA [-]
    linear_min: float = 0.75  # linearity for direction voting [-]
    assign_linear_min: float = 0.5  # linearity for candidate points [-]
    dir_angle_deg: float = 8.0  # mode-seeking cone for dominant directions [deg]
    dir_assign_deg: float = 20.0  # point e1 vs direction for candidates [deg]
    reject_angle_deg: float = (
        45.0  # fit ignores linear points whose e1 is off by more [deg]
    )
    dir_min_frac: float = 0.02  # dominant direction: min share of linear points [-]
    max_dirs: int = 8  # max dominant directions [-]
    cluster_cell: float = 0.002  # 2D occupancy cell for parallel-bar blobs [m]
    min_cluster_pts: int = 12  # coarse points per candidate [-]
    nominal_diameters: tuple[float, ...] = (0.008, 0.010, 0.012, 0.016)  # [m]
    snap_radius: bool = True  # snap fitted radii to nominal_diameters / 2
    radius_tol: float = 0.0025  # max |r_fit - r_nominal| to accept a bar [m]
    gather_margin: float = 0.004  # fine points within r_max + this of a line [m]
    inlier_dist: float = 0.0025  # |dist to axis - r| for inliers [m]
    max_gap: float = 0.06  # split a line at inlier gaps longer than this [m]
    min_length: float = 0.04  # reject shorter segments [m]
    min_inliers: int = 60  # reject segments with fewer fine inliers [-]
    min_inlier_density: float = 400.0  # fine inliers per metre of segment [1/m]
    coverage_bin: float = 0.01  # bin length for the coverage test [m]
    min_coverage: float = 0.5  # share of bins along a segment holding inliers [-]
    min_coherence: float = 0.5  # share of linear inliers running along the bar [-]
    body_angle_deg: float = (
        25.0  # radius choice uses linear points within this of the axis [deg]
    )
    fit_max_points: int = 1500  # subsample for least squares [-]
    init_max_points: int = 400  # subsample for the radius hypotheses [-]
    min_lateral_extent: float = 0.75  # inliers must span this share of 2r across [-]
    explain_margin: float = 0.004  # coarse point explained if within r + this [m]
    ransac_hypotheses: int = 200  # 1-point RANSAC hypotheses per round [-]
    ransac_rounds: int = 30  # max RANSAC rounds [-]
    merge_angle_deg: float = 5.0  # collinear merge: max angle [deg]
    merge_dist: float = 0.004  # collinear merge: max axis offset [m]
    link_dist: float = 0.04  # bend: leg end to corner vertex [m]
    link_min_angle_deg: float = 30.0  # bend: min angle between legs [deg]
    link_max_offset: float = 0.004  # bend: max distance between leg lines [m]
    default_bend_factor: float = 3.0  # bend radius / bar radius without a nested bar
    bend_chords: int = 12  # polyline chords per bend [-]
    seed: int = 0  # RANSAC seed

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> BarParams:
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise KeyError(f"unknown bar params: {sorted(unknown)}")
        if "nominal_diameters" in d:
            d["nominal_diameters"] = tuple(float(x) for x in d["nominal_diameters"])
        return cls(**d)


@dataclass
class Segment:
    """A straight fitted cylinder piece: axis ``p0 -> p1`` [m], radius [m]."""

    p0: Vec3
    p1: Vec3
    radius: float
    radius_fit: float  # before snapping
    inliers: NDArray[np.int64]  # indices into the fused cloud
    residual: float  # RMS of |dist - r| over inliers [m]
    direction_id: int  # dominant direction index, -1 = RANSAC

    @property
    def direction(self) -> Vec3:
        return unit(self.p1 - self.p0)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0))


@dataclass
class FittedBar:
    """A fitted bar (straight or bent) with its fit statistics."""

    bar: Bar
    inliers: NDArray[np.int64]
    residual: float  # RMS of |dist - r| over inliers [m]
    radius_fit: float  # mean unsnapped radius [m]
    segments: list[Segment] = field(default_factory=list)


@dataclass
class BarFit:
    bars: list[FittedBar]
    directions: NDArray[np.float64]  # dominant directions (K, 3)
    timings: dict[str, float] = field(default_factory=dict)

    def as_bars(self) -> list[Bar]:
        return [fb.bar for fb in self.bars]


# --- local structure ------------------------------------------------------------


def coarse_cloud(
    points: NDArray[np.float64], voxel: float
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Voxel-averaged points and the voxel index of every input point."""
    k = voxel_keys(points, voxel)
    uk, inv = np.unique(k, return_inverse=True)
    sums = np.stack([np.bincount(inv, points[:, j], len(uk)) for j in range(3)], 1)
    cnt = np.bincount(inv, minlength=len(uk))
    return sums / cnt[:, None], inv


def local_pca(
    points: NDArray[np.float64], radius: float, max_nn: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Principal direction ``e1`` (N, 3) and linearity (N,) per point."""
    n = len(points)
    if n == 0:
        return np.zeros((0, 3)), np.zeros(0)
    tree = cKDTree(points)
    k = min(max_nn, n)
    _, idx = tree.query(points, k=k, distance_upper_bound=radius)
    idx = np.asarray(idx).reshape(n, k)
    mask = idx < n
    pad = np.vstack([points, np.zeros((1, 3))])
    nb = pad[np.where(mask, idx, n)]
    cnt = np.maximum(mask.sum(axis=1), 1)
    mean = nb.sum(axis=1) / cnt[:, None]
    q = (nb - mean[:, None, :]) * mask[..., None]
    cov = np.einsum("nki,nkj->nij", q, q) / cnt[:, None, None]
    w, v = np.linalg.eigh(cov)
    l1 = np.maximum(w[:, 2], 1e-18)
    lin = (w[:, 2] - w[:, 1]) / l1
    lin[mask.sum(axis=1) < 5] = 0.0
    return v[:, :, 2], lin


def dominant_directions(
    dirs: NDArray[np.float64],
    angle_deg: float,
    min_frac: float,
    max_dirs: int,
    rng: np.random.Generator,
    n_candidates: int = 1500,
) -> NDArray[np.float64]:
    """Greedy sign-free mode seeking of unit vectors (see module docstring)."""
    if len(dirs) == 0:
        return np.zeros((0, 3))
    cos_a = np.cos(np.radians(angle_deg))
    remaining = np.ones(len(dirs), dtype=bool)
    out: list[Vec3] = []
    total = len(dirs)
    for _ in range(max_dirs):
        idx = np.nonzero(remaining)[0]
        if len(idx) < max(3, min_frac * total):
            break
        cand = dirs[rng.choice(idx, size=min(n_candidates, len(idx)), replace=False)]
        dots = np.abs(cand @ dirs[idx].T)
        score = (dots > cos_a).sum(axis=1)
        best = cand[int(np.argmax(score))]
        for _ in range(3):  # refine: principal axis of the members
            mem = dirs[idx][np.abs(dirs[idx] @ best) > cos_a]
            _, v = np.linalg.eigh(mem.T @ mem)
            best = v[:, 2]
        members = np.abs(dirs[idx] @ best) > cos_a
        if members.sum() < min_frac * total:
            break
        out.append(_canonical(best))
        # Remove a slightly wider cone so the same mode is not found twice.
        wide = np.abs(dirs[idx] @ best) > np.cos(np.radians(2 * angle_deg))
        remaining[idx[wide]] = False
    return np.asarray(out).reshape(-1, 3)


def _canonical(d: Vec3) -> Vec3:
    """Sign convention for axes: largest |component| positive."""
    d = unit(d)
    return d if d[int(np.argmax(np.abs(d)))] > 0 else -d


# --- cylinders ------------------------------------------------------------------


def _line_dist(
    points: NDArray[np.float64], c: Vec3, d: Vec3
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Distance of points to the infinite line ``c + t d`` and their ``t``."""
    rel = points - c
    t = rel @ d
    perp = rel - np.outer(t, d)
    return np.linalg.norm(perp, axis=1), t


def fit_circle_2d(xy: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Algebraic (Kasa) circle fit: centre (2,), radius."""
    A = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(xy))])
    b = -(xy**2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    return np.array([cx, cy]), float(np.sqrt(max(r2, 0.0)))


def fit_cylinder(
    points: NDArray[np.float64],
    c0: Vec3,
    d0: Vec3,
    r0: float,
    fixed_radius: float | None = None,
    f_scale: float = 0.001,
    max_points: int = 4000,
    rng: np.random.Generator | None = None,
    view_dirs: NDArray[np.float64] | None = None,
    lateral_weight: float = 3.0,
) -> tuple[Vec3, Vec3, float, float]:
    """Robust least-squares cylinder: returns ``(axis point, direction, radius,
    RMS residual)``. The axis point is the foot of ``c0`` on the fitted axis.

    Parametrisation around the initial axis: offset ``(a, b)`` in the plane
    orthogonal to ``d0``, tilt ``(alpha, beta)``, radius (unless fixed).

    Without ``view_dirs`` the residual is the radial distance to the surface.
    With ``view_dirs`` (unit vectors from each point towards its camera) the
    residual follows the depth sensor: noise is along the viewing ray, so a
    point is compared with the camera-facing surface at its *lateral*
    position (``s - sqrt(r^2 - l^2)`` in the cross-section, ``l`` the lateral
    and ``s`` the towards-camera coordinate), and points beyond the
    silhouette (``|l| > r``) pay ``lateral_weight * (|l| - r)``. This makes
    the radius observable from the silhouette width, which a radial fit to a
    noisy half-cylinder cannot resolve.
    """
    pts = np.asarray(points, dtype=np.float64)
    views = None if view_dirs is None else np.asarray(view_dirs, dtype=np.float64)
    if len(pts) > max_points:
        rng = rng or np.random.default_rng(0)
        pick = rng.choice(len(pts), size=max_points, replace=False)
        pts = pts[pick]
        if views is not None:
            views = views[pick]
    d0 = unit(d0)
    u = any_perpendicular(d0)
    v = np.cross(d0, u)
    rel = pts - c0
    if views is not None:
        a0 = views - np.outer(views @ d0, d0)
        an = np.linalg.norm(a0, axis=1)
        ok = an > 0.2  # rays nearly along the axis carry no cross-section info
        rel, views = rel[ok], views[ok]

    def axis(x: NDArray) -> tuple[Vec3, Vec3]:
        c = x[0] * u + x[1] * v
        d = d0 + x[2] * u + x[3] * v
        return c, d / np.linalg.norm(d)

    def resid(x: NDArray) -> NDArray:
        c, d = axis(x)
        q = rel - c
        perp = q - np.outer(q @ d, d)
        r = fixed_radius if fixed_radius is not None else x[4]
        if views is None:
            return np.linalg.norm(perp, axis=1) - r
        a = views - np.outer(views @ d, d)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = np.cross(d, a)
        s_ = np.einsum("ij,ij->i", perp, a)
        lat = np.einsum("ij,ij->i", perp, b)
        inside = np.maximum(r * r - lat * lat, 0.0)
        e_depth = s_ - np.sqrt(inside)
        e_lat = lateral_weight * np.maximum(np.abs(lat) - r, 0.0)
        return np.concatenate([e_depth, e_lat])

    x0 = np.zeros(4 if fixed_radius is not None else 5)
    if fixed_radius is None:
        x0[4] = r0
    sol = least_squares(resid, x0, loss="soft_l1", f_scale=f_scale, max_nfev=40)
    c, d = axis(sol.x)
    r = float(fixed_radius if fixed_radius is not None else sol.x[4])
    res = resid(sol.x)
    if views is not None:
        res = np.hypot(res[: len(rel)], res[len(rel) :])
    rms = float(np.sqrt(np.mean(np.minimum(res**2, (3 * f_scale) ** 2))))
    return c0 + c, _canonical(d), abs(r), rms


def cylinder_residuals(
    points: NDArray[np.float64],
    view_dirs: NDArray[np.float64] | None,
    c: Vec3,
    d: Vec3,
    r: float,
    lateral_weight: float = 3.0,
) -> NDArray[np.float64]:
    """Per-point residual magnitude of :func:`fit_cylinder`'s model [m]
    (radial without ``view_dirs``, ray-aware with them)."""
    q = points - c
    perp = q - np.outer(q @ d, d)
    if view_dirs is None:
        return np.linalg.norm(perp, axis=1) - r
    a = view_dirs - np.outer(view_dirs @ d, d)
    an = np.linalg.norm(a, axis=1, keepdims=True)
    a = a / np.maximum(an, 1e-9)
    b = np.cross(d, a)
    s_ = np.einsum("ij,ij->i", perp, a)
    lat = np.einsum("ij,ij->i", perp, b)
    e_depth = s_ - np.sqrt(np.maximum(r * r - lat * lat, 0.0))
    e_lat = lateral_weight * np.maximum(np.abs(lat) - r, 0.0)
    e = np.hypot(e_depth, e_lat)
    # Rays along the axis: fall back to the radial residual.
    radial = np.abs(np.linalg.norm(perp, axis=1) - r)
    return np.where(an[:, 0] > 0.2, e, radial)


def lateral_extent(
    points: NDArray[np.float64],
    view_dirs: NDArray[np.float64] | None,
    c: Vec3,
    d: Vec3,
    q: float = 95.0,
    bin_len: float = 0.03,
) -> float:
    """Robust half-width of points across the axis as seen by their cameras [m].

    The ``q``-th percentile of the lateral offset is taken per ``bin_len``
    piece along the axis and the median over pieces returned, so patches of
    crossing bars (a few pieces) do not widen the estimate.
    """
    if len(points) < 5:
        return 0.0
    rel = points - c
    t = rel @ d
    perp = rel - np.outer(t, d)
    if view_dirs is None:
        lat = np.linalg.norm(perp, axis=1)
    else:
        a = view_dirs - np.outer(view_dirs @ d, d)
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
        lat = np.abs(np.einsum("ij,ij->i", perp, np.cross(d, a)))
    key = np.floor((t - t.min()) / bin_len).astype(np.int64)
    vals = [
        np.percentile(lat[key == k], q) for k in np.unique(key) if (key == k).sum() >= 5
    ]
    return float(np.median(vals)) if vals else float(np.percentile(lat, q))


def snap_radius(r: float, diameters: Sequence[float]) -> float:
    """The nominal radius closest to ``r``."""
    radii = np.asarray(diameters, dtype=np.float64) / 2
    return float(radii[int(np.argmin(np.abs(radii - r)))])


# --- the fitter -----------------------------------------------------------------


class _Fitter:
    def __init__(
        self, points: NDArray[np.float64], view_dirs: NDArray | None, p: BarParams
    ):
        self.p = p
        self.pts = points
        self.view = view_dirs
        self.rng = np.random.default_rng(p.seed)
        self.r_min = min(p.nominal_diameters) / 2
        self.r_max = max(p.nominal_diameters) / 2
        self.timings: dict[str, float] = {}
        self.fine_e1: NDArray[np.float64] = np.zeros((len(points), 3))
        self.fine_lin: NDArray[np.float64] = np.zeros(len(points))

    # candidate line -> segments ------------------------------------------------

    def fit_line(
        self, c: Vec3, d: Vec3, t_range: tuple[float, float], direction_id: int
    ) -> list[Segment]:
        """Fit a cylinder around the candidate line and split it into segments."""
        p = self.p
        lo, hi = t_range
        pad = p.max_gap
        dist, t = _line_dist(self.pts, c, d)
        near = (
            (dist < self.r_max * 2 + p.gather_margin) & (t > lo - pad) & (t < hi + pad)
        )
        # Drop points that clearly belong to a bar in another direction.
        if True:
            other = (self.fine_lin > p.assign_linear_min) & (
                np.abs(self.fine_e1 @ d) < np.cos(np.radians(p.reject_angle_deg))
            )
            near &= ~other
        idx = np.nonzero(near)[0]
        if len(idx) < p.min_inliers:
            return []
        P = self.pts[idx]
        # Radius and initial axis: MSAC over the nominal radii. For each
        # radius, start from the candidate line moved away from the cameras by
        # ~2r/pi (the visible surface centroid lies that far in front of the
        # axis), fit the axis with the radius fixed (ray residuals, see
        # fit_cylinder) and score a truncated cost on the common point set.
        # Free-radius fits are unreliable here: a noisy half-cylinder plus a
        # few points of crossing bars pull the radius anywhere.
        V = self.view[idx] if self.view is not None else None
        shift_dir = np.zeros(3)
        if V is not None:
            vd = V.mean(axis=0)
            vd -= (vd @ d) * d
            if np.linalg.norm(vd) > 1e-6:
                shift_dir = -unit(vd)
        tau2 = (2 * p.inlier_dist) ** 2
        radii = sorted({d_n / 2 for d_n in p.nominal_diameters})
        # Radius hypotheses are scored on "clean" bar-body points only: linear
        # neighbourhoods running along the candidate. Crossing zones (planar)
        # and points of crossing bars would otherwise favour large radii.
        body = (self.fine_lin[idx] > p.assign_linear_min) & (
            np.abs(self.fine_e1[idx] @ d) > np.cos(np.radians(p.body_angle_deg))
        )
        Pb, Vb = (P[body], None if V is None else V[body])
        if len(Pb) < p.min_inliers:
            Pb, Vb = P, V
        best: tuple[float, Vec3, Vec3, float] | None = None
        for r_n in radii:
            ci, di, _, _ = fit_cylinder(
                Pb,
                c + shift_dir * (2 / np.pi) * r_n,
                d,
                r_n,
                fixed_radius=r_n,
                max_points=p.init_max_points,
                rng=self.rng,
                view_dirs=Vb,
            )
            e = cylinder_residuals(Pb, Vb, ci, di, r_n)
            cost = float(np.minimum(e**2, tau2).sum())
            # A too-large radius is not penalised by missing points beyond
            # the real silhouette, so check that the inliers span the
            # predicted silhouette width (lateral extent / r ~ 0.9 if right).
            sel = np.abs(e) < p.inlier_dist
            ext = lateral_extent(Pb[sel], None if Vb is None else Vb[sel], ci, di)
            if ext < p.min_lateral_extent * r_n:
                cost += float(len(Pb)) * tau2
            if best is None or cost < best[0]:
                best = (cost, ci, di, r_n)
        assert best is not None
        _, c1, d1, r1 = best
        r_fit = r1
        if not p.snap_radius:
            band = np.abs(cylinder_residuals(P, V, c1, d1, r1)) < 2 * p.inlier_dist
            if band.sum() < p.min_inliers:
                return []
            c1, d1, r1, _ = fit_cylinder(
                P[band],
                c1,
                d1,
                r1,
                max_points=p.fit_max_points,
                rng=self.rng,
                view_dirs=None if V is None else V[band],
            )
            r_fit = r1
            if not (0.5 * self.r_min <= r1 <= 1.5 * self.r_max):
                return []
        # Final axis on the band around the chosen surface (radius fixed).
        for _ in range(2):
            band = np.abs(cylinder_residuals(P, V, c1, d1, r1)) < 2 * p.inlier_dist
            if band.sum() < p.min_inliers:
                return []
            c1, d1, r1, _ = fit_cylinder(
                P[band],
                c1,
                d1,
                r1,
                fixed_radius=r1,
                max_points=p.fit_max_points,
                rng=self.rng,
                view_dirs=None if V is None else V[band],
            )
        return self._segments(idx, c1, d1, r1, r_fit, direction_id)

    def _segments(
        self,
        idx: NDArray[np.int64],
        c: Vec3,
        d: Vec3,
        r: float,
        r_fit: float,
        direction_id: int,
        refit: bool = True,
    ) -> list[Segment]:
        p = self.p
        P = self.pts[idx]
        dist, t = _line_dist(P, c, d)
        inl = np.abs(dist - r) < p.inlier_dist
        if inl.sum() < p.min_inliers:
            return []
        ii, tt = idx[inl], t[inl]
        order = np.argsort(tt)
        ii, tt = ii[order], tt[order]
        cuts = np.nonzero(np.diff(tt) > p.max_gap)[0]
        out: list[Segment] = []
        for run_i, run_t in zip(
            np.split(ii, cuts + 1), np.split(tt, cuts + 1), strict=True
        ):
            length = float(run_t[-1] - run_t[0])
            if (
                length < p.min_length
                or len(run_i) < p.min_inliers
                or len(run_i) < p.min_inlier_density * length
            ):
                continue
            # Coverage: a real bar has inliers along most of its length; a
            # phantom line across many perpendicular bars has them in bursts.
            bins = np.unique(np.floor((run_t - run_t[0]) / p.coverage_bin))
            if len(bins) < p.min_coverage * max(1.0, length / p.coverage_bin):
                continue
            # Direction coherence: linear inlier points must run along the bar.
            lin_in = self.fine_lin[run_i] > p.assign_linear_min
            if lin_in.sum() > 10:
                along = np.abs(self.fine_e1[run_i][lin_in] @ d) > np.cos(np.radians(30))
                if along.mean() < p.min_coherence:
                    continue
            cc, dd = c, d
            if refit and len(cuts) > 0:
                V = None if self.view is None else self.view[run_i]
                cc, dd, _, _ = fit_cylinder(
                    self.pts[run_i],
                    c,
                    d,
                    r,
                    fixed_radius=r,
                    max_points=p.fit_max_points,
                    rng=self.rng,
                    view_dirs=V,
                )
            dist_r, run_t2 = _line_dist(self.pts[run_i], cc, dd)
            res = float(np.sqrt(np.mean((dist_r - r) ** 2)))
            t0, t1 = float(run_t2.min()), float(run_t2.max())
            out.append(
                Segment(cc + t0 * dd, cc + t1 * dd, r, r_fit, run_i, res, direction_id)
            )
        return out

    # stages ------------------------------------------------------------------------

    def run(self) -> BarFit:
        p = self.p
        t0 = time.perf_counter()
        cpts, inv = coarse_cloud(self.pts, p.coarse_voxel)
        e1, lin = local_pca(cpts, p.pca_radius, p.pca_max_nn)
        self.fine_e1, self.fine_lin = e1[inv], lin[inv]
        self.timings["pca"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        lin_mask = lin > p.linear_min
        dirs = dominant_directions(
            e1[lin_mask], p.dir_angle_deg, p.dir_min_frac, p.max_dirs, self.rng
        )
        self.timings["directions"] = time.perf_counter() - t1

        t2 = time.perf_counter()
        explained = np.zeros(len(cpts), dtype=bool)
        segments: list[Segment] = []
        cos_assign = np.cos(np.radians(p.dir_assign_deg))
        for k, d in enumerate(dirs):
            cand = (
                (~explained)
                & (lin > p.assign_linear_min)
                & (np.abs(e1 @ d) > cos_assign)
            )
            for comp in self._components(cpts[cand], d):
                Q = cpts[cand][comp]
                c, dd, tr = self._line_from_points(Q, d)
                segs = self.fit_line(c, dd, tr, k)
                segments += segs
            explained |= self._explained(cpts, segments)
        self.timings["candidates"] = time.perf_counter() - t2

        t3 = time.perf_counter()
        segments += self._ransac(cpts, e1, lin, explained, segments)
        self.timings["ransac"] = time.perf_counter() - t3

        t4 = time.perf_counter()
        segments = self._merge(segments)
        bars = self._assemble(segments)
        self.timings["assemble"] = time.perf_counter() - t4
        self.timings["total"] = time.perf_counter() - t0
        return BarFit(bars, dirs, self.timings)

    def _components(self, Q: NDArray[np.float64], d: Vec3) -> list[NDArray[np.int64]]:
        """Connected blobs of points projected onto the plane orthogonal to d."""
        if len(Q) < self.p.min_cluster_pts:
            return []
        u = any_perpendicular(d)
        v = np.cross(d, u)
        xy = np.column_stack([Q @ u, Q @ v])
        cell = self.p.cluster_cell
        ij = np.floor((xy - xy.min(axis=0)) / cell).astype(np.int64)
        shape = tuple(ij.max(axis=0) + 1)
        img = np.zeros(shape, dtype=bool)
        img[ij[:, 0], ij[:, 1]] = True
        img = ndimage.binary_dilation(img, iterations=1)
        lab, n = ndimage.label(img, structure=np.ones((3, 3)))
        pl = lab[ij[:, 0], ij[:, 1]]
        out = []
        for c in range(1, n + 1):
            members = np.nonzero(pl == c)[0]
            if len(members) >= self.p.min_cluster_pts:
                out.append(members)
        out.sort(key=len, reverse=True)
        return out

    def _line_from_points(
        self, Q: NDArray[np.float64], d: Vec3
    ) -> tuple[Vec3, Vec3, tuple[float, float]]:
        c = Q.mean(axis=0)
        _, v = np.linalg.eigh(np.cov((Q - c).T))
        e = v[:, 2]
        dd = _canonical(e) if abs(e @ d) > np.cos(np.radians(20)) else d
        t = (Q - c) @ dd
        return c, dd, (float(t.min()), float(t.max()))

    def _explained(
        self, cpts: NDArray[np.float64], segs: Sequence[Segment]
    ) -> NDArray[np.bool_]:
        out = np.zeros(len(cpts), dtype=bool)
        for s in segs:
            dist, t = _line_dist(cpts, s.p0, s.direction)
            out |= (
                (dist < s.radius + self.p.explain_margin)
                & (t > -self.p.explain_margin)
                & (t < s.length + self.p.explain_margin)
            )
        return out

    def _ransac(
        self,
        cpts: NDArray[np.float64],
        e1: NDArray[np.float64],
        lin: NDArray[np.float64],
        explained: NDArray[np.bool_],
        segments: list[Segment],
    ) -> list[Segment]:
        p = self.p
        found: list[Segment] = []
        expl = explained.copy()
        cos_a = np.cos(np.radians(p.dir_assign_deg))
        tube = self.r_max + p.explain_margin
        failed = np.zeros(len(cpts), dtype=bool)
        for _ in range(p.ransac_rounds):
            pool = np.nonzero(~expl & ~failed & (lin > p.assign_linear_min))[0]
            if len(pool) < p.min_cluster_pts:
                break
            hyp = self.rng.choice(
                pool, size=min(p.ransac_hypotheses, len(pool)), replace=False
            )
            best, best_mem = -1, None
            P = cpts[pool]
            for h in hyp:
                dist, _ = _line_dist(P, cpts[h], e1[h])
                mem = (dist < tube) & (np.abs(e1[pool] @ e1[h]) > cos_a)
                s = int(mem.sum())
                if s > best:
                    best, best_mem = s, mem
            if best < p.min_cluster_pts or best_mem is None:
                break
            Q = P[best_mem]
            c, dd, tr = self._line_from_points(Q, _canonical(e1[hyp[0]]))
            _, v = np.linalg.eigh(np.cov((Q - c).T))
            dd = _canonical(v[:, 2])
            segs = self.fit_line(c, dd, tr, -1)
            if not segs:
                failed[pool[best_mem]] = True
                continue
            found += segs
            expl |= self._explained(cpts, segs)
        return found

    def _merge(self, segs: list[Segment]) -> list[Segment]:
        """Merge collinear, overlapping or nearly touching segments of one radius."""
        p = self.p
        segs = sorted(segs, key=lambda s: -len(s.inliers))
        cos_m = np.cos(np.radians(p.merge_angle_deg))
        merged = True
        while merged:
            merged = False
            for i in range(len(segs)):
                for j in range(i + 1, len(segs)):
                    a, b = segs[i], segs[j]
                    if (
                        abs(a.radius - b.radius) > 1e-9
                        or abs(a.direction @ b.direction) < cos_m
                    ):
                        continue
                    d = a.direction
                    off = np.linalg.norm(
                        np.cross(np.array([b.p0 - a.p0, b.p1 - a.p0]), d), axis=1
                    )
                    if off.max() > p.merge_dist:
                        continue
                    ta = sorted([0.0, a.length])
                    tb = sorted([(b.p0 - a.p0) @ d, (b.p1 - a.p0) @ d])
                    gap = max(tb[0] - ta[1], ta[0] - tb[1])
                    if gap > p.max_gap:
                        continue
                    idx = np.union1d(a.inliers, b.inliers)
                    new = self._segments(
                        idx,
                        a.p0,
                        d,
                        a.radius,
                        0.5 * (a.radius_fit + b.radius_fit),
                        a.direction_id,
                        refit=False,
                    )
                    if len(new) != 1:
                        continue
                    c, dd, _, _ = fit_cylinder(
                        self.pts[idx],
                        a.p0,
                        d,
                        a.radius,
                        fixed_radius=a.radius,
                        max_points=p.fit_max_points,
                        rng=self.rng,
                    )
                    new = self._segments(
                        idx,
                        c,
                        dd,
                        a.radius,
                        new[0].radius_fit,
                        a.direction_id,
                        refit=False,
                    )
                    if len(new) != 1:
                        continue
                    segs[i] = new[0]
                    del segs[j]
                    merged = True
                    break
                if merged:
                    break
        return segs

    # bends ---------------------------------------------------------------------------

    def _assemble(self, segs: list[Segment]) -> list[FittedBar]:
        links = find_bend_links(segs, self.p)
        chains = _chains(len(segs), links)
        bars: list[FittedBar] = []
        for chain, closed in chains:
            members = [segs[i] for i, _ in chain]
            if len(chain) == 1:
                s = members[0]
                pts = np.stack([s.p0, s.p1])
                role = f"dir{s.direction_id}" if s.direction_id >= 0 else "ransac"
            else:
                pts = _bent_polyline(chain, segs, closed, self.p)
                role = "bent"
            inl = np.unique(np.concatenate([s.inliers for s in members]))
            w = np.array([len(s.inliers) for s in members], dtype=float)
            res = float(
                np.sqrt(np.average([s.residual**2 for s in members], weights=w))
            )
            rf = float(np.average([s.radius_fit for s in members], weights=w))
            bar = Bar(len(bars), pts, members[0].radius, role)
            bars.append(FittedBar(bar, inl, res, rf, members))
        return bars


# --- bends -------------------------------------------------------------------------


@dataclass(frozen=True)
class _Link:
    i: int  # segment index
    end_i: int  # 0 = p0, 1 = p1
    j: int
    end_j: int
    vertex: Vec3  # intersection of the two leg lines
    nested: Vec3 | None  # centre of a nested bar in the bend (in the bend plane)
    nested_radius: float


def _end(s: Segment, e: int) -> Vec3:
    return s.p1 if e == 1 else s.p0


def find_bend_links(segs: Sequence[Segment], p: BarParams) -> list[_Link]:
    """Pairs of segment ends that form a bend (see module docstring)."""
    cand: list[tuple[float, _Link]] = []
    cos_min = np.cos(np.radians(p.link_min_angle_deg))
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            a, b = segs[i], segs[j]
            if abs(a.radius - b.radius) > 1e-9:
                continue
            da, db = a.direction, b.direction
            if abs(da @ db) > cos_min:
                continue
            # Closest points of the infinite lines.
            w0 = a.p0 - b.p0
            aa, bb, cc = da @ da, da @ db, db @ db
            dd, ee = da @ w0, db @ w0
            den = aa * cc - bb * bb
            sa = (bb * ee - cc * dd) / den
            tb = (aa * ee - bb * dd) / den
            pa, pb = a.p0 + sa * da, b.p0 + tb * db
            if np.linalg.norm(pa - pb) > p.link_max_offset:
                continue
            vtx = 0.5 * (pa + pb)
            # The vertex must lie near an end of each leg, not inside it.
            ea = int(sa > 0.5 * a.length)
            eb = int(tb > 0.5 * b.length)
            dist_a = abs(sa - (a.length if ea else 0.0))
            dist_b = abs(tb - (b.length if eb else 0.0))
            inside_a = (sa > p.link_dist) and (sa < a.length - p.link_dist)
            inside_b = (tb > p.link_dist) and (tb < b.length - p.link_dist)
            if dist_a > p.link_dist or dist_b > p.link_dist or inside_a or inside_b:
                continue
            nested, nr = _nested_bar(segs, i, j, vtx, da, db, a.radius, p)
            cand.append((dist_a + dist_b, _Link(i, ea, j, eb, vtx, nested, nr)))
    cand.sort(key=lambda c: c[0])
    used: set[tuple[int, int]] = set()
    links: list[_Link] = []
    for _, lk in cand:
        if (lk.i, lk.end_i) in used or (lk.j, lk.end_j) in used:
            continue
        used.add((lk.i, lk.end_i))
        used.add((lk.j, lk.end_j))
        links.append(lk)
    return links


def _nested_bar(
    segs: Sequence[Segment],
    i: int,
    j: int,
    vtx: Vec3,
    da: Vec3,
    db: Vec3,
    r_leg: float,
    p: BarParams,
) -> tuple[Vec3 | None, float]:
    """A bar perpendicular to the bend plane, touching both legs near the vertex."""
    n = np.cross(da, db)
    n /= np.linalg.norm(n)
    best: tuple[float, Vec3 | None, float] = (np.inf, None, 0.0)
    for k, s in enumerate(segs):
        if k in (i, j) or abs(s.direction @ n) < np.cos(np.radians(20)):
            continue
        dk = s.direction
        tk = ((vtx - s.p0) @ n) / (dk @ n)
        if tk < -p.link_dist or tk > s.length + p.link_dist:
            continue
        c = s.p0 + tk * dk  # where the bar pierces the bend plane
        want = s.radius + r_leg
        off_a = np.linalg.norm(np.cross(c - vtx, da))
        off_b = np.linalg.norm(np.cross(c - vtx, db))
        err = abs(off_a - want) + abs(off_b - want)
        if err < 2 * p.link_max_offset + 0.004 and err < best[0]:
            best = (err, c, s.radius)
    return best[1], best[2]


def _chains(n: int, links: Sequence[_Link]) -> list[tuple[list[tuple[int, int]], bool]]:
    """Group segments into chains: ``([(segment, entry end), ...], closed)``.

    ``entry end`` is the end of the segment where the chain enters it.
    """
    nb: dict[tuple[int, int], tuple[int, int, _Link]] = {}
    for lk in links:
        nb[(lk.i, lk.end_i)] = (lk.j, lk.end_j, lk)
        nb[(lk.j, lk.end_j)] = (lk.i, lk.end_i, lk)
    seen = [False] * n
    out = []
    # Open chains start at a segment with a free end.
    order = [s for s in range(n) if (s, 0) not in nb or (s, 1) not in nb]
    order += [s for s in range(n) if s not in order]
    for s0 in order:
        if seen[s0]:
            continue
        entry = 0 if (s0, 0) not in nb else 1
        closed = (s0, 0) in nb and (s0, 1) in nb
        chain = []
        s, e = s0, entry
        while not seen[s]:
            seen[s] = True
            chain.append((s, e))
            nxt = nb.get((s, 1 - e))
            if nxt is None:
                break
            s, e = nxt[0], nxt[1]
        out.append((chain, closed and len(chain) > 1))
    return out


def _bend_points(
    lk: _Link, d_in: Vec3, d_out: Vec3, r_leg: float, p: BarParams
) -> NDArray[np.float64]:
    """Polyline of a bend from leg direction ``d_in`` (towards the vertex) to
    ``d_out`` (away from it): tangent points plus circumscribed chord vertices."""
    interior = np.arccos(np.clip(-d_in @ d_out, -1.0, 1.0))  # angle between legs
    turn = np.pi - interior
    bis = unit(d_out - d_in)  # inside the bend, from the vertex
    if lk.nested is not None:
        rho = lk.nested_radius + r_leg
    else:
        rho = p.default_bend_factor * r_leg
    center = lk.vertex + bis * rho / np.sin(interior / 2)
    tl = rho / np.tan(interior / 2)
    t_in = lk.vertex - tl * d_in
    t_out = lk.vertex + tl * d_out
    k = max(1, p.bend_chords)
    dth = turn / k
    e0 = unit(t_in - center)
    n = unit(np.cross(d_in, d_out))
    e1 = np.cross(n, e0)
    rv = rho / np.cos(dth / 2)
    verts = [
        center + rv * (np.cos(a) * e0 + np.sin(a) * e1)
        for a in (np.arange(k) + 0.5) * dth
    ]
    return np.vstack([t_in, *verts, t_out])


def _bent_polyline(
    chain: list[tuple[int, int]], segs: Sequence[Segment], closed: bool, p: BarParams
) -> NDArray[np.float64]:
    links = find_bend_links(segs, p)  # recomputed for lookup; cheap at this size
    by_end = {}
    for lk in links:
        by_end[(lk.i, lk.end_i, lk.j, lk.end_j)] = lk
        by_end[(lk.j, lk.end_j, lk.i, lk.end_i)] = lk
    pts: list[Vec3] = []
    m = len(chain)
    for k, (s, e) in enumerate(chain):
        seg = segs[s]
        start, end = _end(seg, e), _end(seg, 1 - e)
        if k == 0 and not closed:
            pts.append(start)
        if k == m - 1 and not closed:
            pts.append(end)
            break
        s2, e2 = chain[(k + 1) % m]
        lk = by_end.get((s, 1 - e, s2, e2))
        if lk is None:
            pts.append(end)
            continue
        d_in = unit(end - start)
        nxt = segs[s2]
        d_out = unit(_end(nxt, 1 - e2) - _end(nxt, e2))
        pts.extend(_bend_points(lk, d_in, d_out, seg.radius, p))
    arr = np.asarray(pts)
    if closed:
        arr = np.vstack([arr, arr[:1]])
    return arr


def fit_bars(
    points: NDArray[np.float64],
    view_dirs: NDArray[np.float64] | None = None,
    params: BarParams | None = None,
) -> BarFit:
    """Fit bars to a fused world-frame cloud (see module docstring)."""
    return _Fitter(
        np.asarray(points, dtype=np.float64), view_dirs, params or BarParams()
    ).run()
