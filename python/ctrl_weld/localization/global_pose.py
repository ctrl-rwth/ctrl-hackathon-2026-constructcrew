"""Global cage pose from a fused survey cloud (plan section 3.1).

The cage is a periodic grid: a pose shifted by one bar pitch explains most
of the points too, so plain ICP from the prior locks onto the wrong bars as
soon as the prior is more than half a pitch off. Instead:

1. **Crop** the cloud to the prior footprint grown by ``crop_margin`` and,
   in height, to one cage height below the measured top: the highest dense
   height band within ``z_search`` of the prior top, measured inside the
   footprint shrunk by ``top_inset`` (the robot's own arm, its stand and
   anything else beside or far above the cage are ignored). The prior is
   moved to that height.
2. **Yaw candidates:** dominant horizontal line directions of the cloud
   (per-point PCA) matched to the model's top-layer bar directions, modulo
   180 deg, within ``yaw_search_deg`` of the prior.
3. **Hypotheses:** for each yaw, a grid of in-plane shifts (``shift_step``,
   up to ``shift_search``) of the prior.
4. **Point-to-axis ICP** per hypothesis, 6-DOF Gauss-Newton: the residual of a
   point is its distance to the nearest model bar axis minus the bar radius;
   Huber loss, trimmed, with a shrinking correspondence distance. A point on
   the far side of an axis from its cameras is rejected (a camera cannot see
   it). All hypotheses converge on a subsample; converged poses that agree
   (``dedupe``) are merged; the best ``keep`` are refined on the full crop.
5. **Score** = inlier ratio (|residual| < ``inlier_dist``) - **empty ratio**:
   the share of model surface that the survey views should see at that pose
   (ray cast, :meth:`ModelPrior.predict_visible`) but where no point lies
   within ``empty_dist``. A shifted grid predicts bars beyond the real
   outline (or misses the real end legs), so it loses.
6. **Decision:** OK if score >= ``min_score`` and the margin to the
   runner-up >= ``min_margin``; otherwise AMBIGUOUS. Never guess.
7. **Covariance** of the 6-DOF pose from the Gauss-Newton normal equations.

Assumes a cage lying roughly level (roll/pitch from the prior, refined by
ICP) with its top layer facing the cameras. Frames: world = robot base;
``T_world_cage`` maps cage-frame points to world. Units: m, rad.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ctrl_weld.geometry import invert_transform, rotation_about_axis, transform_points
from ctrl_weld.localization.model_prior import ModelPrior, in_plane_angles, yaw_of
from ctrl_weld.localization.params import GlobalParams
from ctrl_weld.perception.bars import coarse_cloud, local_pca
from ctrl_weld.perception.fusion import FusedCloud
from ctrl_weld.perception.synthetic import CameraModel


@dataclass
class Hypothesis:
    T_world_cage: NDArray[np.float64]
    inlier: float = 0.0  # share of cropped points with |residual| < inlier_dist
    empty: float = 0.0  # share of predicted visible model surface with no points
    rms: float = np.inf  # m, RMS residual of the kept correspondences
    n_corr: int = 0
    cov: NDArray[np.float64] | None = None  # 6x6, (tx, ty, tz, rx, ry, rz) [m, rad]
    start: NDArray[np.float64] | None = None  # the hypothesis it converged from

    @property
    def score(self) -> float:
        return self.inlier - self.empty


@dataclass
class GlobalPose:
    status: str  # "OK" | "AMBIGUOUS" | "FAILED"
    T_world_cage: NDArray[np.float64]  # best pose (also when AMBIGUOUS, for display)
    score: float
    margin: float  # best - runner-up score (inf if there is no runner-up)
    reason: str = ""
    best: Hypothesis | None = None
    runner_up: Hypothesis | None = None
    hypotheses: list[Hypothesis] = field(default_factory=list)  # scored, best first
    n_points: int = 0  # points in the crop
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "OK"

    @property
    def cov(self) -> NDArray[np.float64] | None:
        return None if self.best is None else self.best.cov


# --- small helpers ----------------------------------------------------------------


def _rot_z_about(T: NDArray, angle: float, center_world: NDArray) -> NDArray:
    R = rotation_about_axis([0.0, 0.0, 1.0], angle)
    out = T.copy()
    out[:3, :3] = R @ T[:3, :3]
    out[:3, 3] = R @ (T[:3, 3] - center_world) + center_world
    return out


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def pose_distance(A: NDArray, B: NDArray, center: NDArray) -> tuple[float, float]:
    """Distance of two cage poses: |shift of the cage centre| [m], rotation [deg]."""
    d = float(np.linalg.norm(transform_points(A, center) - transform_points(B, center)))
    R = A[:3, :3].T @ B[:3, :3]
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    return d, float(ang)


def _skew_cross(a: NDArray, b: NDArray) -> NDArray:
    return np.cross(a, b)


# --- ICP ----------------------------------------------------------------------------


@dataclass
class _IcpResult:
    T: NDArray[np.float64]
    rms: float
    n: int
    H: NDArray[np.float64]
    sigma2: float


def residuals(
    prior: ModelPrior, q: NDArray[np.float64], max_dist: float
) -> tuple[NDArray, NDArray, NDArray]:
    """Point-to-axis residuals of cage-frame points ``q``.

    Returns (residual [m], unit normal from the axis to the point, valid mask);
    a point with no model sample within ``max_dist`` + radius is invalid.
    """
    ub = max_dist + prior.max_radius + prior.step
    d, idx = prior.tree.query(q, distance_upper_bound=ub)
    ok = np.isfinite(d)
    e = np.full(len(q), np.inf)
    n = np.zeros((len(q), 3))
    if not ok.any():
        return e, n, ok
    i = idx[ok]
    v = q[ok] - prior.samples[i]
    t = prior.tangents[i]
    w = v - np.sum(v * t, axis=1, keepdims=True) * t
    dn = np.linalg.norm(w, axis=1)
    good = dn > 1e-9
    nn = np.zeros_like(w)
    nn[good] = w[good] / dn[good, None]
    e[ok] = dn - prior.radius[i]
    n[ok] = nn
    ok[np.nonzero(ok)[0][~good]] = False
    return e, n, ok


def icp(
    prior: ModelPrior,
    points: NDArray[np.float64],
    view_dirs: NDArray[np.float64] | None,
    T_init: NDArray[np.float64],
    iters: int,
    params: GlobalParams,
) -> _IcpResult:
    """Robust point-to-axis ICP (module docstring, step 4). ``points`` in world."""
    T_cw = invert_transform(T_init)
    c0, c1 = params.max_corr
    H = np.zeros((6, 6))
    rms, n_used, sigma2 = np.inf, 0, np.inf
    for k in range(max(iters, 1)):
        frac = k / max(iters - 1, 1)
        max_d = c0 + (c1 - c0) * frac
        q = transform_points(T_cw, points)
        e, n, ok = residuals(prior, q, max_d)
        ok &= np.abs(e) < max_d
        if view_dirs is not None:
            vd = view_dirs @ T_cw[:3, :3].T  # cage frame
            ok &= np.sum(n * vd, axis=1) > -0.3
        idx = np.nonzero(ok)[0]
        if len(idx) < 12:
            break
        ae = np.abs(e[idx])
        if params.trim < 1.0:
            cut = np.quantile(ae, params.trim)
            idx = idx[ae <= cut]
            ae = np.abs(e[idx])
        w = np.where(ae <= params.huber, 1.0, params.huber / np.maximum(ae, 1e-12))
        qi, ni, ei = q[idx], n[idx], e[idx]
        c = qi.mean(axis=0)
        J = np.hstack([ni, _skew_cross(qi - c, ni)])  # d e / d (dt, dtheta)
        Jw = J * w[:, None]
        H = J.T @ Jw
        g = Jw.T @ ei
        lam = 1e-9 * np.trace(H) + 1e-12
        x = -np.linalg.solve(H + lam * np.eye(6), g)
        dt, dth = x[:3], x[3:]
        ang = float(np.linalg.norm(dth))
        R = np.eye(3) if ang < 1e-12 else rotation_about_axis(dth / ang, ang)
        D = np.eye(4)
        D[:3, :3] = R
        D[:3, 3] = c + dt - R @ c
        T_cw = D @ T_cw
        n_used = len(idx)
        rms = float(np.sqrt(np.mean(ei**2)))
        sigma2 = float(np.sum(w * ei**2) / max(np.sum(w) - 6, 1.0))
        if np.linalg.norm(dt) < 2e-5 and ang < 2e-5 and frac >= 1.0:
            break
    T = invert_transform(T_cw)
    return _IcpResult(T, rms, n_used, H, sigma2)


def _inlier_ratio(prior: ModelPrior, points: NDArray, T: NDArray, dist: float) -> float:
    if len(points) == 0:
        return 0.0
    q = transform_points(invert_transform(T), points)
    e, _, ok = residuals(prior, q, dist)
    return float(np.mean(ok & (np.abs(e) < dist)))


def _empty_ratio(
    prior: ModelPrior,
    tree: cKDTree,
    T: NDArray,
    views: Sequence[NDArray],
    camera: CameraModel,
    params: GlobalParams,
) -> float:
    pred = prior.predict_visible(T, views, camera, params.visibility_stride)
    if len(pred) == 0:
        return 1.0
    d, _ = tree.query(pred, distance_upper_bound=params.empty_dist)
    return float(np.mean(~np.isfinite(d)))


# --- crop and candidates ------------------------------------------------------------


def _top_height(z: NDArray, z_prior: float, p: GlobalParams) -> float:
    """Height of the top layer: the highest dense 2 mm band within
    ``z_search`` of the prior top (robot parts and clutter far above are
    ignored; the sawhorses fix the height to a few cm)."""
    near = z[np.abs(z - z_prior) <= p.z_search]
    if len(near) < 50:
        return float("nan")
    lo = z_prior - p.z_search
    nb = max(int(np.ceil(2 * p.z_search / 0.002)), 1)
    hist, edges = np.histogram(near, bins=nb, range=(lo, lo + 2 * p.z_search))
    dense = np.nonzero(hist >= p.top_band_frac * hist.max())[0]
    k = int(dense.max())
    band = near[(near >= edges[max(k - 3, 0)]) & (near <= edges[k + 1])]
    return float(np.percentile(band, p.top_percentile))


def _crop(
    prior: ModelPrior, points: NDArray, T_prior: NDArray, params: GlobalParams
) -> tuple[NDArray[np.bool_], float]:
    """Mask of points in the prior envelope and the measured top height (world z)."""
    fp = transform_points(T_prior, prior.footprint())
    lo = fp[:, :2].min(axis=0) - params.crop_margin
    hi = fp[:, :2].max(axis=0) + params.crop_margin
    m = np.all((points[:, :2] >= lo) & (points[:, :2] <= hi), axis=1)
    if m.sum() < 50:
        return m & False, float("nan")
    # Top height from the inner footprint only (shrunk by top_inset in the
    # cage frame): the cage covers it wherever it moved within the margin,
    # the robot base / stand top next to the cage never does.
    fc = prior.footprint()
    c_lo = fc[:, :2].min(axis=0) + params.top_inset
    c_hi = fc[:, :2].max(axis=0) - params.top_inset
    q = transform_points(invert_transform(T_prior), points)
    inner = m & np.all((q[:, :2] >= c_lo) & (q[:, :2] <= c_hi), axis=1)
    src = points[inner, 2] if inner.sum() >= 50 else points[m, 2]
    z_top = _top_height(src, float(fp[:, 2].mean()), params)
    if not np.isfinite(z_top):
        return m & False, float("nan")
    height = prior.top_z - prior.bottom_z
    m &= points[:, 2] >= z_top - height - params.crop_below
    m &= points[:, 2] <= z_top + 0.02
    return m, z_top


def yaw_candidates(
    prior: ModelPrior, points: NDArray, T_prior: NDArray, params: GlobalParams
) -> list[float]:
    """Cage yaws [rad] whose top-layer bar directions match the cloud's."""
    yaw0 = yaw_of(T_prior)
    lim = np.radians(params.yaw_search_deg)
    z_top = points[:, 2].max() if len(points) else 0.0
    top = points[points[:, 2] > z_top - 0.03]
    if len(top) > 4000:
        top = top[np.random.default_rng(params.seed).choice(len(top), 4000, False)]
    cands: list[float] = []
    if len(top) >= 50:
        e1, lin = local_pca(top, params.direction_radius, 30)
        keep = (lin > 0.8) & (np.abs(e1[:, 2]) < 0.3)
        meas = in_plane_angles(e1[keep])[:2]
        model = prior.top_angles()[:2]
        for am in meas:
            for ad in model:
                for k in range(-2, 3):
                    y = _wrap(am - ad + k * np.pi)
                    if abs(_wrap(y - yaw0)) <= lim:
                        cands.append(y)
    cands.sort(key=lambda y: abs(_wrap(y - yaw0)))
    out: list[float] = []
    for y in cands:
        if all(abs(_wrap(y - o)) > np.radians(2.0) for o in out):
            out.append(y)
    return out or [yaw0]


# --- main ---------------------------------------------------------------------------


def estimate_global_pose(
    cloud: FusedCloud | NDArray[np.float64],
    prior: ModelPrior,
    T_prior: NDArray[np.float64],
    views: Sequence[NDArray[np.float64]],
    camera: CameraModel,
    params: GlobalParams | None = None,
    pivot_world: NDArray[np.float64] | None = None,
) -> GlobalPose:
    """Global pose of the model ``prior`` in a fused world cloud (module docstring).

    ``pivot_world``: the yaw candidates turn about this world point instead of
    the cage centre (an operator-clicked crossing, ``assist`` module).

    ``T_prior`` is the expected ``T_world_cage`` (nominal cell config or the
    last run); ``views`` are the survey camera poses (``T_world_cam``) the
    cloud was fused from, used to predict what should be visible.
    """
    p = params or GlobalParams()
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    if isinstance(cloud, FusedCloud):
        pts, vdirs = cloud.points, cloud.view_dirs
    else:
        pts, vdirs = np.asarray(cloud, float).reshape(-1, 3), None
    T_prior = np.asarray(T_prior, float)
    m, z_top = _crop(prior, pts, T_prior, p)
    pts, vdirs = pts[m], (None if vdirs is None else vdirs[m])
    if len(pts) < 200:
        return GlobalPose(
            "FAILED", T_prior, 0.0, 0.0, reason="too few points in the prior envelope"
        )
    # Voxel-downsample (with mean view directions).
    P, inv = coarse_cloud(pts, p.voxel)
    V = None
    if vdirs is not None:
        V = np.stack([np.bincount(inv, vdirs[:, j], len(P)) for j in range(3)], 1)
        V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    timings["crop"] = time.perf_counter() - t_start

    # Prior moved to the measured top height.
    T0 = T_prior.copy()
    z_model_top = transform_points(T_prior, prior.footprint())[:, 2].mean()
    T0[2, 3] += z_top - z_model_top
    center_w = transform_points(T0, prior.center())
    pivot = center_w if pivot_world is None else np.asarray(pivot_world, float)

    t = time.perf_counter()
    yaws = yaw_candidates(prior, P, T0, p)
    yaw0 = yaw_of(T0)
    starts: list[NDArray] = []
    n_side = int(np.floor(p.shift_search / p.shift_step + 1e-9))
    grid = np.arange(-n_side, n_side + 1) * p.shift_step
    for y in yaws:
        Ty = _rot_z_about(T0, y - yaw0, pivot)
        for dx in grid:
            for dy in grid:
                if np.hypot(dx, dy) > p.shift_search + 1e-9:
                    continue
                T = Ty.copy()
                T[:2, 3] += (dx, dy)
                starts.append(T)
    timings["candidates"] = time.perf_counter() - t

    # Coarse: converge every hypothesis on a subsample.
    t = time.perf_counter()
    rng = np.random.default_rng(p.seed)
    sub = rng.choice(len(P), min(p.coarse_points, len(P)), replace=False)
    Ps, Vs = P[sub], (None if V is None else V[sub])
    center_c = prior.center()
    coarse: list[Hypothesis] = []
    for T in starts:
        r = icp(prior, Ps, Vs, T, p.coarse_iters, p)
        h = Hypothesis(r.T, start=T)
        h.inlier = _inlier_ratio(prior, Ps, r.T, p.inlier_dist)
        coarse.append(h)
    coarse.sort(key=lambda h: -h.inlier)
    distinct: list[Hypothesis] = []
    for h in coarse:
        if all(
            not _same(h.T_world_cage, o.T_world_cage, center_c, p) for o in distinct
        ):
            distinct.append(h)
        if len(distinct) >= p.keep:
            break
    timings["coarse"] = time.perf_counter() - t

    # Fine: refine on the full crop and score with the empty term.
    t = time.perf_counter()
    tree = cKDTree(P)
    scored: list[Hypothesis] = []
    for h in distinct:
        r = icp(prior, P, V, h.T_world_cage, p.fine_iters, p)
        hh = Hypothesis(r.T, rms=r.rms, n_corr=r.n, start=h.start)
        hh.inlier = _inlier_ratio(prior, P, r.T, p.inlier_dist)
        hh.empty = _empty_ratio(prior, tree, r.T, views, camera, p)
        if r.n > 6:
            try:
                hh.cov = r.sigma2 * np.linalg.inv(r.H)
            except np.linalg.LinAlgError:
                hh.cov = None
        scored.append(hh)
    scored.sort(key=lambda h: -h.score)
    final: list[Hypothesis] = []
    for h in scored:
        if all(not _same(h.T_world_cage, o.T_world_cage, center_c, p) for o in final):
            final.append(h)
    timings["fine"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t_start

    best = final[0]
    runner = final[1] if len(final) > 1 else None
    margin = best.score - runner.score if runner is not None else float("inf")
    if best.score < p.min_score:
        status, reason = "AMBIGUOUS", f"score {best.score:.2f} < {p.min_score:.2f}"
    elif margin < p.min_margin:
        status, reason = "AMBIGUOUS", f"margin {margin:.2f} < {p.min_margin:.2f}"
    else:
        status, reason = "OK", ""
    return GlobalPose(
        status,
        best.T_world_cage,
        best.score,
        margin,
        reason,
        best,
        runner,
        final,
        len(P),
        timings,
    )


def _same(A: NDArray, B: NDArray, center: NDArray, p: GlobalParams) -> bool:
    d, a = pose_distance(A, B, center)
    return d < p.dedupe[0] and a < p.dedupe[1]


__all__ = [
    "GlobalPose",
    "Hypothesis",
    "estimate_global_pose",
    "icp",
    "pose_distance",
    "residuals",
    "yaw_candidates",
]
