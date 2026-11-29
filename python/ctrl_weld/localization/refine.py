"""Per-crossing refinement: measure the two real bars at each model crossing.

Plan section 3.2. The global pose only places a **search window**; every
output position comes from the cloud. For a model crossing ``c`` with bars
``a`` (inner) and ``b`` (outer):

1. **Prior frame** in world: ``p0`` (crossing point), ``u`` = bar a tangent,
   ``v = n x u`` (about bar b), ``n`` = crossing normal (torch side).
2. **Window:** cloud points with ``|x|, |y| <= window`` and ``|z| <=
   normal_window`` in that frame.
3. **Bar points by direction:** per-point PCA direction ``e1``; a point
   belongs to bar a if ``|e1 . u| >= direction_cos`` and it lies within
   ``lateral`` of the prior axis of a (``|y| <=``); bar b likewise with ``v``
   and ``x``. Hand-placed bars are off by up to centimetres, so the lateral
   window is wide; the direction test keeps the other bar and the tie wire
   out. Each set is re-centred on its median lateral offset and cut to a
   ``tube`` around it.
4. **Arms:** the central ``+-exclude`` around the rough crossing (ties,
   wire, the other bar) is left out; the rest of each bar is split into its
   two arms. A bar with an arm of at least ``arm_min_points`` points counts
   that arm as seen.
5. **Cylinder fit** per bar over both arms (ray-aware, radius fixed to the
   model, :func:`ctrl_weld.perception.bars.fit_cylinder`).
6. **Crossing:** closest points of the two axes; ``point`` = midpoint between
   the two bar surfaces on that line (the ``Crossing.point`` convention),
   ``gap`` = axis distance - r_a - r_b, normal = ``d_a x d_b`` oriented like
   the prior normal; ``shift`` = in-plane distance from ``p0``.
7. **Gates** (OK / REVIEW / SKIP with a reason): points and arms, cylinder RMS,
   direction change against the prior, angle between the bars, shift, gap
   against ``gap_limit``, and "bar missing" when one bar has (almost) no
   points while the other is well seen.
8. **Neighbour consistency:** a crossing whose fitted axis of a bar deviates
   by more than ``neighbour_lateral`` from the line through the same bar's
   fitted axes at the two neighbouring crossings drops from OK to REVIEW
   (a fit that locked onto a tie wire or the other layer).

Frames: world = robot base. Units: m, rad (``_deg`` keys in degrees).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ctrl_weld.cage.model import Cage, Crossing
from ctrl_weld.geometry import transform_points, transform_vectors, unit
from ctrl_weld.localization.params import RefineParams
from ctrl_weld.perception.bars import fit_cylinder, local_pca
from ctrl_weld.perception.fusion import FusedCloud

OK, REVIEW, SKIP = "OK", "REVIEW", "SKIP"
_RANK = {OK: 0, REVIEW: 1, SKIP: 2}


@dataclass
class BarFit:
    n_points: int = 0
    arms: int = 0  # arms with >= arm_min_points points (0..2)
    point: NDArray[np.float64] | None = None  # axis point near the crossing, world
    direction: NDArray[np.float64] | None = None  # unit, world
    rms: float = np.inf  # m


@dataclass
class RefinedCrossing:
    model_id: int
    bar_ids: tuple[int, int]
    status: str  # OK | REVIEW | SKIP
    reasons: list[str] = field(default_factory=list)
    prior_point: NDArray[np.float64] | None = None  # world
    point: NDArray[np.float64] | None = None  # measured, world
    dir_a: NDArray[np.float64] | None = None
    dir_b: NDArray[np.float64] | None = None
    normal: NDArray[np.float64] | None = None
    gap: float = float("nan")  # m
    shift: float = float("nan")  # m, in-plane |point - prior_point|
    rms: float = float("nan")  # m, worse of the two bar fits
    fit_a: BarFit = field(default_factory=BarFit)
    fit_b: BarFit = field(default_factory=BarFit)

    @property
    def reason(self) -> str:
        return ", ".join(self.reasons)

    @property
    def arms(self) -> int:
        return self.fit_a.arms + self.fit_b.arms

    def demote(self, status: str, reason: str) -> None:
        if _RANK[status] > _RANK[self.status]:
            self.status = status
        self.reasons.append(reason)

    def as_crossing(self, state=None) -> Crossing:
        c = Crossing(
            self.model_id,
            self.bar_ids,
            self.point,
            self.dir_a,
            self.dir_b,
            self.normal,
        )
        if state is not None:
            c.state = state
        return c


def _fit_bar(
    P: NDArray,
    V: NDArray | None,
    along: NDArray,
    center: NDArray,
    radius: float,
    p: RefineParams,
    rng: np.random.Generator,
) -> BarFit:
    """Fit one bar from its candidate points (world); ``along`` = signed
    coordinate of each point along the bar from the rough crossing."""
    f = BarFit()
    keep = (np.abs(along) >= p.exclude) & (np.abs(along) <= p.window)
    f.n_points = int(keep.sum())
    f.arms = int((along[keep] < 0).sum() >= p.arm_min_points) + int(
        (along[keep] > 0).sum() >= p.arm_min_points
    )
    if f.n_points < max(p.arm_min_points, 8):
        return f
    Q = P[keep]
    vt = np.linalg.svd(Q - Q.mean(axis=0), full_matrices=False)[2]
    d0 = vt[0]
    c0 = center
    c, d, _, rms = fit_cylinder(
        Q,
        c0,
        d0,
        radius,
        fixed_radius=radius,
        f_scale=p.huber,
        rng=rng,
        view_dirs=None if V is None else V[keep],
    )
    f.point, f.direction, f.rms = c, unit(d), rms
    return f


def _axes_crossing(fa: BarFit, fb: BarFit, ra: float, rb: float, n_prior: NDArray):
    """Point between the surfaces, gap, normal from two fitted axes."""
    da, db = fa.direction, fb.direction
    w0 = fa.point - fb.point
    a, b, c = da @ da, da @ db, db @ db
    d, e = da @ w0, db @ w0
    den = a * c - b * b
    s = (b * e - c * d) / den if abs(den) > 1e-12 else 0.0
    t = (a * e - b * d) / den if abs(den) > 1e-12 else 0.0
    pa = fa.point + s * da
    pb = fb.point + t * db
    nrm = unit(np.cross(da, db))
    if nrm @ n_prior < 0:
        nrm = -nrm
    dist = float((pb - pa) @ nrm)  # signed: positive if b is on the torch side of a
    gap = dist - ra - rb
    point = pa + nrm * (ra + 0.5 * gap)
    return point, gap, nrm


def refine_crossings(
    cloud: FusedCloud | NDArray[np.float64],
    model: Cage,
    T_world_cage: NDArray[np.float64],
    params: RefineParams | None = None,
    crossing_ids: Sequence[int] | None = None,
) -> list[RefinedCrossing]:
    """Measure the crossings of ``model`` (all, or ``crossing_ids``) in ``cloud``."""
    p = params or RefineParams()
    if isinstance(cloud, FusedCloud):
        pts, vdirs = cloud.points, cloud.view_dirs
    else:
        pts, vdirs = np.asarray(cloud, float).reshape(-1, 3), None
    tree = cKDTree(pts) if len(pts) else None
    rng = np.random.default_rng(p.seed)
    bars = {b.id: b for b in model.bars}
    wanted = None if crossing_ids is None else {int(i) for i in crossing_ids}
    todo = [c for c in model.crossings if wanted is None or c.id in wanted]
    out: list[RefinedCrossing] = []
    for c in todo:
        ra, rb = bars[c.bar_ids[0]].radius, bars[c.bar_ids[1]].radius
        p0 = transform_points(T_world_cage, c.point)
        n = unit(transform_vectors(T_world_cage, c.normal))
        u = transform_vectors(T_world_cage, c.dir_a)
        u = unit(u - (u @ n) * n)
        v = np.cross(n, u)
        db_prior = unit(transform_vectors(T_world_cage, c.dir_b))
        rc = RefinedCrossing(int(c.id), c.bar_ids, OK, prior_point=p0)
        if tree is None:
            rc.status, rc.reasons = SKIP, ["not seen"]
            out.append(rc)
            continue
        idx = tree.query_ball_point(p0, np.sqrt(2.0) * p.window + p.normal_window)
        idx = np.asarray(idx, dtype=np.int64)
        W = pts[idx] - p0
        x, y, z = W @ u, W @ v, W @ n
        m = (np.abs(x) <= p.window) & (np.abs(y) <= p.window)
        m &= np.abs(z) <= p.normal_window
        idx, x, y, z = idx[m], x[m], y[m], z[m]
        if len(idx) < 2 * p.arm_min_points:
            rc.status, rc.reasons = SKIP, ["not seen"]
            out.append(rc)
            continue
        P = pts[idx]
        V = None if vdirs is None else vdirs[idx]
        e1, lin = local_pca(P, p.direction_radius, 20)
        lin_ok = lin > 0.5
        cand_a = lin_ok & (np.abs(e1 @ u) >= p.direction_cos) & (np.abs(y) <= p.lateral)
        cand_b = lin_ok & (np.abs(e1 @ v) >= p.direction_cos) & (np.abs(x) <= p.lateral)
        # Re-centre on the median lateral offset (hand-placed bars) and cut a tube.
        ya = float(np.median(y[cand_a])) if cand_a.any() else 0.0
        xb = float(np.median(x[cand_b])) if cand_b.any() else 0.0
        in_a = (np.abs(y - ya) <= p.tube) & (np.abs(z + ra) <= p.tube)
        in_b = (np.abs(x - xb) <= p.tube) & (np.abs(z - rb) <= p.tube)
        in_a &= np.abs(e1 @ u) >= p.direction_cos
        in_b &= np.abs(e1 @ v) >= p.direction_cos
        center = p0 + xb * u + ya * v
        fa = _fit_bar(
            P[in_a],
            None if V is None else V[in_a],
            x[in_a] - xb,
            center - ra * n,
            ra,
            p,
            rng,
        )
        fb = _fit_bar(
            P[in_b],
            None if V is None else V[in_b],
            y[in_b] - ya,
            center + rb * n,
            rb,
            p,
            rng,
        )
        rc.fit_a, rc.fit_b = fa, fb

        if fa.direction is None or fb.direction is None:
            seen = fb if fa.direction is None else fa
            if seen.direction is not None and seen.arms == 2:
                rc.status, rc.reasons = SKIP, ["bar missing"]
            else:
                rc.status, rc.reasons = SKIP, ["not seen"]
            out.append(rc)
            continue
        da = fa.direction if fa.direction @ u >= 0 else -fa.direction
        db = fb.direction if fb.direction @ db_prior >= 0 else -fb.direction
        rc.dir_a, rc.dir_b = da, db
        rc.point, rc.gap, rc.normal = _axes_crossing(fa, fb, ra, rb, n)
        d_in = rc.point - p0
        rc.shift = float(np.linalg.norm(d_in - (d_in @ n) * n))
        rc.rms = max(fa.rms, fb.rms)

        # --- gates
        arms = fa.arms + fb.arms
        if (
            arms < p.min_arms_review
            or min(fa.n_points, fb.n_points) < p.min_points_review
        ):
            rc.demote(
                SKIP, f"too few points ({fa.n_points}/{fb.n_points}, {arms} arms)"
            )
        elif arms < p.min_arms_ok or min(fa.n_points, fb.n_points) < p.min_points_ok:
            rc.demote(REVIEW, f"few points ({fa.n_points}/{fb.n_points}, {arms} arms)")
        if rc.rms > p.rms_review:
            rc.demote(SKIP, f"fit rms {rc.rms * 1e3:.1f} mm")
        elif rc.rms > p.rms_ok:
            rc.demote(REVIEW, f"fit rms {rc.rms * 1e3:.1f} mm")
        dev = max(
            np.degrees(np.arccos(min(1.0, abs(da @ u)))),
            np.degrees(np.arccos(min(1.0, abs(db @ db_prior)))),
        )
        if dev > p.direction_review_deg:
            rc.demote(SKIP, f"direction off {dev:.0f} deg")
        elif dev > p.direction_ok_deg:
            rc.demote(REVIEW, f"direction off {dev:.0f} deg")
        between = float(np.degrees(np.arccos(min(1.0, abs(da @ db)))))  # 0..90
        if between < p.bar_angle_review_deg:
            rc.demote(SKIP, f"bar angle {between:.0f} deg")
        elif between < p.bar_angle_ok_deg:
            rc.demote(REVIEW, f"bar angle {between:.0f} deg")
        if rc.shift > p.shift_review:
            rc.demote(SKIP, f"shift {rc.shift * 1e3:.0f} mm (wrong bar?)")
        elif rc.shift > p.shift_ok:
            rc.demote(REVIEW, f"shift {rc.shift * 1e3:.0f} mm")
        if p.gap_limit > 0 and rc.gap > p.gap_limit:  # gap_limit <= 0: check off
            rc.demote(SKIP, f"gap {rc.gap * 1e3:.1f} mm")
        out.append(rc)
    _neighbour_check(out, model, p)
    return out


def _neighbour_check(res: list[RefinedCrossing], model: Cage, p: RefineParams) -> None:
    """Step 8 of the module docstring (in place)."""
    by_id = {r.model_id: r for r in res}
    cmap = {c.id: c for c in model.crossings}
    on_bar: dict[int, list[int]] = {}
    for c in model.crossings:
        for b in c.bar_ids:
            on_bar.setdefault(b, []).append(c.id)
    for r in res:
        if r.status != OK:
            continue
        c = cmap[r.model_id]
        for k, bar in enumerate(c.bar_ids):
            t = c.dir_a if k == 0 else c.dir_b
            mine = r.fit_a if k == 0 else r.fit_b
            # Nearest crossings on the same bar, one each side, along the tangent.
            best = {-1: None, 1: None}
            for oid in on_bar.get(bar, []):
                if oid == c.id or oid not in by_id:
                    continue
                o = cmap[oid]
                d = o.point - c.point
                s = float(d @ t)
                if np.linalg.norm(d - s * t) > 0.01 or abs(s) > p.neighbour_max_dist:
                    continue
                side = 1 if s > 0 else -1
                if best[side] is None or abs(s) < best[side][0]:
                    best[side] = (abs(s), oid)
            if best[-1] is None or best[1] is None:
                continue
            fits = []
            for side in (-1, 1):
                rr = by_id[best[side][1]]
                if rr.status == SKIP:
                    break
                fits.append(rr.fit_a if rr.bar_ids[0] == bar else rr.fit_b)
            if len(fits) != 2 or any(f.point is None for f in fits):
                continue
            q0, q1 = fits[0].point, fits[1].point
            d = unit(q1 - q0)
            w = mine.point - q0
            lat = float(np.linalg.norm(w - (w @ d) * d))
            if lat > p.neighbour_lateral:
                r.demote(REVIEW, f"neighbour mismatch {lat * 1e3:.1f} mm")
                break


__all__ = ["OK", "REVIEW", "SKIP", "BarFit", "RefinedCrossing", "refine_crossings"]
