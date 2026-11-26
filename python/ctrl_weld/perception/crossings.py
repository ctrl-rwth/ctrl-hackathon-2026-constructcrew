"""Crossings from fitted bars, and their state from the local point residual.

Pipeline (world frame, metres):

1. **Contacts.** :func:`ctrl_weld.cage.contacts.find_contacts` on the fitted
   bars with a fitting tolerance ``contact_tol`` (fitted axes are a few mm off).
   Pairs at a shallow angle (``min_angle_deg``; collinear pieces of one bar)
   are dropped and contacts closer than ``nms_dist`` are merged, keeping the
   one whose bars have the most inliers.
2. **Refinement.** The locally more curved bar is sampled densely near the
   contact and projected onto the other one; the samples within reach
   (``r_a + r_b + contact_tol``) give the mean contact direction. This puts a
   stirrup bend wrapped around a corner bar (a line contact) at the middle of
   the bend with the diagonal as normal, and changes nothing at an ordinary
   crossing of two straight bars. *Corner prior*: when the thinner bar ends
   freely just past the other bar (``corner_end_dist``; a stirrup leg whose
   bend around a corner bar was not seen, e.g. at the bottom of a beam), the
   bar is assumed to wrap the other one there: the normal is turned 45 deg
   towards the free end and the point moved onto that diagonal.
3. **Torch side** (before the corner prior). The normal is flipped to point towards the cameras that saw
   the crossing (mean ``view_dirs`` of nearby points); ``bar_ids`` are ordered
   so the normal points from bar a to bar b, as in the ground truth. With
   ``torch_side: thinner`` (default) the torch side is the side of the
   thinner bar when the radii differ by ``thinner_ratio`` (stirrups wrap longitudinal bars from
   outside): a crossing seen only from inside the cage then gets the outward
   normal, ``back_side`` and ``needs_review`` (its tie or bead would be on
   the unseen side, so the state is a guess).
4. **State** from the fused points near the contact. A point is *explained*
   if it lies within ``max(explain_margin, sigma_k * sigma(range))`` of a
   fitted bar surface (``sigma`` the depth noise prior at the point's camera
   range). In the crossing frame (``h`` = height above the contact along the
   normal):

   * **tie wire**: unexplained points above the top of bar b (the twisted
     pigtail, ``n_high``) or many unexplained points overall (``n_extra``,
     loops around the bars);
   * **weld bead**: evidence for a fillet blob on the torch side. A bead
     template (ellipsoid over the junction, sized from the two radii, see
     ``bead_*``) is compared with the points beside bar b: points on the
     template surface and off the bars count for it (``bead_hits``), points
     on bar a *inside* the template (where a bead would hide the bar) count
     against it (``bead_misses``); ``bead_score`` = (hits - misses) / (hits +
     misses);
   * neither: **open**.

   ``confidence`` grows with the margin to the deciding threshold;
   crossings with little evidence (few points near the contact) or a close
   call are flagged ``needs_review``.

The shared :class:`~ctrl_weld.cage.model.CrossingState` enum is not extended:
"unknown" is expressed by ``needs_review`` plus a low ``confidence``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ctrl_weld.cage.contacts import Contact, find_contacts
from ctrl_weld.cage.model import Bar, Crossing, CrossingState
from ctrl_weld.geometry import any_perpendicular, points_to_polyline, unit

Vec3 = NDArray[np.float64]


@dataclass
class CrossingParams:
    # contacts
    contact_tol: float = 0.004  # centreline distance allowed beyond r_a + r_b [m]
    merge_dist: float = 0.02  # merge contacts of one bar pair closer than this [m]
    include_ends: bool = False  # accept contacts at free bar ends
    min_angle_deg: float = 30.0  # min angle between the two bar tangents [deg]
    nms_dist: float = (
        0.015  # contacts of different pairs closer than this: keep one [m]
    )
    refine_radius: float = 0.03  # contact refinement window around the contact [m]
    refine_step: float = 0.001  # sample spacing along the curved bar [m]
    corner_end_dist: float = 0.012  # corner prior: free end at most r_a + r_b + this past the contact [m] (0 = off)
    # torch side
    view_radius: float = 0.03  # points within this give the seen side [m]
    torch_side: str = "thinner"  # "view": the seen side; "thinner": the thinner bar's side if radii differ enough, else the seen side
    thinner_ratio: float = 1.4  # "thinner" needs r_thick / r_thin >= this (robust to a one-size radius error) [-]
    # state: residual
    cls_radius: float = 0.035  # neighbourhood for the state residual [m]
    explain_margin: float = 0.002  # min margin around bar surfaces [m]
    sigma_a: float = 0.0002  # depth noise prior sigma = a + b z^2: floor [m]
    sigma_b: float = 0.0068  # ... growth [1/m] (D405-like, see perception.synthetic)
    sigma_k: float = 2.5  # explain margin is at least k sigma(range of the point) [-]
    behind_margin: float = 0.004  # ignore points this far below bar a's underside [m]
    high_margin: float = 0.003  # "high" point: above bar b's top by this [m]
    # state: bead template (ellipsoid in the crossing frame u ~ bar a, v, n)
    bead_center_rb: float = 0.25  # centre height above the contact [r_b]
    bead_u: tuple[float, float, float] = (
        1.0,
        0.7,
        0.0,
    )  # semi-axis along u = x0 r_b + x1 r_a + x2 [m]
    bead_v: tuple[float, float, float] = (0.0, 0.9, 0.0005)  # along v, same form [m]
    bead_n: tuple[float, float, float] = (
        0.8,
        0.0,
        0.0005,
    )  # along the normal, same form [m]
    bead_zone: float = 1.3  # consider points within this x the template [-]
    bead_surface_k: float = 1.5  # on the template: within k sigma (>= 1 mm) [-]
    bead_off_k: float = 1.0  # off the bars: farther than k sigma [-]
    # decision
    min_support: int = 40  # fewer points within view_radius: needs_review [-]
    tie_min_high: int = 10  # at least this many high points: tied [-]
    tie_min_extra: int = 20  # or at least this many unexplained points: tied [-]
    bead_min_hits: int = 14  # welded needs this many template hits [-]
    bead_min_score: float = 0.35  # ... and this bead score [-]
    review_below: float = 0.6  # confidence below this: needs_review [-]

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> CrossingParams:
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise KeyError(f"unknown crossing params: {sorted(unknown)}")
        for k in ("bead_u", "bead_v", "bead_n"):
            if k in d:
                d[k] = tuple(float(x) for x in d[k])
        return cls(**d)

    def bead_radii(self, r_a: float, r_b: float) -> NDArray[np.float64]:
        """Bead template semi-axes ``(u, v, n)`` [m] for bar radii ``r_a, r_b``."""
        return np.array(
            [
                c[0] * r_b + c[1] * r_a + c[2]
                for c in (self.bead_u, self.bead_v, self.bead_n)
            ]
        )


@dataclass
class CrossingFeatures:
    """Residual statistics at one crossing (counts of fused points)."""

    n_support: int  # points within view_radius
    n_extra: int  # unexplained points (off every bar surface)
    n_high: int  # unexplained points above bar b's top + high_margin
    bead_hits: int  # points on the bead template and off the bars
    bead_misses: int  # bar points inside the bead template
    max_height: float  # largest unexplained height above the contact point [m]

    @property
    def bead_score(self) -> float:
        n = self.bead_hits + self.bead_misses
        return (self.bead_hits - self.bead_misses) / n if n else 0.0


@dataclass
class DetectedCrossing:
    """A perceived crossing: the shared :class:`Crossing` plus perception extras.

    ``crossing.bar_ids`` refer to the fitted bars of the same detection.
    """

    crossing: Crossing
    confidence: float  # [0, 1] confidence in the state
    needs_review: bool  # little evidence, a close call or seen only from the back
    features: CrossingFeatures | None = None
    scores: dict[str, float] = field(default_factory=dict)  # per-state scores
    back_side: bool = (
        False  # the cameras saw the crossing only from behind the torch side
    )

    @property
    def state(self) -> CrossingState:
        return self.crossing.state

    @property
    def point(self) -> Vec3:
        return self.crossing.point


# --- contacts -------------------------------------------------------------------


def _angle_ok(c: Contact, min_angle_deg: float) -> bool:
    return abs(float(c.dir_a @ c.dir_b)) <= np.cos(np.radians(min_angle_deg))


def candidate_contacts(
    bars: Sequence[Bar], p: CrossingParams, weights: Sequence[float] | None = None
) -> list[Contact]:
    """Contacts between fitted bars, angle-filtered and de-duplicated.

    ``weights`` (one per bar, e.g. inlier counts) rank duplicates; the contact
    of the heavier bar pair wins.
    """
    contacts = [
        c
        for c in find_contacts(bars, p.contact_tol, p.merge_dist, p.include_ends)
        if _angle_ok(c, p.min_angle_deg)
    ]
    if not contacts:
        return []
    w = {
        b.id: float(weights[k]) if weights is not None else 1.0
        for k, b in enumerate(bars)
    }
    score = np.array([min(w[c.bar_ids[0]], w[c.bar_ids[1]]) for c in contacts])
    order = np.argsort(-score, kind="stable")
    kept: list[Contact] = []
    for k in order:
        c = contacts[k]
        if all(np.linalg.norm(c.point - o.point) > p.nms_dist for o in kept):
            kept.append(c)
    return kept


def _densify(points: NDArray[np.float64], step: float) -> NDArray[np.float64]:
    out = [points[:1]]
    for a, b in itertools.pairwise(points):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + np.outer(np.arange(1, k + 1) / k, b - a))
    return np.vstack(out)


def _local_turn(bar: Bar, point: Vec3, radius: float) -> float:
    """Total turning angle [rad] of the bar's polyline near ``point``."""
    pts = bar.points
    if len(pts) < 3:
        return 0.0
    d = np.diff(pts, axis=0)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    near = np.linalg.norm(pts[1:-1] - point, axis=1) < radius
    ang = np.arccos(np.clip(np.einsum("ij,ij->i", d[:-1], d[1:]), -1.0, 1.0))
    return float(ang[near].sum())


def refine_contact(
    point: Vec3, bar_a: Bar, bar_b: Bar, p: CrossingParams
) -> tuple[Vec3, Vec3] | None:
    """Refined ``(contact point, unit normal from a to b)`` or None (see
    module docstring, step 2)."""
    swap = _local_turn(bar_a, point, p.refine_radius) > _local_turn(
        bar_b, point, p.refine_radius
    )
    curved, straight = (bar_a, bar_b) if swap else (bar_b, bar_a)
    s = _densify(curved.points, p.refine_step)
    s = s[np.linalg.norm(s - point, axis=1) < p.refine_radius]
    if len(s) < 2:
        return None
    feet, dist, _ = points_to_polyline(s, straight.points)
    reach = bar_a.radius + bar_b.radius + p.contact_tol
    ok = (dist < reach) & (dist > 1e-9)
    if ok.sum() < 2:
        return None
    dirs = (s[ok] - feet[ok]) / dist[ok, None]
    m = dirs.mean(axis=0)
    if np.linalg.norm(m) < 1e-6:
        return None
    n = unit(m)  # from the straight bar towards the curved one
    gap = float(dist[ok].min()) - bar_a.radius - bar_b.radius
    pt = feet[ok].mean(axis=0) + n * (straight.radius + 0.5 * gap)
    return pt, (-n if swap else n)


def _free_end_past(bar: Bar, point: Vec3, max_dist: float) -> Vec3 | None:
    """Unit tangent towards a free end of ``bar`` that lies within ``max_dist``
    of ``point`` along the bar (None if there is none)."""
    pts = bar.points
    if len(pts) >= 3 and np.linalg.norm(pts[0] - pts[-1]) < 1e-9:
        return None  # closed polyline
    for end, nxt in ((pts[0], pts[1]), (pts[-1], pts[-2])):
        t = end - nxt
        if np.linalg.norm(t) < 1e-12:
            continue
        t = unit(t)
        s = float((end - point) @ t)
        if 0.0 < s <= max_dist and np.linalg.norm(end - point - s * t) < max_dist:
            return t
    return None


def corner_prior(
    point: Vec3, normal: Vec3, bar_a: Bar, bar_b: Bar, p: CrossingParams
) -> tuple[Vec3, Vec3] | None:
    """Corner prior (module docstring, step 2): ``(point, normal a -> b)`` or None."""
    if p.corner_end_dist <= 0:
        return None
    reach = bar_a.radius + bar_b.radius + p.corner_end_dist
    # The wrapping bar is strictly thinner (stirrup around a longitudinal bar).
    for wrap, other, sign in ((bar_b, bar_a, 1.0), (bar_a, bar_b, -1.0)):
        if wrap.radius >= other.radius - 1e-9:
            continue
        if _free_end_past(other, point, reach) is not None:
            continue  # both end here: an L-junction, no wrap
        t = _free_end_past(wrap, point, reach)
        if t is None:
            continue
        out = sign * normal  # from the other bar towards the wrapping bar
        diag = unit(out + t)
        foot, _, _ = points_to_polyline(point[None], other.points)
        return foot[0] + other.radius * diag, sign * diag
    return None


# --- state ----------------------------------------------------------------------


def _surface_distance(points: NDArray[np.float64], bars: Sequence[Bar]) -> NDArray:
    """Signed distance of each point to the nearest bar surface [m]."""
    best = np.full(len(points), np.inf)
    for b in bars:
        _, d, _ = points_to_polyline(points, b.points)
        best = np.minimum(best, d - b.radius)
    return best


def crossing_frame(normal: Vec3, dir_a: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    """Right-handed ``(u, v, n)`` with ``n`` the normal and ``u`` ~ bar a."""
    u = dir_a - (dir_a @ normal) * normal
    u = unit(u) if np.linalg.norm(u) > 1e-9 else any_perpendicular(normal)
    return u, np.cross(normal, u), normal


def crossing_features(
    point: Vec3,
    normal: Vec3,
    dir_a: Vec3,
    r_a: float,
    r_b: float,
    cloud: NDArray[np.float64],
    tree: cKDTree,
    bars: Sequence[Bar],
    p: CrossingParams,
    sigma: NDArray[np.float64] | None = None,
) -> CrossingFeatures:
    """Residual features at a crossing (see module docstring, step 4).

    ``normal`` points from bar a to bar b (torch side); ``bars`` are the bars
    whose surfaces explain points (normally all fitted bars near the point).
    ``sigma`` is the depth noise prior per cloud point [m] (default: the
    prior at 0.35 m for every point).
    """
    n_support = len(tree.query_ball_point(point, p.view_radius))
    idx = np.asarray(tree.query_ball_point(point, p.cls_radius), dtype=np.int64)
    empty = CrossingFeatures(n_support, 0, 0, 0, 0, 0.0)
    if len(idx) == 0:
        return empty
    q = cloud[idx]
    sig = (
        np.full(len(idx), p.sigma_a + p.sigma_b * 0.35**2)
        if sigma is None
        else sigma[idx]
    )
    u, v, n = crossing_frame(normal, dir_a)
    rel = q - point
    h = rel @ n
    keep = h > -(2 * r_a + p.behind_margin)
    q, rel, h, sig = q[keep], rel[keep], h[keep], sig[keep]
    if len(q) == 0:
        return empty
    sd = _surface_distance(q, bars)
    extra = sd > np.maximum(p.explain_margin, p.sigma_k * sig)
    high = extra & (h > 2 * r_b + p.high_margin)

    # Bead template.
    radii = p.bead_radii(r_a, r_b)
    y = np.column_stack([rel @ u, rel @ v, h - p.bead_center_rb * r_b])
    k = np.linalg.norm(y / radii, axis=1)
    ny = np.linalg.norm(y, axis=1)
    d_bead = (k - 1.0) * ny / np.maximum(k, 1e-9)  # approx. distance to the surface
    zone = (k < p.bead_zone) & (np.abs(y[:, 0]) > r_b + 0.001) & (h > -0.003)
    on_bead = np.abs(d_bead) < np.maximum(p.bead_surface_k * sig, 0.001)
    hits = zone & on_bead & (sd > p.bead_off_k * sig)
    misses = zone & (np.abs(sd) < p.bead_off_k * sig) & (k < 0.95)
    return CrossingFeatures(
        n_support=n_support,
        n_extra=int(extra.sum()),
        n_high=int(high.sum()),
        bead_hits=int(hits.sum()),
        bead_misses=int(misses.sum()),
        max_height=float(h[extra].max()) if extra.any() else 0.0,
    )


def _ramp(x: float, thr: float, width: float) -> float:
    """0.5 at ``thr``, 0 / 1 at ``thr -/+ width``."""
    return float(np.clip(0.5 + 0.5 * (x - thr) / max(width, 1e-9), 0.0, 1.0))


def classify(
    f: CrossingFeatures, p: CrossingParams
) -> tuple[CrossingState, float, dict[str, float]]:
    """State, confidence in [0, 1] and soft per-state scores from features."""
    s_tie = max(
        _ramp(f.n_high, p.tie_min_high - 0.5, p.tie_min_high),
        # Unexplained points the bead template does not explain either.
        _ramp(f.n_extra - f.bead_hits, p.tie_min_extra - 0.5, 0.5 * p.tie_min_extra),
    )
    s_bead = min(
        _ramp(f.bead_hits, p.bead_min_hits - 0.5, p.bead_min_hits),
        _ramp(f.bead_score, p.bead_min_score, 0.4),
    )
    s_open = min(1.0 - s_tie, 1.0 - s_bead)
    scores = {"open": s_open, "tied": s_tie, "welded": s_bead}
    if s_tie >= 0.5:
        state, conf = CrossingState.TIED, s_tie
    elif s_bead >= 0.5:
        state, conf = CrossingState.WELDED, min(s_bead, 1.0 - s_tie)
    else:
        state, conf = CrossingState.OPEN, s_open
    return state, float(np.clip(conf, 0.0, 1.0)), scores


# --- top level --------------------------------------------------------------------


def detect_crossings(
    bars: Sequence[Bar],
    cloud: NDArray[np.float64],
    view_dirs: NDArray[np.float64] | None = None,
    params: CrossingParams | None = None,
    weights: Sequence[float] | None = None,
    ranges: NDArray[np.float64] | None = None,
) -> list[DetectedCrossing]:
    """Crossings of fitted ``bars`` with states from the fused ``cloud``.

    ``view_dirs`` (unit vectors point -> camera, one per cloud point) orient
    the normals to the torch side; without them the contact normal is kept.
    ``ranges`` (point-camera distance [m] per cloud point) scale the explain
    margin with the depth noise prior. ``weights`` (one per bar) rank
    duplicate contacts.
    """
    p = params or CrossingParams()
    cloud = np.asarray(cloud, dtype=np.float64).reshape(-1, 3)
    tree = cKDTree(cloud) if len(cloud) else None
    sigma = None
    if ranges is not None:
        sigma = p.sigma_a + p.sigma_b * np.asarray(ranges, dtype=np.float64) ** 2
    by_id = {b.id: b for b in bars}
    out: list[DetectedCrossing] = []
    for c in candidate_contacts(bars, p, weights):
        ia, ib = c.bar_ids
        point, normal = c.point, c.normal
        ref = refine_contact(point, by_id[ia], by_id[ib], p)
        if ref is not None:
            point, normal = ref
        dir_a, dir_b = c.dir_a, c.dir_b
        if view_dirs is not None and tree is not None:
            near = tree.query_ball_point(point, p.view_radius)
            if near and float(view_dirs[near].mean(axis=0) @ normal) < 0:
                normal = -normal
                ia, ib, dir_a, dir_b = ib, ia, dir_b, dir_a
        back = False
        if (
            p.torch_side == "thinner"
            and by_id[ib].radius >= p.thinner_ratio * by_id[ia].radius
        ):
            # The thinner bar (stirrup) is outside: torch side is behind the view.
            normal, back = -normal, True
            ia, ib, dir_a, dir_b = ib, ia, dir_b, dir_a
        cor = corner_prior(point, normal, by_id[ia], by_id[ib], p)
        if cor is not None:
            point, normal = cor
        ra, rb = by_id[ia].radius, by_id[ib].radius
        feats: CrossingFeatures | None = None
        state, conf, scores = CrossingState.OPEN, 0.0, {}
        if tree is not None:
            local = [
                b
                for b in bars
                if points_to_polyline(point[None], b.points)[1][0]
                < b.radius + p.cls_radius + 0.01
            ]
            feats = crossing_features(
                point, normal, dir_a, ra, rb, cloud, tree, local, p, sigma
            )
            state, conf, scores = classify(feats, p)
        review = (
            back
            or feats is None
            or conf < p.review_below
            or feats.n_support < p.min_support
        )
        cr = Crossing(len(out), (ia, ib), point, dir_a, dir_b, unit(normal), state)
        out.append(DetectedCrossing(cr, conf, bool(review), feats, scores, back))
    return out


__all__ = [
    "CrossingFeatures",
    "CrossingParams",
    "DetectedCrossing",
    "candidate_contacts",
    "classify",
    "corner_prior",
    "crossing_features",
    "crossing_frame",
    "detect_crossings",
    "refine_contact",
]
