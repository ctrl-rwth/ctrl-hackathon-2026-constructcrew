"""Pure 3D geometry helpers shared by the cage generator and perception.

Conventions: metres, radians, numpy float64 arrays. Points are (3,) or (N, 3).
Homogeneous transforms are 4x4 ``T_a_b`` mapping points from frame b to frame a.
Roll-pitch-yaw follows the URDF convention: ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``
(fixed axes x, y, z applied in that order).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vec3 = NDArray[np.float64]
_EPS = 1e-12


# --- vectors ---------------------------------------------------------------


def unit(v: ArrayLike) -> Vec3:
    """Return ``v`` scaled to unit length. Raises on a (near) zero vector."""
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < _EPS:
        raise ValueError("cannot normalize a zero-length vector")
    return a / n


def any_perpendicular(v: ArrayLike) -> Vec3:
    """A unit vector perpendicular to ``v`` (deterministic choice)."""
    a = unit(v)
    # Cross with the world axis least aligned with v.
    helper = np.zeros(3)
    helper[int(np.argmin(np.abs(a)))] = 1.0
    return unit(np.cross(a, helper))


def orthonormal_basis(n: ArrayLike) -> tuple[Vec3, Vec3, Vec3]:
    """Right-handed orthonormal basis ``(u, v, w)`` with ``w`` along ``n``."""
    w = unit(n)
    u = any_perpendicular(w)
    v = np.cross(w, u)
    return u, v, w


def rotation_about_axis(axis: ArrayLike, angle: float) -> NDArray[np.float64]:
    """3x3 rotation matrix for ``angle`` [rad] about ``axis`` (Rodrigues)."""
    k = unit(axis)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * (kx @ kx)


# --- transforms ------------------------------------------------------------


def rpy_to_matrix(rpy: ArrayLike) -> NDArray[np.float64]:
    """3x3 rotation from roll, pitch, yaw [rad] (URDF convention)."""
    r, p, y = (float(a) for a in np.asarray(rpy, dtype=np.float64).reshape(3))
    cr, sr, cp, sp, cy, sy = (
        np.cos(r),
        np.sin(r),
        np.cos(p),
        np.sin(p),
        np.cos(y),
        np.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def matrix_to_rpy(R: ArrayLike) -> Vec3:
    """Inverse of :func:`rpy_to_matrix` (pitch in [-pi/2, pi/2])."""
    m = np.asarray(R, dtype=np.float64)
    pitch = float(np.arcsin(np.clip(-m[2, 0], -1.0, 1.0)))
    if abs(np.cos(pitch)) > 1e-9:
        roll = float(np.arctan2(m[2, 1], m[2, 2]))
        yaw = float(np.arctan2(m[1, 0], m[0, 0]))
    else:  # gimbal lock: put everything into yaw
        roll = 0.0
        yaw = float(np.arctan2(-m[0, 1], m[1, 1]))
    return np.array([roll, pitch, yaw])


def transform_from_xyz_rpy(xyz: ArrayLike, rpy: ArrayLike) -> NDArray[np.float64]:
    """4x4 homogeneous transform from a translation [m] and rpy [rad]."""
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(rpy)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64).reshape(3)
    return T


def invert_transform(T: ArrayLike) -> NDArray[np.float64]:
    """Inverse of a rigid 4x4 transform."""
    m = np.asarray(T, dtype=np.float64)
    R, t = m[:3, :3], m[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def transform_points(T: ArrayLike, points: ArrayLike) -> NDArray[np.float64]:
    """Apply a 4x4 transform to points of shape (3,) or (N, 3)."""
    m = np.asarray(T, dtype=np.float64)
    p = np.asarray(points, dtype=np.float64)
    return p @ m[:3, :3].T + m[:3, 3]


def transform_vectors(T: ArrayLike, vectors: ArrayLike) -> NDArray[np.float64]:
    """Rotate direction vectors of shape (3,) or (N, 3) (no translation)."""
    m = np.asarray(T, dtype=np.float64)
    return np.asarray(vectors, dtype=np.float64) @ m[:3, :3].T


# --- segments --------------------------------------------------------------


@dataclass(frozen=True)
class SegmentClosest:
    """Closest points ``p = p0 + s (p1 - p0)`` and ``q = q0 + t (q1 - q0)``."""

    s: float
    t: float
    p: Vec3
    q: Vec3
    distance: float


def _clamp01(x: float) -> float:
    return min(1.0, max(0.0, x))


def closest_point_on_segment(
    point: ArrayLike, a: ArrayLike, b: ArrayLike
) -> tuple[float, Vec3]:
    """Parameter ``t`` in [0, 1] and the point on segment ``ab`` closest to ``point``."""
    p, a_, b_ = (np.asarray(x, dtype=np.float64) for x in (point, a, b))
    d = b_ - a_
    dd = float(d @ d)
    t = 0.0 if dd < _EPS**2 else _clamp01(float((p - a_) @ d) / dd)
    return t, a_ + t * d


def closest_points_segments(
    p0: ArrayLike, p1: ArrayLike, q0: ArrayLike, q1: ArrayLike
) -> SegmentClosest:
    """Closest points between segments ``p0p1`` and ``q0q1``.

    Handles degenerate (point) segments and parallel segments. For parallel,
    overlapping segments the middle of the overlap is returned, so the result
    is stable and symmetric instead of snapping to an arbitrary endpoint.
    Based on Ericson, *Real-Time Collision Detection*, sec. 5.1.9.
    """
    P0, P1, Q0, Q1 = (np.asarray(x, dtype=np.float64) for x in (p0, p1, q0, q1))
    d1, d2, r = P1 - P0, Q1 - Q0, P0 - Q0
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    eps = _EPS**2
    if a <= eps and e <= eps:
        s = t = 0.0
    elif a <= eps:
        s, t = 0.0, _clamp01(f / e)
    else:
        c = float(d1 @ r)
        if e <= eps:
            s, t = _clamp01(-c / a), 0.0
        else:
            b = float(d1 @ d2)
            denom = a * e - b * b
            if denom > 1e-12 * a * e:
                s = _clamp01((b * f - c * e) / denom)
            else:
                # Parallel: take the middle of the overlap of q projected on p.
                sa, sb = -c / a, (b - c) / a
                lo, hi = max(0.0, min(sa, sb)), min(1.0, max(sa, sb))
                s = 0.5 * (lo + hi) if lo <= hi else _clamp01(0.5 * (sa + sb))
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, _clamp01(-c / a)
            elif t > 1.0:
                t, s = 1.0, _clamp01((b - c) / a)
    p = P0 + s * d1
    q = Q0 + t * d2
    return SegmentClosest(s, t, p, q, float(np.linalg.norm(p - q)))


# --- polylines -------------------------------------------------------------


def polyline_segments(
    points: ArrayLike,
) -> Iterator[tuple[int, Vec3, Vec3]]:
    """Yield ``(index, start, end)`` for each segment of an (N, 3) polyline."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    for i in range(len(pts) - 1):
        yield i, pts[i], pts[i + 1]


def polyline_length(points: ArrayLike) -> float:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def is_closed(points: ArrayLike, tol: float = 1e-9) -> bool:
    """True if the polyline's first and last points coincide."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return len(pts) > 2 and float(np.linalg.norm(pts[0] - pts[-1])) <= tol


def polyline_closest_point(
    points: ArrayLike, point: ArrayLike
) -> tuple[int, float, Vec3, float]:
    """Closest point on a polyline: ``(segment index, t, point, distance)``."""
    p = np.asarray(point, dtype=np.float64)
    best: tuple[int, float, Vec3, float] | None = None
    for i, a, b in polyline_segments(points):
        t, c = closest_point_on_segment(p, a, b)
        d = float(np.linalg.norm(c - p))
        if best is None or d < best[3]:
            best = (i, t, c, d)
    assert best is not None
    return best


def points_to_polyline(
    points: ArrayLike, polyline: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]]:
    """Vectorised closest points on a polyline for many query points.

    Returns ``(foot (N, 3), distance (N,), segment index (N,))``.
    """
    q = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pl = np.asarray(polyline, dtype=np.float64).reshape(-1, 3)
    a, d = pl[:-1], np.diff(pl, axis=0)  # (S, 3)
    dd = np.einsum("ij,ij->i", d, d)
    rel = q[:, None, :] - a[None, :, :]  # (N, S, 3)
    t = np.einsum("nsj,sj->ns", rel, d) / np.where(dd > _EPS**2, dd, 1.0)
    t = np.clip(np.where(dd > _EPS**2, t, 0.0), 0.0, 1.0)
    feet = a[None, :, :] + t[..., None] * d[None, :, :]
    dist = np.linalg.norm(q[:, None, :] - feet, axis=2)
    seg = np.argmin(dist, axis=1)
    idx = np.arange(len(q))
    return feet[idx, seg], dist[idx, seg], seg


def polyline_tangent(
    points: ArrayLike, segment: int, t: float, joint_tol: float = 1e-9
) -> Vec3:
    """Unit tangent at parameter ``t`` of ``segment``.

    At an interior joint (``t`` at 0 or 1) the directions of both adjacent
    segments are averaged; closed polylines wrap around.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n_seg = len(pts) - 1
    closed = is_closed(pts)

    def seg_dir(i: int) -> Vec3:
        return unit(pts[i + 1] - pts[i])

    d = seg_dir(segment)
    neighbour: int | None = None
    if t <= joint_tol:
        neighbour = segment - 1 if segment > 0 else (n_seg - 1 if closed else None)
    elif t >= 1.0 - joint_tol:
        neighbour = segment + 1 if segment < n_seg - 1 else (0 if closed else None)
    if neighbour is not None:
        avg = d + seg_dir(neighbour)
        if float(np.linalg.norm(avg)) > 1e-9:
            return unit(avg)
    return d


def tangent_at(points: ArrayLike, point: ArrayLike) -> Vec3:
    """Unit tangent of the polyline at the location closest to ``point``."""
    i, t, _, _ = polyline_closest_point(points, point)
    return polyline_tangent(points, i, t)


def aabb(points: Sequence[ArrayLike] | ArrayLike, pad: float = 0.0) -> NDArray:
    """Axis-aligned bounding box ``[[min xyz], [max xyz]]`` padded by ``pad``."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return np.stack([pts.min(axis=0) - pad, pts.max(axis=0) + pad])
