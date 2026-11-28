"""Bar crossings from bar geometry alone (models without crossing markers).

The organizers' GLB marks every crossing with a sphere, but an IFC file or a
bar-only STL has just the bars. A crossing is then a place where two bar
centrelines come within ``r_a + r_b + tol`` of each other at an angle of at
least ``min_angle_deg`` (parallel laps and a bar touching itself are not
crossings).

One bar pair can cross more than once: on ST1000 a C-shaped bar crosses every
transverse bar once in the top and once in the bottom layer. Hits of one pair
are therefore clustered in space (``merge_dist``), and each cluster gives one
crossing (the closest segment pair of the cluster). Clustering in space also
merges the double contact at a stirrup's hook lap (two legs side by side).

Output: the midpoint of the two centreline closest points per crossing, in
the frame of the input polylines [m]. ``importer.build_model_cage`` turns those
points into :class:`~ctrl_weld.cage.model.Crossing` frames, the same way as for
the GLB spheres. Points are sorted (rounded to 0.1 mm) so the numbering is
stable for the same input.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.geometry import closest_points_segments

DEFAULT_MIN_ANGLE_DEG = 30.0  # [deg] smaller angles are laps, not crossings


def _cum_length(points: NDArray[np.float64]) -> NDArray[np.float64]:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _merge_hits(
    hits: list[tuple[float, float, NDArray[np.float64]]], merge: float
) -> list[NDArray[np.float64]]:
    """One point per spatial cluster (single linkage within ``merge`` [m]).

    Clustering is in space, not along the bar: at a closed stirrup's lap the
    two overlapping hook legs lie side by side (one bar diameter apart) and a
    cross bar touches both. That is one physical crossing, but the two hits
    are far apart along the bar. The kept hit is the closest contact, ties
    broken by arc length (deterministic).
    """
    n = len(hits)
    pts = np.array([h[2] for h in hits])
    label = list(range(n))

    def root(i: int) -> int:
        while label[i] != i:
            label[i] = label[label[i]]
            i = label[i]
        return i

    for i in range(n):
        d = np.linalg.norm(pts[i + 1 :] - pts[i], axis=1)
        for j in np.flatnonzero(d <= merge) + i + 1:
            label[root(int(j))] = root(i)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return [
        hits[min(g, key=lambda k: (round(hits[k][1], 6), hits[k][0]))][2]
        for g in groups.values()
    ]


def find_crossing_points(
    polylines: Sequence[NDArray[np.float64]],
    radii: Sequence[float],
    *,
    tol: float = 0.005,
    min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG,
    merge_dist: float | None = None,
) -> NDArray[np.float64]:
    """Crossing points (M, 3) of bar centrelines [m].

    ``tol`` [m]: max centreline distance - (r_a + r_b) for a contact.
    ``merge_dist`` [m]: hits of one bar pair closer than this in space are one
    crossing (default: 4 * (r_a + r_b), well below any bar pitch).
    """
    pls = [np.asarray(p, dtype=np.float64).reshape(-1, 3) for p in polylines]
    if len(pls) != len(radii):
        raise ValueError("one radius per polyline")
    cos_max = float(np.cos(np.radians(min_angle_deg)))
    lo = [p.min(axis=0) - r for p, r in zip(pls, radii, strict=True)]
    hi = [p.max(axis=0) + r for p, r in zip(pls, radii, strict=True)]
    cum = [_cum_length(p) for p in pls]
    out: list[NDArray[np.float64]] = []
    for ia in range(len(pls)):
        for ib in range(ia + 1, len(pls)):
            reach = float(radii[ia] + radii[ib])
            if np.any(lo[ia] > hi[ib] + tol) or np.any(lo[ib] > hi[ia] + tol):
                continue
            a, b = pls[ia], pls[ib]
            hits: list[tuple[float, float, NDArray[np.float64]]] = []  # (s_a, d, mid)
            for sa in range(len(a) - 1):
                a0, a1 = a[sa], a[sa + 1]
                da = a1 - a0
                la = float(np.linalg.norm(da))
                if la <= 0:
                    continue
                for sb in range(len(b) - 1):
                    b0, b1 = b[sb], b[sb + 1]
                    db = b1 - b0
                    lb = float(np.linalg.norm(db))
                    if lb <= 0:
                        continue
                    if abs(float(da @ db)) / (la * lb) > cos_max:
                        continue  # (nearly) parallel: lap or same direction
                    r = closest_points_segments(a0, a1, b0, b1)
                    if r.distance - reach > tol:
                        continue
                    s_along = cum[ia][sa] + r.s * la
                    hits.append((s_along, r.distance, 0.5 * (r.p + r.q)))
            if not hits:
                continue
            merge = merge_dist if merge_dist is not None else 4.0 * reach
            out.extend(_merge_hits(hits, merge))
    if not out:
        return np.zeros((0, 3))
    pts = np.array(out)
    order = np.lexsort(np.round(pts, 4).T[::-1])  # x, then y, then z
    return pts[order]


__all__ = ["DEFAULT_MIN_ANGLE_DEG", "find_crossing_points"]
