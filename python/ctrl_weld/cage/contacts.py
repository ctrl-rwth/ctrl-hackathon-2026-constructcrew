"""Bar-bar contact detection on polyline bars.

Used to validate generator ground truth, and later by perception to turn fitted
cylinders into crossings. Brute force over segment pairs of different bars with
an AABB prefilter; fine for cages of a few hundred segments.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.model import Bar
from ctrl_weld.geometry import (
    aabb,
    any_perpendicular,
    closest_points_segments,
    is_closed,
    polyline_tangent,
    unit,
)

Vec3 = NDArray[np.float64]


@dataclass(frozen=True)
class Contact:
    """A contact between bars ``bar_ids[0]`` (a) and ``bar_ids[1]`` (b).

    ``point`` is the midpoint between the two surface points on the line
    connecting the closest centreline points. ``normal`` is the unit vector
    from a's centreline towards b's (the normal of the plane of the two bars
    for crossing bars); its sign is geometric, not "torch side".
    ``gap`` = centreline distance - (r_a + r_b) [m]; negative = interpenetration.
    """

    bar_ids: tuple[int, int]
    segments: tuple[int, int]  # segment indices on bar a, bar b
    point: Vec3
    dir_a: Vec3
    dir_b: Vec3
    normal: Vec3
    gap: float


@dataclass(frozen=True)
class _Candidate:
    i: int  # index of bar a in the input list
    j: int
    seg_a: int
    seg_b: int
    s: float
    t: float
    p: Vec3  # closest point on a's centreline
    q: Vec3  # closest point on b's centreline
    distance: float


def _at_free_end(bar: Bar, seg: int, param: float, eps: float = 1e-9) -> bool:
    """True if (seg, param) is the start or end point of an open polyline."""
    if is_closed(bar.points):
        return False
    n_seg = len(bar.points) - 1
    return (seg == 0 and param <= eps) or (seg == n_seg - 1 and param >= 1.0 - eps)


def _cluster(cands: list[_Candidate], merge_dist: float) -> list[list[_Candidate]]:
    """Single-linkage clusters of candidates whose contact points are close."""
    n = len(cands)
    parent = list(range(n))

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    mids = [0.5 * (c.p + c.q) for c in cands]
    for a in range(n):
        for b in range(a + 1, n):
            if float(np.linalg.norm(mids[a] - mids[b])) <= merge_dist:
                parent[find(a)] = find(b)
    groups: dict[int, list[_Candidate]] = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(cands[k])
    return list(groups.values())


def _representative(group: list[_Candidate]) -> _Candidate:
    """The member nearest the cluster centroid (the middle of a line contact)."""
    if len(group) == 1:
        return group[0]
    mids = np.array([0.5 * (c.p + c.q) for c in group])
    centroid = mids.mean(axis=0)
    d = np.linalg.norm(mids - centroid, axis=1)
    # Ties (symmetric contacts) are broken by the smallest gap, then by order.
    order = sorted(
        range(len(group)), key=lambda k: (round(d[k], 12), group[k].distance)
    )
    return group[order[0]]


def find_contacts(
    bars: Sequence[Bar],
    tol: float = 1e-4,
    merge_dist: float | None = None,
    include_ends: bool = False,
) -> list[Contact]:
    """All contacts between different bars.

    A segment pair is a contact if its centreline distance is at most
    ``r_a + r_b + tol`` and the closest points do not lie at a free end of
    either bar (unless ``include_ends``). Contacts on the same bar pair whose
    points are within ``merge_dist`` (default: the larger bar diameter) are
    merged with single linkage, so a bend joint or a bar nested in a stirrup
    bend (line contact) yields one contact at the middle of the touching zone.

    Results are sorted by bar pair, then by position along bar a.
    """
    segs: list[tuple[int, int, Vec3, Vec3, NDArray]] = []  # (bar idx, seg, p0, p1, box)
    for i, bar in enumerate(bars):
        for k in range(len(bar.points) - 1):
            p0, p1 = bar.points[k], bar.points[k + 1]
            segs.append((i, k, p0, p1, aabb([p0, p1], pad=bar.radius + 0.5 * tol)))

    per_pair: dict[tuple[int, int], list[_Candidate]] = {}
    for x in range(len(segs)):
        i, ka, a0, a1, box_a = segs[x]
        for y in range(x + 1, len(segs)):
            j, kb, b0, b1, box_b = segs[y]
            if i == j:
                continue
            if np.any(box_a[1] < box_b[0]) or np.any(box_b[1] < box_a[0]):
                continue
            ba, bb = bars[i], bars[j]
            r = closest_points_segments(a0, a1, b0, b1)
            if r.distance > ba.radius + bb.radius + tol:
                continue
            if not include_ends and (
                _at_free_end(ba, ka, r.s) or _at_free_end(bb, kb, r.t)
            ):
                continue
            key = (min(i, j), max(i, j))
            if i < j:
                cand = _Candidate(i, j, ka, kb, r.s, r.t, r.p, r.q, r.distance)
            else:
                cand = _Candidate(j, i, kb, ka, r.t, r.s, r.q, r.p, r.distance)
            per_pair.setdefault(key, []).append(cand)

    contacts: list[Contact] = []
    for (i, j), cands in sorted(per_pair.items()):
        ba, bb = bars[i], bars[j]
        md = merge_dist if merge_dist is not None else 2.0 * max(ba.radius, bb.radius)
        found: list[tuple[float, Contact]] = []
        for group in _cluster(cands, md):
            c = _representative(group)
            dir_a = polyline_tangent(ba.points, c.seg_a, c.s)
            dir_b = polyline_tangent(bb.points, c.seg_b, c.t)
            if c.distance > 1e-9:
                normal = unit(c.q - c.p)
            else:  # centrelines intersect: fall back to the plane normal
                cr = np.cross(dir_a, dir_b)
                normal = (
                    unit(cr) if np.linalg.norm(cr) > 1e-9 else any_perpendicular(dir_a)
                )
            surf_a = c.p + ba.radius * normal
            surf_b = c.q - bb.radius * normal
            contact = Contact(
                bar_ids=(ba.id, bb.id),
                segments=(c.seg_a, c.seg_b),
                point=0.5 * (surf_a + surf_b),
                dir_a=dir_a,
                dir_b=dir_b,
                normal=normal,
                gap=c.distance - ba.radius - bb.radius,
            )
            found.append((c.seg_a + c.s, contact))
        contacts.extend(ct for _, ct in sorted(found, key=lambda f: f[0]))
    return contacts


def min_clearance(bars: Sequence[Bar]) -> float:
    """Smallest ``centreline distance - (r_a + r_b)`` over all segment pairs of
    different bars [m]: zero for touching bars, negative if any interpenetrate.

    Exact; bar pairs whose bounding boxes cannot beat the current minimum are
    skipped. Returns ``inf`` for fewer than two bars.
    """
    boxes = [aabb(b.points) for b in bars]
    best = np.inf
    for i, ba in enumerate(bars):
        for j in range(i + 1, len(bars)):
            bb = bars[j]
            reach = ba.radius + bb.radius
            gap = np.maximum(
                0.0, np.maximum(boxes[j][0] - boxes[i][1], boxes[i][0] - boxes[j][1])
            )
            if float(np.linalg.norm(gap)) - reach >= best:
                continue
            for ka in range(len(ba.points) - 1):
                for kb in range(len(bb.points) - 1):
                    r = closest_points_segments(
                        ba.points[ka],
                        ba.points[ka + 1],
                        bb.points[kb],
                        bb.points[kb + 1],
                    )
                    best = min(best, r.distance - reach)
    return float(best)
