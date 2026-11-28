"""Grid indices of crossings: face (layer), i, j and edge flag.

A cage face is a set of crossings with (about) the same outward normal and
plane offset: the top and bottom layer of ST1000, or the two faces of an L
cage. Within a face, the two bars of every crossing belong to two families.
In the face frame (e1 = cage x projected into the face, or cage y if x is
normal to it; e2 = n x e1):

* ``i`` ranks the bars that run across e1 by their position along e1,
* ``j`` ranks the bars that run along e1 by their position along e2,

both from 1. On ST1000 that is i = 1 ... 17 along x and j = 1 ... 11 along y,
as in ``docs/challenge.md`` 5.2. A crossing is an *edge* crossing when one of
its bars is an outermost bar of the face (i or j at either end).
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.model import Cage, Crossing
from ctrl_weld.geometry import unit


@dataclass(frozen=True)
class GridIndex:
    face: int  # face number, 0 ... (top, bottom, sides; see face_label)
    label: str  # "top", "bottom", "+x", "-x", "+y", "-y" (+ "#2" ... if repeated)
    i: int  # 1 ... n_i, along e1
    j: int  # 1 ... n_j, along e2
    n_i: int
    n_j: int
    edge: bool

    @property
    def even(self) -> bool:
        """Checkerboard parity; (1, 1) is even, so the pattern hits the corners."""
        return (self.i + self.j) % 2 == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_LABEL_ORDER = {"top": 0, "bottom": 1, "+x": 2, "-x": 3, "+y": 4, "-y": 5}


def face_label(normal: NDArray[np.float64]) -> str:
    """Label of an outward face normal (cage frame) by its dominant axis."""
    k = int(np.argmax(np.abs(normal)))
    pos = bool(normal[k] > 0)
    if k == 2:
        return "top" if pos else "bottom"
    return ("+" if pos else "-") + "xy"[k]


def _faces(
    crossings: list[Crossing], normal_tol_deg: float, plane_tol: float
) -> list[list[int]]:
    """Crossing indices per face: normal clusters, split by plane offset."""
    cos_tol = float(np.cos(np.radians(normal_tol_deg)))
    clusters: list[tuple[NDArray[np.float64], list[int]]] = []
    for k, c in enumerate(crossings):
        for n, members in clusters:
            if float(c.normal @ n) >= cos_tol:
                members.append(k)
                break
        else:
            clusters.append((np.asarray(c.normal, dtype=float), [k]))
    faces = []
    for _, members in clusters:
        n = unit(np.mean([crossings[k].normal for k in members], axis=0))
        off = np.array([float(crossings[k].point @ n) for k in members])
        order = np.argsort(off, kind="stable")
        group = [members[order[0]]]
        for a, b in itertools.pairwise(order):
            if off[b] - off[a] > plane_tol:
                faces.append(group)
                group = []
            group.append(members[b])
        faces.append(group)
    return faces


def _rank(values: dict[int, float], tol: float) -> dict[int, int]:
    """1-based rank of each bar by its coordinate (bars within ``tol`` share one)."""
    order = sorted(values, key=lambda b: values[b])
    ranks: dict[int, int] = {}
    r, prev = 0, None
    for b in order:
        if prev is None or values[b] - prev > tol:
            r += 1
        ranks[b] = r
        prev = values[b]
    return ranks


def _face_frame(n: NDArray[np.float64]) -> tuple[NDArray, NDArray]:
    ref = np.array([1.0, 0.0, 0.0])
    e1 = ref - (ref @ n) * n
    if np.linalg.norm(e1) < 0.3:  # face normal along x: use cage y
        ref = np.array([0.0, 1.0, 0.0])
        e1 = ref - (ref @ n) * n
    e1 = unit(e1)
    return e1, np.cross(n, e1)


def index_crossings(
    cage: Cage, *, normal_tol_deg: float = 20.0, plane_tol: float = 0.03
) -> dict[int, GridIndex]:
    """Grid index of every crossing of ``cage`` (by crossing id)."""
    crossings = cage.crossings
    if not crossings:
        return {}
    raw = []
    for members in _faces(crossings, normal_tol_deg, plane_tol):
        n = unit(np.mean([crossings[k].normal for k in members], axis=0))
        e1, e2 = _face_frame(n)
        along: dict[int, list[float]] = {}  # bars along e1 -> positions on e2
        across: dict[int, list[float]] = {}  # bars across e1 -> positions on e1
        pair: dict[int, tuple[int, int]] = {}  # crossing -> (across bar, along bar)
        for k in members:
            c = crossings[k]
            (ba, bb), (da, db) = c.bar_ids, (c.dir_a, c.dir_b)
            a_along = abs(float(da @ e1)) >= abs(float(db @ e1))
            bar_along, bar_across = (ba, bb) if a_along else (bb, ba)
            along.setdefault(bar_along, []).append(float(c.point @ e2))
            across.setdefault(bar_across, []).append(float(c.point @ e1))
            pair[k] = (bar_across, bar_along)
        r = min(cage.bar(b).radius for b in (*along, *across))
        ri = _rank({b: float(np.median(v)) for b, v in across.items()}, 2 * r)
        rj = _rank({b: float(np.median(v)) for b, v in along.items()}, 2 * r)
        offset = float(np.mean([crossings[k].point @ n for k in members]))
        raw.append((face_label(n), offset, members, pair, ri, rj))
    raw.sort(key=lambda f: (_LABEL_ORDER.get(f[0], 9), -f[1]))
    seen: dict[str, int] = {}
    out: dict[int, GridIndex] = {}
    for face, (label, _, members, pair, ri, rj) in enumerate(raw):
        seen[label] = seen.get(label, 0) + 1
        name = label if seen[label] == 1 else f"{label}#{seen[label]}"
        n_i, n_j = max(ri.values()), max(rj.values())
        for k in members:
            i, j = ri[pair[k][0]], rj[pair[k][1]]
            edge = i in (1, n_i) or j in (1, n_j)
            out[crossings[k].id] = GridIndex(face, name, i, j, n_i, n_j, edge)
    return out


__all__ = ["GridIndex", "face_label", "index_crossings"]
