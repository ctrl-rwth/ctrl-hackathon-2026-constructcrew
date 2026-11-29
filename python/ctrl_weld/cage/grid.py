"""Grid indices of the crossings of a flat cage, and the tie/weld split.

A flat cage (mat, ST1000) has its crossings on one or two layers, each a
rectangular grid. :func:`grid_indices` gives every crossing ``(layer, i, j)``:
the layer by height (``"top"`` / ``"bottom"``; one layer is ``"top"``), ``i``
and ``j`` by rank of the x and y coordinate within the layer (cage frame,
positions within ``tol`` share a rank).

:func:`weld_split` is the default split of ``docs/worker_workflow.md``: workers
tie every **edge** crossing (first or last row or column of its layer); the
robot welds the **inner checkerboard** (``i + j`` odd by default, operator
2026-11-29; ``parity=0`` gives the pattern that lines up with the corners); the
other inner crossings stay untouched. For ST1000 that is 52 edge + 67 weld
crossings per layer (68 with ``parity=0``, ``docs/challenge.md``).

Units: m. Frame: cage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ctrl_weld.cage.model import Cage


@dataclass(frozen=True)
class GridIndex:
    layer: str  # "top" | "bottom"
    i: int  # rank along cage x within the layer
    j: int  # rank along cage y within the layer
    ni: int  # columns in the layer
    nj: int  # rows in the layer

    @property
    def edge(self) -> bool:
        return self.i in (0, self.ni - 1) or self.j in (0, self.nj - 1)

    @property
    def label(self) -> str:
        """Human label: row letter(s) + column number, e.g. ``"C7"`` (1-based)."""
        j, s = self.j, ""
        while True:
            s = chr(ord("A") + j % 26) + s
            j = j // 26 - 1
            if j < 0:
                break
        return f"{s}{self.i + 1}"


def _ranks(v: np.ndarray, tol: float) -> tuple[np.ndarray, int]:
    order = np.argsort(v)
    ranks = np.empty(len(v), dtype=int)
    r, last = -1, -np.inf
    for k in order:
        if v[k] - last > tol:
            r += 1
            last = v[k]
        ranks[k] = r
    return ranks, r + 1


def grid_indices(cage: Cage, tol: float = 0.02) -> dict[int, GridIndex]:
    """``crossing id -> GridIndex`` (module docstring)."""
    if not cage.crossings:
        return {}
    P = np.array([c.point for c in cage.crossings])
    z = P[:, 2]
    mid = 0.5 * (z.min() + z.max())
    two = z.max() - z.min() > 4 * tol
    layers = np.where(z > mid, "top", "bottom") if two else np.full(len(z), "top")
    out: dict[int, GridIndex] = {}
    for name in ("top", "bottom"):
        idx = np.nonzero(layers == name)[0]
        if len(idx) == 0:
            continue
        ri, ni = _ranks(P[idx, 0], tol)
        rj, nj = _ranks(P[idx, 1], tol)
        for k, a, b in zip(idx, ri, rj, strict=True):
            out[int(cage.crossings[k].id)] = GridIndex(name, int(a), int(b), ni, nj)
    return out


@dataclass(frozen=True)
class WeldSplit:
    tie: list[int]  # crossing ids the workers tie (edges)
    weld: list[int]  # crossing ids the robot welds (inner checkerboard)
    untouched: list[int]  # the other inner crossings


def weld_split(
    cage: Cage, layer: str | None = None, tol: float = 0.02, parity: int = 1
) -> WeldSplit:
    """Default tie/weld split (module docstring), optionally for one layer.

    ``parity``: weld the inner crossings with ``(i + j) % 2 == parity``.
    """
    tie, weld, rest = [], [], []
    for cid, g in sorted(grid_indices(cage, tol).items()):
        if layer is not None and g.layer != layer:
            continue
        if g.edge:
            tie.append(cid)
        elif (g.i + g.j) % 2 == parity:
            weld.append(cid)
        else:
            rest.append(cid)
    return WeldSplit(tie, weld, rest)


__all__ = ["GridIndex", "WeldSplit", "grid_indices", "weld_split"]
