"""Cage model summary and top-view drawing data for the operator UI.

The top view is in the cage frame (x along the long side, y across) [m]:
bar centre lines projected on xy, and the crossings of the top layer with
their default plan (``weld`` / ``tie`` / ``none``, from
:func:`ctrl_weld.cage.grid.weld_split`). For the plan view, ``cols`` / ``rows``
are the mean x of each grid column and the mean y of each grid row, and every
crossing has its grid position ``gx``, ``gy``: a schematic grid. The real
contact points (``x``, ``y``) can be up to a bar diameter off the bar lines
(ST1000: doubled stirrup legs, the end bar).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ctrl_weld.cage.grid import grid_indices, weld_split
from ctrl_weld.cage.model import Cage


def model_view(cage: Cage, source: str) -> dict[str, Any]:
    grid = grid_indices(cage)
    split = weld_split(cage, layer="top")
    plan = {i: "weld" for i in split.weld} | {i: "tie" for i in split.tie}
    top = [c for c in cage.crossings if grid[c.id].layer == "top"]
    ni = max((grid[c.id].i for c in top), default=-1) + 1
    nj = max((grid[c.id].j for c in top), default=-1) + 1
    cols = [
        float(np.mean([c.point[0] for c in top if grid[c.id].i == i]))
        for i in range(ni)
    ]
    rows = [
        float(np.mean([c.point[1] for c in top if grid[c.id].j == j]))
        for j in range(nj)
    ]
    pts = np.vstack([b.points for b in cage.bars])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    z_mid = 0.5 * (lo[2] + hi[2])
    return {
        "source": source,
        "summary": {
            "bars": len(cage.bars),
            "crossings": len(cage.crossings),
            "top_crossings": len(top),
            "weld": len(split.weld),
            "tie": len(split.tie),
            "size_m": np.round(hi - lo, 3).tolist(),
            "diameters_mm": sorted({round(2000 * b.radius) for b in cage.bars}),
        },
        "extent": [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])],
        "cols": [round(x, 4) for x in cols],
        "rows": [round(y, 4) for y in rows],
        "bars": [
            {
                "id": b.id,
                "top": bool(b.points[:, 2].mean() > z_mid),
                "xy": np.round(b.points[:, :2], 4).tolist(),
            }
            for b in cage.bars
        ],
        "crossings": [
            {
                "id": c.id,
                "label": grid[c.id].label,
                "x": round(float(c.point[0]), 4),
                "y": round(float(c.point[1]), 4),
                "gx": round(cols[grid[c.id].i], 4),
                "gy": round(rows[grid[c.id].j], 4),
                "plan": plan.get(c.id, "none"),
            }
            for c in top
        ],
    }


__all__ = ["model_view"]
