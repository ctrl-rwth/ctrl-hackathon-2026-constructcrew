"""Seeded "as-built" perturbation of a model cage: the ground truth for localization.

A real cage differs from its model: it stands somewhere else, and the bars
are placed by hand. :func:`perturb` turns a model :class:`Cage` (placed in the
world) into a ground-truth cage with

* a **global pose offset** (in-plane shift, yaw, small height and tilt
  changes) about the footprint centre;
* a **per-bar placement shift** perpendicular to the bar's plane (a closed
  loop) or to its direction (a straight bar), in the cage xy plane;
* **missing bars** (with their crossings, ties and beads).

Crossings, tie wires and weld beads move with their bars, so states stay
consistent. Localization always gets the unperturbed model; the result is
ground truth only (AGENTS.md rule 3). Units: m, rad. Frames: cage frame for
bar geometry, ``T_world_cage`` for the pose.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.model import Bar, Cage, Crossing, TieWire, WeldBead
from ctrl_weld.geometry import rotation_about_axis, rpy_to_matrix, unit


@dataclass(frozen=True)
class AsBuiltParams:
    shift: float = 0.20  # m, max |offset| of the footprint centre in x and y (uniform)
    yaw_deg: float = 20.0  # deg, max |yaw offset| (uniform)
    dz: float = 0.01  # m, max |height offset| (uniform)
    tilt_deg: float = 0.5  # deg, max |roll| and |pitch| offset (uniform)
    bar_shift: float = 0.008  # m, max |per-bar placement shift| (uniform)
    missing_bars: int = 0  # bars removed (chosen at random)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> AsBuiltParams:
        return cls(**(d or {}))


def _bar_shift_dir(bar: Bar) -> NDArray[np.float64]:
    """Horizontal direction a hand-placed bar moves in (cage frame)."""
    P = bar.points - bar.points.mean(axis=0)
    _, s, vt = np.linalg.svd(P, full_matrices=False)
    if len(s) >= 2 and s[1] > 0.05 * s[0]:
        n = vt[2]  # loop / bent bar: normal of its plane
    else:
        n = np.cross(vt[0], [0.0, 0.0, 1.0])  # straight bar: across it
    n = np.r_[n[:2], 0.0]
    return unit(n) if np.linalg.norm(n) > 1e-6 else np.array([1.0, 0.0, 0.0])


def perturb(
    cage: Cage, seed: int, params: AsBuiltParams | None = None
) -> tuple[Cage, NDArray[np.float64]]:
    """As-built ground truth of ``cage`` and the applied pose offset.

    Returns ``(gt, T_offset)`` with ``gt.T_world_cage = T_offset @
    cage.T_world_cage`` (``T_offset`` in world, about the footprint centre).
    """
    p = params or AsBuiltParams()
    rng = np.random.default_rng(seed)

    bars = list(cage.bars)
    keep_ids = {b.id for b in bars}
    if p.missing_bars > 0:
        drop = rng.choice(len(bars), size=min(p.missing_bars, len(bars)), replace=False)
        keep_ids -= {bars[i].id for i in drop}

    delta: dict[int, NDArray] = {}
    new_bars: list[Bar] = []
    for b in bars:
        d = _bar_shift_dir(b) * rng.uniform(-p.bar_shift, p.bar_shift)
        if b.id not in keep_ids:
            continue
        delta[b.id] = d
        new_bars.append(dataclasses.replace(b, points=b.points + d))

    crossings: list[Crossing] = []
    for c in cage.crossings:
        a, bb = c.bar_ids
        if a not in keep_ids or bb not in keep_ids:
            continue
        crossings.append(dataclasses.replace(c, point=c.point + delta[a] + delta[bb]))
    cmap = {c.id: c for c in cage.crossings}
    kept_c = {c.id for c in crossings}

    def moved(cid: int) -> NDArray:
        a, bb = cmap[cid].bar_ids
        return delta[a] + delta[bb]

    ties = [
        TieWire(t.crossing_id, t.points + moved(t.crossing_id), t.radius)
        for t in cage.tie_wires
        if t.crossing_id in kept_c
    ]
    beads = [
        WeldBead(w.crossing_id, w.center + moved(w.crossing_id), w.radii, w.axes)
        for w in cage.weld_beads
        if w.crossing_id in kept_c
    ]

    # Global pose offset about the footprint centre (world).
    pts = np.vstack([b.points for b in cage.bars])
    c_cage = np.r_[0.5 * (pts[:, :2].min(0) + pts[:, :2].max(0)), pts[:, 2].min()]
    c_world = cage.T_world_cage[:3, :3] @ c_cage + cage.T_world_cage[:3, 3]
    tilt = np.radians(p.tilt_deg)
    R = rotation_about_axis(
        [0.0, 0.0, 1.0], np.radians(rng.uniform(-p.yaw_deg, p.yaw_deg))
    ) @ rpy_to_matrix([rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), 0.0])
    t = np.r_[rng.uniform(-p.shift, p.shift, size=2), rng.uniform(-p.dz, p.dz)]
    T_off = np.eye(4)
    T_off[:3, :3] = R
    T_off[:3, 3] = c_world + t - R @ c_world

    meta = dict(cage.meta)
    meta["as_built"] = {
        "seed": int(seed),
        "params": dataclasses.asdict(p),
        "missing_bar_ids": sorted({b.id for b in bars} - keep_ids),
        "T_offset": T_off.tolist(),
    }
    gt = Cage(
        new_bars,
        crossings,
        ties,
        T_world_cage=T_off @ cage.T_world_cage,
        meta=meta,
        weld_beads=beads,
    )
    return gt, T_off


__all__ = ["AsBuiltParams", "perturb"]
