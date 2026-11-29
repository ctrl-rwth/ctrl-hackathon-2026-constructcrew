"""Seeded "as-built" perturbation of a model cage: the ground truth for localization.

A real cage differs from its model: it stands somewhere else, and the bars
are placed by hand. :func:`perturb` turns a model :class:`Cage` (placed in the
world) into a ground-truth cage with

* a **global pose offset** (in-plane shift, yaw, small height and tilt
  changes) about the footprint centre;
* a **per-bar placement shift** perpendicular to the bar's plane (a closed
  loop) or to its direction (a straight bar), in the cage xy plane;
* **sag**: a smooth downward bow of the whole cage along its x axis (both
  layers together, so bars stay in contact);
* **planted gaps**: at chosen crossings the outer bar is bowed up off the
  inner one (cosine bow of half width ``gap_width``, like a bent bar; the
  neighbouring crossings one pitch away get a smaller gap, which the
  recomputed ground truth records);
* **missing bars** (with their crossings, ties and beads).

After the deformation every crossing is recomputed from the bar
centrelines: ``point`` is the midpoint between the two bar surfaces on the
line of closest approach, and the gap (centreline distance minus the radii)
goes to ``meta["as_built"]["gaps"]`` (crossing id -> m). Tie wires and weld
beads move with their crossing. Localization always gets the unperturbed
model; the result is ground truth only (AGENTS.md rule 3). Units: m, rad.
Frames: cage frame for bar geometry, ``T_world_cage`` for the pose.
"""

from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.grid import grid_indices
from ctrl_weld.cage.model import Bar, Cage, Crossing, TieWire, WeldBead
from ctrl_weld.geometry import (
    closest_points_segments,
    rotation_about_axis,
    rpy_to_matrix,
    unit,
)


@dataclass(frozen=True)
class AsBuiltParams:
    shift: float = 0.20  # m, max |offset| of the footprint centre in x and y (uniform)
    yaw_deg: float = 20.0  # deg, max |yaw offset| (uniform)
    dz: float = 0.01  # m, max |height offset| (uniform)
    tilt_deg: float = 0.5  # deg, max |roll| and |pitch| offset (uniform)
    bar_shift: float = 0.008  # m, max |per-bar placement shift| (uniform)
    sag: float = 0.0  # m, max downward bow at the cage centre (uniform in [0, sag])
    gaps: int = 0  # crossings of the top layer with a planted gap
    gap_range: tuple[float, float] = (0.005, 0.008)  # m, planted gap size (uniform)
    gap_width: float = 0.15  # m, half width of the bow that lifts the outer bar
    missing_bars: int = 0  # bars removed (chosen at random)
    densify: float = 0.01  # m, max segment length after deformation

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> AsBuiltParams:
        d = dict(d or {})
        if "gap_range" in d:
            d["gap_range"] = tuple(float(x) for x in d["gap_range"])
        return cls(**d)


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


def _densify(P: NDArray[np.float64], step: float) -> NDArray[np.float64]:
    out = [P[:1]]
    for a, b in itertools.pairwise(P):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        s = np.arange(1, n + 1) / n
        out.append(a + s[:, None] * (b - a))
    return np.vstack(out)


def _closest(a: Bar, b: Bar, near: NDArray, radius: float = 0.12):
    """Closest centreline points of bars a and b near ``near`` (cage frame)."""

    def near_segments(P: NDArray) -> list[tuple[NDArray, NDArray]]:
        mid = 0.5 * (P[:-1] + P[1:])
        half = 0.5 * np.linalg.norm(P[1:] - P[:-1], axis=1)
        idx = np.nonzero(np.linalg.norm(mid - near, axis=1) <= radius + half)[0]
        return [(P[i], P[i + 1]) for i in idx]

    best = None
    sb = near_segments(b.points)
    for p0, p1 in near_segments(a.points):
        for q0, q1 in sb:
            r = closest_points_segments(p0, p1, q0, q1)
            if np.linalg.norm(0.5 * (r.p + r.q) - near) > radius:
                continue
            if best is None or r.distance < best.distance:
                best = r
    return best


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

    # Per-bar placement shifts (rigid, per bar).
    shifted: dict[int, NDArray] = {}
    for b in bars:
        d = _bar_shift_dir(b) * rng.uniform(-p.bar_shift, p.bar_shift)
        if b.id in keep_ids:
            shifted[b.id] = b.points + d

    pts_all = np.vstack([b.points for b in cage.bars])
    lo, hi = pts_all.min(axis=0), pts_all.max(axis=0)
    cx, hx = 0.5 * (lo[0] + hi[0]), max(0.5 * (hi[0] - lo[0]), 1e-6)
    sag = rng.uniform(0.0, p.sag) if p.sag > 0 else 0.0

    # Planted gaps: top-layer crossings of kept bars.
    layer = grid_indices(cage)
    cands = [
        c
        for c in cage.crossings
        if set(c.bar_ids) <= keep_ids and layer[c.id].layer == "top"
    ]
    n_gap = min(p.gaps, len(cands))
    gap_ids = (
        sorted(int(cands[i].id) for i in rng.choice(len(cands), n_gap, replace=False))
        if n_gap
        else []
    )
    bumps: dict[int, list[tuple[NDArray, NDArray, float]]] = {}
    for cid in gap_ids:
        c = next(x for x in cage.crossings if x.id == cid)
        g = rng.uniform(*p.gap_range)
        bumps.setdefault(c.bar_ids[1], []).append((c.point, c.normal, g))

    deformed = sag > 0 or bool(bumps)
    new_bars: list[Bar] = []
    for b in bars:
        if b.id not in keep_ids:
            continue
        P = shifted[b.id]
        if deformed:
            P = _densify(P, p.densify)
            if sag > 0:
                u = np.clip((P[:, 0] - cx) / hx, -1.0, 1.0)
                P[:, 2] -= sag * (1.0 - u**2)
            for c_pt, n, g in bumps.get(b.id, []):
                d = np.linalg.norm((P - c_pt)[:, :2], axis=1)
                w = np.where(
                    d < p.gap_width, 0.5 * (1 + np.cos(np.pi * d / p.gap_width)), 0
                )
                P = P + np.outer(w * g, n)
        new_bars.append(dataclasses.replace(b, points=P))
    by_id = {b.id: b for b in new_bars}

    # Recompute crossings from the centrelines.
    crossings: list[Crossing] = []
    gaps: dict[int, float] = {}
    moved: dict[int, NDArray] = {}
    for c in cage.crossings:
        ia, ib = c.bar_ids
        if ia not in by_id or ib not in by_id:
            continue
        a, b = by_id[ia], by_id[ib]
        guess = c.point + (shifted[ia] - cage.bar(ia).points)[0]
        guess = guess + (shifted[ib] - cage.bar(ib).points)[0]
        r = _closest(a, b, guess)
        if r is None:
            continue
        u = r.q - r.p
        dist = float(np.linalg.norm(u))
        u = u / dist if dist > 1e-12 else c.normal
        gap = dist - a.radius - b.radius
        point = r.p + u * (a.radius + 0.5 * gap)
        crossings.append(dataclasses.replace(c, point=point))
        gaps[int(c.id)] = float(gap)
        moved[int(c.id)] = point - c.point
    kept_c = set(moved)

    ties = [
        TieWire(t.crossing_id, t.points + moved[t.crossing_id], t.radius)
        for t in cage.tie_wires
        if t.crossing_id in kept_c
    ]
    beads = [
        WeldBead(w.crossing_id, w.center + moved[w.crossing_id], w.radii, w.axes)
        for w in cage.weld_beads
        if w.crossing_id in kept_c
    ]

    # Global pose offset about the footprint centre (world).
    c_cage = np.r_[0.5 * (lo[:2] + hi[:2]), lo[2]]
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
        "gap_ids": gap_ids,
        "gaps": gaps,
        "sag": float(sag),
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
