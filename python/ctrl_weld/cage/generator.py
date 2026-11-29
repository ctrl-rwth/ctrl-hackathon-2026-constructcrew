"""Procedural, seeded rebar cage generator with exact ground truth.

Cage frame (metres): ``x`` along the cage, ``y`` across it, ``z`` up; the origin
is the centre of the cage footprint on its support plane (z = 0 is the surface
the cage stands on). ``Cage.T_world_cage`` comes from ``params.placement``.

* ``beam``: longitudinal bars along x, closed rectangular stirrups in planes
  x = const wrapped *outside* them. Stirrup bends are concentric with the
  corner bars (centreline bend radius r_long + r_stirrup) and are polylines
  circumscribed about that circle, so every chord touches the corner bar
  exactly and never cuts into it. A corner bar therefore has a line contact
  along the 90 deg bend; its crossing is the middle of that bend (the 45 deg
  diagonal), which is also what :func:`find_contacts` reports.
* ``mat``: x-bars (lower layer) with y-bars resting on top. Optionally a
  smaller upper mat at ``top_mat.height``, held by vertical chair bars that
  touch the side of a lower x-bar and of the upper x-bar above it.

Crossing convention: ``bar_ids = (a, b)`` with ``a`` the inner / lower bar
(longitudinal, x-bar) and ``b`` the outer / upper bar (stirrup, y-bar, chair).
``normal`` points from a to b, i.e. to the side a torch approaches from:
outward from the beam core, +z for mat grids, +y for chair contacts.
``point`` is the touching point of the two bar surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.model import Bar, Cage, Crossing, CrossingState, TieWire, WeldBead
from ctrl_weld.cage.params import CageParams
from ctrl_weld.cage.ties import make_tie_wire, make_weld_bead
from ctrl_weld.config import load_config
from ctrl_weld.geometry import transform_from_xyz_rpy, unit

GENERATOR_VERSION = "1"

Vec3 = NDArray[np.float64]
_X = np.array([1.0, 0.0, 0.0])
_Y = np.array([0.0, 1.0, 0.0])
_Z = np.array([0.0, 0.0, 1.0])


@dataclass
class _Proto:
    """A crossing before ids and states are assigned."""

    bar_a: int
    bar_b: int
    point: Vec3
    dir_a: Vec3
    dir_b: Vec3
    normal: Vec3
    grid: tuple[int, int]  # indices used by the checker pattern
    edge: int  # priority for the "corners" pattern (higher = tied first)


def _jit(rng: np.random.Generator, amp: float, size: int | None = None) -> Any:
    """Uniform noise in [-amp, amp]; zeros (and no draws) when amp == 0."""
    if amp <= 0:
        return 0.0 if size is None else np.zeros(size)
    return rng.uniform(-amp, amp, size=size)


def _grid(length: float, cover: float, spacing: float) -> NDArray:
    """Nominal positions of bars spaced ``spacing`` apart, centred in ``length``."""
    span = length - 2 * cover
    if span < 0:
        raise ValueError("cage size smaller than twice the edge cover")
    n = int(np.floor(span / spacing + 1e-9)) + 1
    return (np.arange(n) - (n - 1) / 2) * spacing


# --- beam ------------------------------------------------------------------


def _stirrup_yz(a: float, hb: float, zc: float, rc: float, n_bend: int) -> NDArray:
    """Closed stirrup centreline in the y-z plane, counter-clockwise from +x.

    ``a``/``hb``: half width/height of the centreline rectangle, ``zc``: its
    centre height, ``rc``: centreline bend radius around each corner bar.
    Vertices are intersections of consecutive tangent lines of the bend
    circle, so each chord touches the circle at its midpoint.
    """
    dth = (np.pi / 2) / n_bend
    r_vertex = rc / np.cos(dth / 2)
    pts: list[list[float]] = []
    # Corners in CCW order: bottom-right, top-right, top-left, bottom-left.
    for sy, sz, a0 in (
        (1, -1, -np.pi / 2),
        (1, 1, 0.0),
        (-1, 1, np.pi / 2),
        (-1, -1, np.pi),
    ):
        cy, cz = sy * (a - rc), zc + sz * (hb - rc)
        for k in range(n_bend):
            ang = a0 + (k + 0.5) * dth
            pts.append([cy + r_vertex * np.cos(ang), cz + r_vertex * np.sin(ang)])
    pts.append(pts[0])
    return np.asarray(pts)


def _build_beam(
    p: CageParams, rng: np.random.Generator
) -> tuple[list[Bar], list[_Proto]]:
    b, j = p.beam, p.jitter
    r_l = b.longitudinal_diameter / 2
    r_i = (b.intermediate_diameter or b.longitudinal_diameter) / 2
    r_s = b.stirrup_diameter / 2
    a, hb, zc = b.width / 2 - r_s, b.height / 2 - r_s, b.height / 2
    rc = r_l + r_s
    if a - rc <= r_l or hb - rc <= r_l:
        raise ValueError("beam cross-section too small for the bar diameters")
    y_in, z_lo, z_hi = a - rc, zc - (hb - rc), zc + (hb - rc)
    gap_i = r_i + r_s  # intermediate centre to stirrup centreline

    def along(n_bars: int, lo: float, hi: float) -> list[float]:
        if n_bars <= 0:
            return []
        step = (hi - lo) / (n_bars + 1)
        if step - 2 * j.lateral < r_l + r_i + 0.01:
            raise ValueError("too many intermediate bars on a beam face")
        return [
            lo + (k + 1) * step + float(_jit(rng, j.lateral)) for k in range(n_bars)
        ]

    inter = b.intermediate
    # (y, z, radius, outward normal (y, z), is_corner), CCW around the section.
    long_bars: list[tuple[float, float, float, NDArray, bool]] = []
    s2 = 1 / np.sqrt(2)
    long_bars.append((y_in, z_lo, r_l, np.array([s2, -s2]), True))
    long_bars += [
        (a - gap_i, z, r_i, np.array([1.0, 0.0]), False)
        for z in along(inter.get("right", 0), z_lo, z_hi)
    ]
    long_bars.append((y_in, z_hi, r_l, np.array([s2, s2]), True))
    long_bars += [
        (y, zc + hb - gap_i, r_i, np.array([0.0, 1.0]), False)
        for y in along(inter.get("top", 0), -y_in, y_in)[::-1]
    ]
    long_bars.append((-y_in, z_hi, r_l, np.array([-s2, s2]), True))
    long_bars += [
        (-a + gap_i, z, r_i, np.array([-1.0, 0.0]), False)
        for z in along(inter.get("left", 0), z_lo, z_hi)[::-1]
    ]
    long_bars.append((-y_in, z_lo, r_l, np.array([-s2, -s2]), True))
    long_bars += [
        (y, zc - hb + gap_i, r_i, np.array([0.0, -1.0]), False)
        for y in along(inter.get("bottom", 0), -y_in, y_in)
    ]

    bars: list[Bar] = []
    half = b.length / 2
    for y, z, r, _, _ in long_bars:
        x0, x1 = -half + _jit(rng, j.bar_end), half + _jit(rng, j.bar_end)
        bars.append(Bar(len(bars), [[x0, y, z], [x1, y, z]], r, "longitudinal"))

    loop = _stirrup_yz(a, hb, zc, rc, b.bend_segments)
    xs = _grid(b.length, b.end_offset, b.stirrup_spacing)
    xs = xs + _jit(rng, j.spacing, len(xs))
    protos: list[_Proto] = []
    n_long = len(bars)
    for k, x in enumerate(xs):
        sid = len(bars)
        pts = np.column_stack([np.full(len(loop), x), loop])
        bars.append(Bar(sid, pts, r_s, "stirrup"))
        end_stirrup = k in (0, len(xs) - 1)
        for m in range(n_long):
            y, z, r, nyz, corner = long_bars[m]
            normal = np.array([0.0, nyz[0], nyz[1]])
            protos.append(
                _Proto(
                    bar_a=m,
                    bar_b=sid,
                    point=np.array([x, y, z]) + r * normal,
                    dir_a=_X.copy(),
                    dir_b=np.array([0.0, -nyz[1], nyz[0]]),  # CCW stirrup tangent
                    normal=normal,
                    grid=(k, m),
                    edge=int(corner) + int(end_stirrup),
                )
            )
    return bars, protos


# --- mat -------------------------------------------------------------------


def _build_mat(
    p: CageParams, rng: np.random.Generator
) -> tuple[list[Bar], list[_Proto]]:
    m, j = p.mat, p.jitter
    r_x, r_y = m.x_bar_diameter / 2, m.y_bar_diameter / 2
    lx, ly = m.size
    z_x = m.base_height + r_x
    z_y = m.base_height + 2 * r_x + r_y
    y_nom = _grid(ly, m.edge_cover, m.x_bar_spacing)  # y of each x-bar
    x_nom = _grid(lx, m.edge_cover, m.y_bar_spacing)  # x of each y-bar
    ys = y_nom + _jit(rng, j.spacing, len(y_nom))
    xs = x_nom + _jit(rng, j.spacing, len(x_nom))

    bars: list[Bar] = []
    x_ids, y_ids = [], []
    for y in ys:
        x0, x1 = -lx / 2 + _jit(rng, j.bar_end), lx / 2 + _jit(rng, j.bar_end)
        x_ids.append(len(bars))
        bars.append(Bar(len(bars), [[x0, y, z_x], [x1, y, z_x]], r_x, "grid_x"))
    for x in xs:
        y0, y1 = -ly / 2 + _jit(rng, j.bar_end), ly / 2 + _jit(rng, j.bar_end)
        y_ids.append(len(bars))
        bars.append(Bar(len(bars), [[x, y0, z_y], [x, y1, z_y]], r_y, "grid_y"))

    def grid_protos(
        xi: list[int], yi: list[int], yv: NDArray, xv: NDArray, z_top: float
    ) -> list[_Proto]:
        out = []
        for i, (bx, y) in enumerate(zip(xi, yv, strict=True)):
            for k, (by, x) in enumerate(zip(yi, xv, strict=True)):
                edge = int(i in (0, len(xi) - 1)) + int(k in (0, len(yi) - 1))
                out.append(
                    _Proto(
                        bx,
                        by,
                        np.array([x, y, z_top]),
                        _X.copy(),
                        _Y.copy(),
                        _Z.copy(),
                        (i, k),
                        edge,
                    )
                )
        return out

    protos = grid_protos(x_ids, y_ids, ys, xs, z_x + r_x)

    t = m.top_mat
    if not t.enabled:
        return bars, protos
    r_c = t.chair_diameter / 2
    if z_x <= 2 * r_c + 0.001:
        raise ValueError(
            "mat.base_height too small: chairs would touch x-bars at their end"
        )
    ti = [
        i for i, y in enumerate(y_nom) if abs(y) <= t.size[1] / 2 - m.edge_cover + 1e-9
    ]
    tk = [
        k for k, x in enumerate(x_nom) if abs(x) <= t.size[0] / 2 - m.edge_cover + 1e-9
    ]
    if len(ti) < 1 or len(tk) < 2:
        raise ValueError("mat.top_mat.size too small for the bar spacing")
    tz_x = t.height + r_x
    tz_y = t.height + 2 * r_x + r_y
    tx_lo, tx_hi = x_nom[tk[0]] - m.edge_cover, x_nom[tk[-1]] + m.edge_cover
    ty_lo, ty_hi = y_nom[ti[0]] - m.edge_cover, y_nom[ti[-1]] + m.edge_cover
    top_ys = ys[ti]
    top_xs = x_nom[tk] + _jit(rng, j.spacing, len(tk))
    tx_ids, ty_ids = [], []
    for y in top_ys:
        x0, x1 = tx_lo + _jit(rng, j.bar_end), tx_hi + _jit(rng, j.bar_end)
        tx_ids.append(len(bars))
        bars.append(Bar(len(bars), [[x0, y, tz_x], [x1, y, tz_x]], r_x, "top_grid_x"))
    for x in top_xs:
        y0, y1 = ty_lo + _jit(rng, j.bar_end), ty_hi + _jit(rng, j.bar_end)
        ty_ids.append(len(bars))
        bars.append(Bar(len(bars), [[x, y0, tz_y], [x, y1, tz_y]], r_y, "top_grid_y"))
    protos += grid_protos(tx_ids, ty_ids, top_ys, top_xs, tz_x + r_x)

    # Chairs: midway between neighbouring y-bars, about every chair_spacing.
    mids = [(x_nom[k] + x_nom[k + 1]) / 2 for k in tk[:-1]]
    step = max(1, round(t.chair_spacing / m.y_bar_spacing))
    pick = sorted(set(range(0, len(mids), step)) | {len(mids) - 1})
    chair_no = 0
    for row, i in enumerate(ti):
        y_c = ys[i] + r_x + r_c
        for q in pick:
            x_c = mids[q]
            cid = len(bars)
            # Stands on z = 0, top flush with the top of the upper x-bar.
            bars.append(
                Bar(cid, [[x_c, y_c, r_c], [x_c, y_c, tz_x + r_x]], r_c, "chair")
            )
            for bar_a, z in ((x_ids[i], z_x), (tx_ids[row], tz_x)):
                protos.append(
                    _Proto(
                        bar_a,
                        cid,
                        np.array([x_c, ys[i] + r_x, z]),
                        _X.copy(),
                        _Z.copy(),
                        _Y.copy(),
                        (chair_no, int(z > z_x)),
                        3,
                    )
                )
            chair_no += 1
    return bars, protos


# --- states ----------------------------------------------------------------


def _assign_states(
    protos: list[_Proto], p: CageParams, rng: np.random.Generator
) -> list[CrossingState]:
    s = p.states
    n = len(protos)
    n_tied = round(s.tied_fraction * n)
    n_welded = min(round(s.welded_fraction * n), n - n_tied)
    noise = rng.random(n)
    if s.pattern == "random":
        prio = noise
    elif s.pattern == "corners":
        prio = np.array([pr.edge for pr in protos]) + noise
    else:  # checker
        prio = np.array([(pr.grid[0] + pr.grid[1]) % 2 == 0 for pr in protos]) + noise
    order = np.argsort(-prio, kind="stable")
    states = [CrossingState.OPEN] * n
    for k in order[:n_tied]:
        states[k] = CrossingState.TIED
    rest = order[n_tied:]
    for k in rng.choice(rest, size=n_welded, replace=False) if n_welded else []:
        states[int(k)] = CrossingState.WELDED
    return states


def _near(bar: Bar, point: Vec3, dist: float) -> bool:
    """Cheap test: is ``point`` within ``dist`` of the bar's bounding box?"""
    lo, hi = bar.points.min(axis=0) - dist, bar.points.max(axis=0) + dist
    return bool(np.all(point >= lo) and np.all(point <= hi))


# --- public API ------------------------------------------------------------


def generate_cage(params: dict[str, Any] | CageParams, seed: int) -> Cage:
    """Generate a cage; the result is a pure function of ``(params, seed)``."""
    p = params if isinstance(params, CageParams) else CageParams.from_dict(params)
    p.validate()
    # Independent streams: tweaking tie or state settings keeps the geometry.
    geo_rng, state_rng, tie_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(3)
    )
    bars, protos = (_build_beam if p.type == "beam" else _build_mat)(p, geo_rng)
    states = _assign_states(protos, p, state_rng)
    crossings = [
        Crossing(
            i, (pr.bar_a, pr.bar_b), pr.point, pr.dir_a, unit(pr.dir_b), pr.normal, st
        )
        for i, (pr, st) in enumerate(zip(protos, states, strict=True))
    ]
    radius = {b.id: b.radius for b in bars}
    ties, beads = [], []
    for c in crossings:
        ra, rb = radius[c.bar_ids[0]], radius[c.bar_ids[1]]
        if c.state is CrossingState.TIED:
            near = [b for b in bars if _near(b, c.point, 0.05)]
            ties.append(make_tie_wire(c, ra, rb, tie_rng, p.ties, near))
        elif c.state is CrossingState.WELDED:
            beads.append(make_weld_bead(c, ra, rb, tie_rng))
    counts = {st.value: sum(c.state is st for c in crossings) for st in CrossingState}
    meta = {
        "generator": "ctrl_weld.cage.generator",
        "generator_version": GENERATOR_VERSION,
        "type": p.type,
        "seed": int(seed),
        "params": p.to_dict(),
        "counts": {"bars": len(bars), "crossings": len(crossings), **counts},
    }
    T = transform_from_xyz_rpy(p.placement.xyz, p.placement.rpy)
    return Cage(bars, crossings, ties, T, meta, beads)


def apply_states(
    bars: list[Bar], crossings: list[Crossing], p: CageParams, seed: int
) -> tuple[list[TieWire], list[WeldBead]]:
    """Seeded states + tie wires / weld beads for crossings of any cage.

    For cages that were not generated (e.g. imported models): sets
    ``Crossing.state`` in place from ``p.states`` and returns the tie wires and
    weld beads from ``p.ties``. The ``corners`` pattern ties crossings near
    the faces of the crossings' bounding box first (more faces = earlier);
    ``checker`` alternates on a 0.1 m grid in cage x/y. Same seed streams as
    :func:`generate_cage` (geometry, state, tie).
    """
    _, state_rng, tie_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(3)
    )
    if not crossings:
        return [], []
    pts = np.array([c.point for c in crossings])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    near = 0.03  # [m] "on a face" of the crossing bounding box
    protos = [
        _Proto(
            c.bar_ids[0],
            c.bar_ids[1],
            c.point,
            c.dir_a,
            c.dir_b,
            c.normal,
            (int(np.rint(c.point[0] / 0.1)), int(np.rint(c.point[1] / 0.1))),
            int(
                np.sum(np.abs(c.point - lo) < near)
                + np.sum(np.abs(hi - c.point) < near)
            ),
        )
        for c in crossings
    ]
    for c, st in zip(crossings, _assign_states(protos, p, state_rng), strict=True):
        c.state = st
    radius = {b.id: b.radius for b in bars}
    ties, beads = [], []
    for c in crossings:
        ra, rb = radius[c.bar_ids[0]], radius[c.bar_ids[1]]
        if c.state is CrossingState.TIED:
            obstacles = [b for b in bars if _near(b, c.point, 0.05)]
            ties.append(make_tie_wire(c, ra, rb, tie_rng, p.ties, obstacles))
        elif c.state is CrossingState.WELDED:
            beads.append(make_weld_bead(c, ra, rb, tie_rng))
    return ties, beads


def load_cage_params(name_or_path: str | Path) -> CageParams:
    """Load ``configs/cage/<name>.yaml`` (or a YAML path) as :class:`CageParams`."""
    return CageParams.from_dict(load_config("cage", name_or_path))


def generate_from_config(name_or_path: str | Path, seed: int) -> Cage:
    """Cage from ``configs/cage/<name>.yaml`` (or a YAML path).

    ``type: beam | mat`` -> :func:`generate_cage`; ``type: model`` -> the
    model importer (:func:`ctrl_weld.cage.importer.import_from_config`). A
    path ending in ``.ifc`` -> :func:`ctrl_weld.cage.ifc.cage_from_ifc`.
    """
    if str(name_or_path).lower().endswith(".ifc"):
        from ctrl_weld.cage.ifc import cage_from_ifc

        path = Path(name_or_path)
        if not path.is_absolute():
            from ctrl_weld.config import REPO_ROOT

            path = REPO_ROOT / path
        cage, _ = cage_from_ifc(path, seed=seed)
        cage.meta["config"] = str(name_or_path)
        return cage
    data = load_config("cage", name_or_path)
    if data.get("type") == "model":
        from ctrl_weld.cage.importer import import_from_config

        cage = import_from_config(data, seed)
        cage.meta["config"] = str(name_or_path)
        return cage
    cage = generate_cage(CageParams.from_dict(data), seed)
    cage.meta["config"] = str(name_or_path)
    return cage
