"""Import a real cage model (organizers' glTF/GLB) as a :class:`Cage`.

The nesseler ``ST1000.glb`` (README of the weld-the-cage challenge) has three
nodes: ``rebar`` (all bars as one mesh), ``crossings`` (one small sphere per
bar crossing) and ``concrete_outline``. The rebar mesh is a set of disjoint
straight tubes: one closed 12-gon prism per straight leg *and* per bend chord.
That makes the mesh the most reliable source here (no PXML bending-code
conventions, no Rhino reader needed):

1. every rebar component -> a straight axis segment: the two end caps are the
   vertices on either side of the middle along the principal axis, their
   centroids are the axis end points, the mean distance of the vertices from
   the axis is the bar radius;
2. segments whose end points coincide (``chain_tol``) are chained into one
   polyline per physical bar (a closed stirrup/loop with overlapping hooks is
   an open polyline);
3. every crossing sphere centre is assigned to the two nearest bars; the
   crossing frame (tangents, normal, contact point) comes from the closest
   points of the two bar centrelines, following the generator convention:
   ``bar_ids = (inner, outer)``, ``normal`` points outward and ``point`` is
   the touching point of the two bar surfaces. Outward is the side of the
   crossing with no bars in front of it (:func:`free_side`), so it is right on
   concave faces too (the riser of a stepped cage); only when both or neither
   side is free does it fall back to "away from the cage centre".

Cage frame of the result (same as the generator): x along the longest
horizontal extent of the bars, y across, z up; origin at the centre of the
bars' footprint, z = 0 at the underside of the lowest bar (the support plane).
Crossing states come from the same seeded ``states`` / ``ties`` parameters as
the generator, so tie wires and weld beads can be simulated on a real cage.

Units: the GLB node transforms scale to metres (the README says so); the mesh
is converted with them.

Models without crossing markers (a bar-only STL, ``crossings_node: ""``, or an
IFC file via :mod:`ctrl_weld.cage.ifc`) get their crossings inferred from the
bar centrelines (:mod:`ctrl_weld.cage.contacts_from_bars`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.model import Bar, Cage, Crossing, CrossingState
from ctrl_weld.cage.params import CageParams
from ctrl_weld.config import REPO_ROOT
from ctrl_weld.geometry import (
    closest_points_segments,
    points_to_polyline,
    polyline_tangent,
    transform_from_xyz_rpy,
    unit,
)

IMPORTER_VERSION = "2"
MODEL_TYPE = "model"  # `type:` of a cage YAML that imports a mesh model (GLB, STL)
IFC_TYPE = "ifc"  # `type:` of a cage YAML that imports an IFC file
IMPORT_TYPES = (MODEL_TYPE, IFC_TYPE)
MESH_SUFFIXES = (".stl", ".obj", ".ply")  # bar-only meshes, no crossing markers


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class ModelSource:
    """Where the model is and which GLB nodes hold what (cage YAML ``model:``)."""

    path: str = ""  # GLB / STL / IFC path; relative paths are relative to the repo root
    rebar_node: str = "rebar"  # GLB node with the bar tubes
    crossings_node: str = "crossings"  # GLB node, one sphere per crossing; "" = infer
    outline_node: str = "concrete_outline"  # optional; "" = none
    chain_tol: float = 0.0015  # [m] max gap between chained segment end points
    crossing_tol: float = 0.005  # [m] max centreline gap - (r_a + r_b) at a crossing
    scale: float = 1.0  # model units -> m (STL in mm: 0.001); GLB and IFC carry units
    min_crossing_angle_deg: float = 30.0  # [deg] inferred crossings: min bar angle


@dataclass
class ModelCageConfig:
    """Cage YAML with ``type: model`` or ``type: ifc`` (``configs/cage/st1000*.yaml``)."""

    model: ModelSource
    params: CageParams  # states, ties, placement (beam/mat/jitter unused)
    expect: dict[str, Any] = field(default_factory=dict)  # validation targets
    type: str = MODEL_TYPE

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelCageConfig:
        d = dict(d)
        kind = d.pop("type", MODEL_TYPE)
        if kind not in IMPORT_TYPES:
            raise ValueError(f"model cage config needs type: one of {IMPORT_TYPES}")
        model = d.pop("model", None)
        if not isinstance(model, dict) or not model.get("path"):
            raise ValueError("model cage config needs model.path")
        unknown = set(model) - set(ModelSource.__dataclass_fields__)
        if unknown:
            raise ValueError(f"model: unknown keys {sorted(unknown)}")
        expect = d.pop("expect", {}) or {}
        allowed = {"placement", "states", "ties"}
        if set(d) - allowed:
            raise ValueError(
                f"model cage config: unknown keys {sorted(set(d) - allowed)}"
            )
        params = CageParams.from_dict({"type": "beam", **d})
        return cls(ModelSource(**model), params, dict(expect), kind)


# --------------------------------------------------------------------------- #
# Mesh -> axis segments -> bars
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AxisSegment:
    """Axis of one straight tube component of the rebar mesh [m]."""

    p0: NDArray[np.float64]
    p1: NDArray[np.float64]
    radius: float


def tube_axis(vertices: NDArray[np.float64]) -> AxisSegment:
    """Axis segment and radius of a straight tube (prism) from its vertices.

    The principal axis of the vertex cloud is the tube axis (the tube is longer
    than wide, or exactly symmetric for a short bend chord, where the end caps
    still separate along the axis). The vertices on either side of the middle
    are the two end caps; their centroids are the axis end points.
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if len(v) < 6:
        raise ValueError("tube needs at least 6 vertices")
    c = v.mean(axis=0)
    _, _, vt = np.linalg.svd(v - c, full_matrices=False)
    d = vt[0]
    t = (v - c) @ d
    mid = 0.5 * (t.min() + t.max())
    lo, hi = v[t < mid], v[t >= mid]
    if len(lo) == 0 or len(hi) == 0:
        raise ValueError("degenerate tube")
    p0, p1 = lo.mean(axis=0), hi.mean(axis=0)
    axis = unit(p1 - p0)
    rel = v - p0
    radial = rel - np.outer(rel @ axis, axis)
    r = np.linalg.norm(radial, axis=1)
    radius = float(np.mean(r[r > 1e-6 * max(1.0, r.max())])) if np.any(r > 0) else 0
    return AxisSegment(p0, p1, radius)


def chain_segments(
    segments: list[AxisSegment], tol: float
) -> list[tuple[NDArray[np.float64], float]]:
    """Chain axis segments with coinciding end points into polylines.

    Returns ``[(points (N, 3), radius)]``; the radius is the mean of the chained
    segments. Raises if an end point is shared by more than two segments
    (branching is not a bar). Chains are ordered by their first point
    (lexicographic, rounded to 0.1 mm) for a stable bar numbering.
    """
    n = len(segments)
    ends = np.array([[s.p0, s.p1] for s in segments]).reshape(-1, 3)  # 2n end points
    # Pair up end points within tol (end k belongs to segment k // 2).
    links: dict[int, int] = {}
    for k in range(2 * n):
        dist = np.linalg.norm(ends - ends[k], axis=1)
        dist[k] = np.inf
        dist[k ^ 1] = np.inf  # the other end of the same segment
        near = np.flatnonzero(dist <= tol)
        if len(near) > 1:
            raise ValueError(
                f"{len(near) + 1} segment ends meet at {ends[k].round(4).tolist()}"
            )
        if len(near) == 1:
            links[k] = int(near[0])

    seen = [False] * n
    chains: list[tuple[NDArray[np.float64], float]] = []

    def walk(start_end: int) -> list[int]:
        """Segment ends visited from a free end (or any end of a loop)."""
        order, k = [], start_end
        while True:
            seg = k // 2
            if seen[seg]:
                break
            seen[seg] = True
            order.append(k)
            out = k ^ 1
            if out not in links:
                break
            k = links[out]
        return order

    starts = [k for k in range(2 * n) if k not in links]  # free ends first
    starts += list(range(2 * n))  # then closed loops
    for k in starts:
        if seen[k // 2]:
            continue
        order = walk(k)
        # Entry end of the first segment, merged joints, exit end of the last.
        merged = [ends[order[0]]]
        for i, e in enumerate(order[:-1]):
            nxt = order[i + 1]
            merged.append(0.5 * (ends[e ^ 1] + ends[nxt]))
        merged.append(ends[order[-1] ^ 1])
        radius = float(np.mean([segments[e // 2].radius for e in order]))
        chains.append((np.array(merged), radius))

    def key(chain: tuple[NDArray[np.float64], float]) -> tuple[float, ...]:
        p = chain[0]
        first = p[0] if tuple(np.round(p[0], 4)) <= tuple(np.round(p[-1], 4)) else p[-1]
        return tuple(np.round(first, 4))

    return sorted(chains, key=key)


def snap_diameter(radius: float, step: float = 0.002) -> float:
    """Round a measured radius to a nominal diameter grid (rebar: even mm)."""
    return max(step, round(2.0 * radius / step) * step) / 2.0


# --------------------------------------------------------------------------- #
# Crossings
# --------------------------------------------------------------------------- #
def bar_samples(bars: list[Bar], step: float = 0.005) -> NDArray[np.float64]:
    """Points along all bar centrelines, at most ``step`` [m] apart."""
    out = []
    for bar in bars:
        for a, b in zip(bar.points[:-1], bar.points[1:], strict=True):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
            out.append(a + np.linspace(0.0, 1.0, n, endpoint=False)[:, None] * (b - a))
        out.append(bar.points[-1:])
    return np.vstack(out)


def free_side(
    point: NDArray[np.float64], n: NDArray[np.float64], samples: NDArray[np.float64],
    *, near: float = 0.03, tol: float = 0.02,
) -> int:  # fmt: skip
    """+1 / -1: the only side (along +n / -n) with no bar in front of ``point``.

    A side is blocked when some bar point lies more than ``near`` [m] away
    along that direction and within ``tol`` [m] of the line through ``point``.
    0 when both or neither side is free.
    """
    d = samples - point
    t = d @ n
    perp = np.linalg.norm(d - t[:, None] * n, axis=1) < tol
    plus, minus = bool(np.any(perp & (t > near))), bool(np.any(perp & (t < -near)))
    if plus == minus:
        return 0
    return -1 if plus else 1


def _crossing_at(
    point: NDArray[np.float64], bars: list[Bar], centre: NDArray[np.float64],
    samples: NDArray[np.float64] | None = None,
) -> tuple[int, int, NDArray, NDArray, NDArray, NDArray, float]:  # fmt: skip
    """Two nearest bars at ``point`` and their contact frame.

    Returns ``(i_inner, i_outer, contact point, dir_inner, dir_outer, normal,
    gap)`` with ``gap`` = centreline distance - (r_a + r_b) [m].
    """
    dists, segs = [], []
    for bar in bars:
        _, d, seg = points_to_polyline(point, bar.points)
        dists.append(float(d[0]))
        segs.append(int(seg[0]))
    i, j = (int(k) for k in np.argsort(dists)[:2])
    a, b = bars[i], bars[j]
    # Closest points between the two centrelines near the crossing.
    best = None
    for sa in range(max(0, segs[i] - 1), min(len(a.points) - 1, segs[i] + 2)):
        for sb in range(max(0, segs[j] - 1), min(len(b.points) - 1, segs[j] + 2)):
            r = closest_points_segments(
                a.points[sa], a.points[sa + 1], b.points[sb], b.points[sb + 1]
            )
            if best is None or r.distance < best[2].distance:
                best = (sa, sb, r)
    assert best is not None
    sa, sb, r = best
    dir_a = polyline_tangent(a.points, sa, r.s)
    dir_b = polyline_tangent(b.points, sb, r.t)
    cr = np.cross(dir_a, dir_b)
    n = unit(cr) if np.linalg.norm(cr) > 1e-6 else unit(r.q - r.p)
    mid = 0.5 * (r.p + r.q)
    side = free_side(mid, n, samples) if samples is not None else 0
    if side == 0:  # fallback: outward from the cage centre
        side = 1 if float(n @ (mid - centre)) >= 0 else -1
    n = side * n
    # Inner bar = the one further back along the outward normal.
    if float((r.q - r.p) @ n) < 0:
        i, j, a, b, dir_a, dir_b = j, i, b, a, dir_b, dir_a
        p, q = r.q, r.p
    else:
        p, q = r.p, r.q
    gap = float(np.linalg.norm(q - p)) - a.radius - b.radius
    contact = 0.5 * ((p + a.radius * n) + (q - b.radius * n))
    return i, j, contact, dir_a, dir_b, n, gap


@dataclass
class ImportReport:
    """Validation numbers of an import (also stored in ``Cage.meta``)."""

    n_segments: int
    n_bars: int
    n_crossings: int
    diameters_mm: dict[str, int]  # "12" -> number of bars
    bar_lengths_m: list[float]
    bars_extent_m: list[float]  # x, y, z extent of the bar surfaces
    outline_extent_m: list[float] | None
    max_crossing_gap_m: float  # max |gap| of the assigned bar pairs
    max_point_offset_m: float  # max distance model crossing point -> contact point
    min_crossing_spacing_m: float  # smallest distance between two crossings

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def build_model_cage(
    segments: list[AxisSegment],
    crossing_points: NDArray[np.float64] | None,
    *,
    chain_tol: float = 0.0015,
    crossing_tol: float = 0.005,
    outline_bounds: NDArray[np.float64] | None = None,
    min_crossing_angle_deg: float = 30.0,
) -> tuple[list[Bar], list[Crossing], NDArray[np.float64], ImportReport]:
    """Bars + open crossings in the cage frame, and ``T_model_cage``.

    Inputs are in the model frame [m]. ``crossing_points=None`` infers the
    crossings from the bars (:mod:`ctrl_weld.cage.contacts_from_bars`). Raises
    if a crossing's two nearest bars are not in contact within
    ``crossing_tol`` or the model point is farther than ``crossing_tol`` from
    their contact point.
    """
    return build_cage_from_chains(
        chain_segments(segments, chain_tol),
        crossing_points,
        n_segments=len(segments),
        crossing_tol=crossing_tol,
        outline_bounds=outline_bounds,
        min_crossing_angle_deg=min_crossing_angle_deg,
    )


def build_cage_from_chains(
    chains: list[tuple[NDArray[np.float64], float]],
    crossing_points: NDArray[np.float64] | None,
    *,
    n_segments: int | None = None,
    crossing_tol: float = 0.005,
    outline_bounds: NDArray[np.float64] | None = None,
    min_crossing_angle_deg: float = 30.0,
) -> tuple[list[Bar], list[Crossing], NDArray[np.float64], ImportReport]:
    """As :func:`build_model_cage`, from bar centrelines ``[(points, radius)]``.

    This is the entry point for sources that already have centrelines (IFC).
    """
    if not chains:
        raise ValueError("model has no bars")
    if crossing_points is None:
        from ctrl_weld.cage.contacts_from_bars import find_crossing_points

        crossing_points = find_crossing_points(
            [c[0] for c in chains],
            [c[1] for c in chains],
            tol=crossing_tol,
            min_angle_deg=min_crossing_angle_deg,
        )
        if len(crossing_points) == 0:
            raise ValueError("no bar crossings found in the model")
    if n_segments is None:
        n_segments = sum(len(c[0]) - 1 for c in chains)
    pts_all = np.vstack([c[0] for c in chains])
    r_max = max(c[1] for c in chains)
    lo, hi = pts_all.min(axis=0) - r_max, pts_all.max(axis=0) + r_max
    extent = hi - lo
    # Cage frame: x along the longer horizontal extent, origin bottom centre.
    yaw = 0.0 if extent[0] >= extent[1] else np.pi / 2
    origin = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    T_model_cage = transform_from_xyz_rpy(origin, [0.0, 0.0, yaw])
    R, t = T_model_cage[:3, :3], T_model_cage[:3, 3]

    def to_cage(p: NDArray) -> NDArray:
        return (np.asarray(p, dtype=np.float64) - t) @ R

    bars = [
        Bar(k, to_cage(p), snap_diameter(r), role=_role(to_cage(p)))
        for k, (p, r) in enumerate(chains)
    ]
    centre = np.zeros(3)
    centre[2] = extent[2] / 2
    samples = bar_samples(bars)
    crossings: list[Crossing] = []
    gaps, offsets = [], []
    for k, cp in enumerate(to_cage(crossing_points).reshape(-1, 3)):
        i, j, point, da, db, n, gap = _crossing_at(cp, bars, centre, samples)
        if abs(gap) > crossing_tol:
            raise ValueError(
                f"crossing {k} at {cp.round(4).tolist()}: nearest bars {i}, {j} "
                f"are {gap * 1e3:.1f} mm apart (tol {crossing_tol * 1e3:.1f} mm)"
            )
        offset = float(np.linalg.norm(point - cp))
        if offset > crossing_tol:
            raise ValueError(
                f"crossing {k} at {cp.round(4).tolist()} is {offset * 1e3:.1f} mm "
                f"from the contact of bars {i}, {j} (tol {crossing_tol * 1e3:.1f} mm)"
            )
        gaps.append(abs(gap))
        offsets.append(offset)
        crossings.append(
            Crossing(k, (bars[i].id, bars[j].id), point, da, db, n, CrossingState.OPEN)
        )
    diam: dict[str, int] = {}
    for b in bars:
        key = f"{round(b.radius * 2000)}"
        diam[key] = diam.get(key, 0) + 1
    if outline_bounds is not None:
        ob = np.asarray(outline_bounds)
        outline_extent = np.abs(R.T @ (ob[1] - ob[0])).round(4).tolist()
    else:
        outline_extent = None
    bars_extent = np.abs(R.T @ extent).round(4).tolist()
    report = ImportReport(
        n_segments=n_segments,
        n_bars=len(bars),
        n_crossings=len(crossings),
        diameters_mm=diam,
        bar_lengths_m=[round(b.length, 4) for b in bars],
        bars_extent_m=bars_extent,
        outline_extent_m=outline_extent,
        max_crossing_gap_m=float(max(gaps, default=0.0)),
        max_point_offset_m=float(max(offsets, default=0.0)),
        min_crossing_spacing_m=_min_spacing([c.point for c in crossings]),
    )
    return bars, crossings, T_model_cage, report


def _min_spacing(points: list[NDArray[np.float64]]) -> float:
    if len(points) < 2:
        return float("inf")
    from scipy.spatial import cKDTree

    d, _ = cKDTree(np.asarray(points)).query(points, k=2)
    return float(d[:, 1].min())


def _role(points: NDArray[np.float64]) -> str:
    """'longitudinal' for bars spanning cage x, 'transverse' for cage y, else 'bar'."""
    ext = np.ptp(points, axis=0)
    if ext[0] > 2 * ext[1]:
        return "longitudinal"
    if ext[1] > 2 * ext[0]:
        return "transverse"
    return "bar"


# --------------------------------------------------------------------------- #
# GLB loading
# --------------------------------------------------------------------------- #
@dataclass
class GlbModel:
    segments: list[AxisSegment]
    crossing_points: (
        NDArray[np.float64] | None
    )  # (M, 3) sphere centres [m]; None = infer
    outline_bounds: NDArray[np.float64] | None  # [[min], [max]] [m]


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _sha256(path: str | Path) -> str | None:
    """sha256 of the model file (job files check it); None if it is not on disk."""
    import hashlib

    p = _resolve(path)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _node_mesh(scene: Any, node: str) -> Any:
    if node not in scene.graph.nodes_geometry:
        raise KeyError(
            f"GLB has no geometry node {node!r}; nodes: "
            f"{sorted(scene.graph.nodes_geometry)}"
        )
    T, geom = scene.graph[node]
    return scene.geometry[geom].copy().apply_transform(T)


def read_glb(src: ModelSource) -> GlbModel:
    """Read a GLB (trimesh) into axis segments and crossing points [m].

    ``crossings_node: ""`` ignores the markers and infers crossings from the bars.
    """
    import trimesh

    path = _resolve(src.path)
    if not path.exists():
        raise FileNotFoundError(
            f"cage model {path} not found (copy the challenge data into data/, "
            "see docs/test_stand.md)"
        )
    scene = trimesh.load(str(path), force="scene")
    k = float(src.scale)
    rebar = _node_mesh(scene, src.rebar_node).apply_scale(k)
    segments = [tube_axis(c.vertices) for c in rebar.split(only_watertight=False)]
    points = None
    if src.crossings_node:
        spheres = _node_mesh(scene, src.crossings_node).split(only_watertight=False)
        points = k * np.array([s.vertices.mean(axis=0) for s in spheres]).reshape(-1, 3)
    outline = None
    if src.outline_node and src.outline_node in scene.graph.nodes_geometry:
        outline = k * _node_mesh(scene, src.outline_node).bounds
    return GlbModel(segments, points, outline)


def read_mesh(src: ModelSource) -> GlbModel:
    """Bar-only mesh (STL, OBJ, PLY): tubes -> axis segments; crossings inferred.

    ``src.scale`` converts the file units to metres (mm STL: 0.001).
    """
    import trimesh

    path = _resolve(src.path)
    if not path.exists():
        raise FileNotFoundError(f"cage mesh {path} not found")
    mesh = trimesh.load(str(path), force="mesh").apply_scale(float(src.scale))
    segments = [tube_axis(c.vertices) for c in mesh.split(only_watertight=False)]
    return GlbModel(segments, None, None)


def read_model(src: ModelSource) -> GlbModel:
    """GLB/glTF (:func:`read_glb`) or bar-only mesh (:func:`read_mesh`) by suffix."""
    if Path(src.path).suffix.lower() in MESH_SUFFIXES:
        return read_mesh(src)
    return read_glb(src)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def cage_from_model(
    model: GlbModel, cfg: ModelCageConfig, seed: int
) -> tuple[Cage, ImportReport]:
    """Cage from an already loaded model + config (states and ties seeded)."""
    built = build_model_cage(
        model.segments,
        model.crossing_points,
        chain_tol=cfg.model.chain_tol,
        crossing_tol=cfg.model.crossing_tol,
        outline_bounds=model.outline_bounds,
        min_crossing_angle_deg=cfg.model.min_crossing_angle_deg,
    )
    return finish_cage(built, cfg, seed)


def finish_cage(
    built: tuple[list[Bar], list[Crossing], NDArray[np.float64], ImportReport],
    cfg: ModelCageConfig,
    seed: int,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[Cage, ImportReport]:
    """Seeded states/ties, meta and placement for an imported cage."""
    from ctrl_weld.cage.generator import apply_states

    bars, crossings, T_model_cage, report = built
    p = cfg.params
    p.validate()
    ties, beads = apply_states(bars, crossings, p, seed)
    counts = {st.value: sum(c.state is st for c in crossings) for st in CrossingState}
    meta = {
        "generator": "ctrl_weld.cage.importer",
        "generator_version": IMPORTER_VERSION,
        "type": cfg.type,
        "source": cfg.model.path,
        "source_sha256": _sha256(cfg.model.path),
        "seed": int(seed),
        "params": {k: v for k, v in p.to_dict().items() if k != "beam"}
        | {"type": cfg.type},
        "T_model_cage": T_model_cage.tolist(),
        "counts": {"bars": len(bars), "crossings": len(crossings), **counts},
        "import": report.to_dict(),
    } | (extra_meta or {})
    T = transform_from_xyz_rpy(p.placement.xyz, p.placement.rpy)
    return Cage(bars, crossings, ties, T, meta, beads), report


def check_expectations(report: ImportReport, expect: dict[str, Any]) -> list[str]:
    """Differences between an import and the config's ``expect:`` block."""
    problems = []
    if "crossings" in expect and report.n_crossings != int(expect["crossings"]):
        problems.append(f"crossings {report.n_crossings} != {expect['crossings']}")
    if "bars" in expect and report.n_bars != int(expect["bars"]):
        problems.append(f"bars {report.n_bars} != {expect['bars']}")
    if "diameters_mm" in expect:
        want = {str(k): int(v) for k, v in expect["diameters_mm"].items()}
        if report.diameters_mm != want:
            problems.append(f"diameters {report.diameters_mm} != {want}")
    if "bar_lengths_m" in expect:  # {length: count}, +- length_tol
        tol = float(expect.get("length_tol_m", 0.02))
        for length, count in expect["bar_lengths_m"].items():
            got = sum(abs(x - float(length)) <= tol for x in report.bar_lengths_m)
            if got != int(count):
                problems.append(f"{got} bars of {length} m +- {tol}, want {count}")
    if "outline_extent_m" in expect and report.outline_extent_m is not None:
        want = np.asarray(expect["outline_extent_m"], dtype=float)
        if np.any(np.abs(np.asarray(report.outline_extent_m) - want) > 0.01):
            problems.append(f"outline {report.outline_extent_m} != {want.tolist()}")
    return problems


def import_from_config(d: dict[str, Any], seed: int) -> Cage:
    """Cage from a ``type: model | ifc`` config dict; raises on failed expectations."""
    cfg = ModelCageConfig.from_dict(d)
    if cfg.type == IFC_TYPE:
        from ctrl_weld.cage.ifc import cage_from_ifc

        cage, report = cage_from_ifc(cfg, seed)
    else:
        cage, report = cage_from_model(read_model(cfg.model), cfg, seed)
    problems = check_expectations(report, cfg.expect)
    if problems:
        raise ValueError(f"cage model {cfg.model.path}: " + "; ".join(problems))
    return cage


__all__ = [
    "IFC_TYPE",
    "IMPORT_TYPES",
    "MODEL_TYPE",
    "AxisSegment",
    "GlbModel",
    "ImportReport",
    "ModelCageConfig",
    "ModelSource",
    "build_cage_from_chains",
    "build_model_cage",
    "cage_from_model",
    "chain_segments",
    "check_expectations",
    "finish_cage",
    "import_from_config",
    "read_glb",
    "read_mesh",
    "read_model",
    "snap_diameter",
    "tube_axis",
]
