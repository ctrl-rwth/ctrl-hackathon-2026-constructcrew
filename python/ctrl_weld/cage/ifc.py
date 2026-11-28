"""IFC rebar reader and writer (ifcopenshell, IFC4 / IFC2X3).

Reader: every ``IfcReinforcingBar`` becomes one bar centreline + radius. The
supported representation is the standard one for rebar:

* ``Body`` with an ``IfcSweptDiskSolid`` (directrix + radius), directly or
  through an ``IfcMappedItem`` (bar types), or
* an ``Axis`` curve plus ``NominalDiameter`` (on the bar or its type).

Directrix curves: ``IfcPolyline``, ``IfcIndexedPolyCurve`` (line and arc
segments), ``IfcCompositeCurve`` of those, and ``IfcTrimmedCurve`` of an
``IfcLine`` or ``IfcCircle``. Arcs are sampled at ``ARC_STEP_DEG``. Object
placements (``IfcLocalPlacement`` chains) and the project length unit are
applied, so the result is in metres in the IFC world frame. Anything else (for
example a bar exported as a surface mesh, ``IfcPolygonalFaceSet``) raises
:class:`IfcFormatError` naming the bar's GlobalId.

The bars then go through the same path as the GLB/STL importer
(:func:`ctrl_weld.cage.importer.build_cage_from_chains`): crossings are
inferred from the centrelines, the cage frame is normalised (x along the
longer side, origin at the footprint centre, z = 0 under the lowest bar), and
states/ties are seeded from the cage YAML.

Writer: :func:`write_ifc` writes the bars of a :class:`Cage` (in the cage
frame) as ``IfcReinforcingBar`` with an ``IfcSweptDiskSolid`` on an
``IfcIndexedPolyCurve``, plus an ``Axis`` representation, in millimetres. The
GlobalIds and the header time stamp are derived from the content, so the same
cage always gives the same file. Crossings are not written: IFC has no
crossing entity, the reader infers them.

CLI (export any cage config to IFC):

    python -m ctrl_weld.cage.ifc --config st1000_stl --out assets/cages/ST1000.ifc
"""

from __future__ import annotations

import argparse
import hashlib
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.geometry import unit

if TYPE_CHECKING:
    from ctrl_weld.cage.importer import ImportReport, ModelCageConfig
    from ctrl_weld.cage.model import Cage

ARC_STEP_DEG = 10.0  # [deg] max angle per sampled arc chord
WRITER_VERSION = "1"
_GUID_NS = uuid.UUID("5d0c64a8-61a4-4b0e-9a55-2f0f6f1f8c11")  # ctrl_weld IFC writer


class IfcFormatError(ValueError):
    """The IFC file does not use a supported rebar representation."""


@dataclass
class IfcBar:
    """One bar read from IFC: centreline [m] (IFC world frame) and radius [m]."""

    global_id: str
    name: str
    points: NDArray[np.float64]
    radius: float


# =============================================================================
# Reading
# =============================================================================
def _require_ifcopenshell() -> Any:
    try:
        import ifcopenshell
        import ifcopenshell.util.placement
        import ifcopenshell.util.unit
    except ImportError as e:  # pragma: no cover - the image has it
        raise ImportError(
            "ifcopenshell is not installed; rebuild the image (make setup)"
        ) from e
    return ifcopenshell


def _xyz(p: Any) -> NDArray[np.float64]:
    c = list(p.Coordinates)
    return np.array(c + [0.0] * (3 - len(c)), dtype=np.float64)


def _dir(d: Any | None, default: tuple[float, float, float]) -> NDArray[np.float64]:
    if d is None:
        return np.array(default, dtype=np.float64)
    r = list(d.DirectionRatios)
    return unit(np.array(r + [0.0] * (3 - len(r)), dtype=np.float64))


def _axis2placement(a: Any | None) -> NDArray[np.float64]:
    """4x4 of an IfcAxis2Placement3D/2D (file length units)."""
    T = np.eye(4)
    if a is None:
        return T
    z = _dir(getattr(a, "Axis", None), (0.0, 0.0, 1.0))
    x = _dir(a.RefDirection, (1.0, 0.0, 0.0))
    x = unit(x - (x @ z) * z)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, np.cross(z, x), z
    T[:3, 3] = _xyz(a.Location)
    return T


def _operator3d(op: Any | None) -> NDArray[np.float64]:
    """4x4 of an IfcCartesianTransformationOperator3D (uniform scale only)."""
    T = np.eye(4)
    if op is None:
        return T
    z = _dir(getattr(op, "Axis3", None), (0.0, 0.0, 1.0))
    x = _dir(op.Axis1, (1.0, 0.0, 0.0))
    x = unit(x - (x @ z) * z)
    s = float(op.Scale) if op.Scale is not None else 1.0
    T[:3, 0], T[:3, 1], T[:3, 2] = s * x, s * np.cross(z, x), s * z
    T[:3, 3] = _xyz(op.LocalOrigin)
    return T


def _arc(p0: NDArray, p1: NDArray, p2: NDArray, step_deg: float) -> NDArray:
    """Points on the circular arc p0 -> p1 -> p2 (p1 on the arc), p0 and p2 included."""
    a, b = p0 - p2, p1 - p2
    axb = np.cross(a, b)
    den = 2.0 * float(axb @ axb)
    if den < 1e-24:  # collinear: a straight line
        return np.array([p0, p2])
    c = p2 + np.cross((a @ a) * b - (b @ b) * a, axb) / den
    n = unit(axb)
    u0, u2 = p0 - c, p2 - c
    r = float(np.linalg.norm(u0))
    e1 = u0 / r
    e2 = np.cross(n, e1)
    # Sweep p0 -> p2 through p1 (n follows p0 -> p1 -> p2, so the sweep is positive).
    end = math.atan2(float(u2 @ e2), float(u2 @ e1)) % (2 * math.pi)
    k = max(1, math.ceil(math.degrees(end) / step_deg - 1e-6))
    t = np.linspace(0.0, end, k + 1)
    return c + r * (np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2))


def _join(parts: list[NDArray[np.float64]], tol: float) -> NDArray[np.float64]:
    out: list[NDArray[np.float64]] = []
    for part in parts:
        for p in part:
            if out and np.linalg.norm(p - out[-1]) <= tol:
                continue
            out.append(p)
    return np.array(out)


def _trimmed(curve: Any, step_deg: float, angle_scale: float) -> NDArray:
    """IfcTrimmedCurve of an IfcLine or IfcCircle -> points (file units)."""
    basis = curve.BasisCurve

    def trim(sel: Any) -> tuple[NDArray | None, float | None]:
        point = param = None
        for v in sel:
            if hasattr(v, "is_a") and v.is_a("IfcCartesianPoint"):
                point = _xyz(v)
            elif hasattr(v, "is_a") and v.is_a("IfcParameterValue"):
                param = float(v.wrappedValue)
            elif isinstance(v, int | float):
                param = float(v)
        return point, param

    (q1, t1), (q2, t2) = trim(curve.Trim1), trim(curve.Trim2)
    if basis.is_a("IfcLine"):
        o = _xyz(basis.Pnt)
        v = np.array(list(basis.Dir.Orientation.DirectionRatios) + [0.0] * 3)[:3]
        v = unit(v) * float(basis.Dir.Magnitude)
        a = q1 if q1 is not None else (o + t1 * v if t1 is not None else None)
        b = q2 if q2 is not None else (o + t2 * v if t2 is not None else None)
        if a is None or b is None:
            raise IfcFormatError("IfcTrimmedCurve(IfcLine) without trims")
        return np.array([a, b]) if curve.SenseAgreement else np.array([b, a])
    if basis.is_a("IfcCircle"):
        T = _axis2placement(basis.Position)
        c, e1, e2 = T[:3, 3], T[:3, 0], T[:3, 1]
        r = float(basis.Radius)

        def ang(q: NDArray | None, t: float | None) -> float:
            if q is not None:
                d = q - c
                return math.atan2(float(d @ e2), float(d @ e1))
            if t is None:
                raise IfcFormatError("IfcTrimmedCurve(IfcCircle) without trims")
            return t * angle_scale

        a1, a2 = ang(q1, t1), ang(q2, t2)
        if curve.SenseAgreement:
            sweep = (a2 - a1) % (2 * math.pi)
        else:
            sweep = -((a1 - a2) % (2 * math.pi))
        k = max(1, math.ceil(abs(math.degrees(sweep)) / step_deg - 1e-6))
        t = a1 + np.linspace(0.0, sweep, k + 1)
        return c + r * (np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2))
    raise IfcFormatError(f"unsupported trimmed basis curve {basis.is_a()}")


def curve_points(
    curve: Any, *, step_deg: float = ARC_STEP_DEG, angle_scale: float = 1.0
) -> NDArray[np.float64]:
    """Points along a directrix curve, in the curve's own frame (file units).

    ``angle_scale``: plane angle unit -> rad (for parameter trims of circles).
    """
    kind = curve.is_a()
    if kind == "IfcPolyline":
        return np.array([_xyz(p) for p in curve.Points])
    if kind == "IfcIndexedPolyCurve":
        coords = np.array(curve.Points.CoordList, dtype=np.float64)
        if coords.shape[1] == 2:
            coords = np.hstack([coords, np.zeros((len(coords), 1))])
        if not curve.Segments:
            return coords
        parts = []
        for seg in curve.Segments:
            idx = [int(i) - 1 for i in seg.wrappedValue]  # 1-based
            if seg.is_a("IfcLineIndex"):
                parts.append(coords[idx])
            elif seg.is_a("IfcArcIndex"):
                parts.append(_arc(*coords[idx], step_deg))
            else:
                raise IfcFormatError(f"unsupported polycurve segment {seg.is_a()}")
        return _join(parts, 1e-9)
    if kind in ("IfcCompositeCurve", "IfcCompositeCurveOnSurface"):
        parts = []
        for seg in curve.Segments:
            pts = curve_points(
                seg.ParentCurve, step_deg=step_deg, angle_scale=angle_scale
            )
            parts.append(pts if seg.SameSense else pts[::-1])
        return _join(parts, 1e-6 * max(1.0, float(np.abs(parts[0]).max())))
    if kind == "IfcTrimmedCurve":
        return _trimmed(curve, step_deg, angle_scale)
    raise IfcFormatError(f"unsupported directrix curve {kind}")


def _items(rep: Any, T: NDArray[np.float64]) -> list[tuple[Any, NDArray]]:
    """Representation items with their transform (mapped items expanded)."""
    out = []
    for item in rep.Items:
        if item.is_a("IfcMappedItem"):
            src = item.MappingSource
            Tm = (
                T @ _operator3d(item.MappingTarget) @ _axis2placement(src.MappingOrigin)
            )
            out += _items(src.MappedRepresentation, Tm)
        else:
            out.append((item, T))
    return out


def _nominal_diameter(bar: Any) -> float | None:
    if getattr(bar, "NominalDiameter", None):
        return float(bar.NominalDiameter)
    import ifcopenshell.util.element

    t = ifcopenshell.util.element.get_type(bar)
    if t is not None and getattr(t, "NominalDiameter", None):
        return float(t.NominalDiameter)
    return None


def _bar_geometry(bar: Any, angle_scale: float) -> list[tuple[NDArray, float]]:
    """``[(points, radius)]`` in the bar's object frame (file units)."""
    reps = bar.Representation.Representations if bar.Representation else []
    found: list[tuple[NDArray, float]] = []
    seen: list[str] = []
    axis_curves: list[NDArray] = []
    for rep in reps:
        for item, T in _items(rep, np.eye(4)):
            seen.append(item.is_a())
            if item.is_a("IfcSweptDiskSolid"):
                p = curve_points(item.Directrix, angle_scale=angle_scale)
                p = p @ T[:3, :3].T + T[:3, 3]
                s = float(np.linalg.norm(T[:3, 0]))  # uniform mapped scale
                found.append((p, float(item.Radius) * s))
            elif rep.RepresentationIdentifier == "Axis" and item.is_a("IfcCurve"):
                p = curve_points(item, angle_scale=angle_scale)
                axis_curves.append(p @ T[:3, :3].T + T[:3, 3])
    if found:
        return found
    d = _nominal_diameter(bar)
    if axis_curves and d:
        return [(p, d / 2.0) for p in axis_curves]
    raise IfcFormatError(
        f"IfcReinforcingBar {bar.GlobalId} ({bar.Name!r}) has no swept disk solid "
        f"or Axis curve + NominalDiameter (items: {sorted(set(seen)) or 'none'}). "
        "Export rebar with centre lines (IfcSweptDiskSolid), not as a mesh."
    )


def read_ifc(path: str | Path) -> list[IfcBar]:
    """All ``IfcReinforcingBar`` centrelines of an IFC file, in metres."""
    ifcopenshell = _require_ifcopenshell()
    from ctrl_weld.cage.importer import _resolve

    p = _resolve(path)
    if not p.exists():
        raise FileNotFoundError(f"IFC file {p} not found")
    f = ifcopenshell.open(str(p))
    scale = float(ifcopenshell.util.unit.calculate_unit_scale(f))  # -> m
    angle_scale = 1.0
    try:
        angle_scale = float(
            ifcopenshell.util.unit.calculate_unit_scale(f, "PLANEANGLEUNIT")
        )
    except Exception:  # noqa: BLE001 - files without an angle unit use rad
        angle_scale = 1.0
    bars = f.by_type("IfcReinforcingBar")
    if not bars:
        raise IfcFormatError(f"{p.name}: no IfcReinforcingBar")
    out: list[IfcBar] = []
    for bar in bars:
        T = np.eye(4)
        if bar.ObjectPlacement is not None:
            T = np.asarray(
                ifcopenshell.util.placement.get_local_placement(bar.ObjectPlacement)
            )
        for k, (pts, r) in enumerate(_bar_geometry(bar, angle_scale)):
            world = (pts @ T[:3, :3].T + T[:3, 3]) * scale
            gid = bar.GlobalId if k == 0 else f"{bar.GlobalId}#{k}"
            out.append(IfcBar(gid, bar.Name or "", world, r * scale))
    return out


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cage_from_ifc(cfg: ModelCageConfig, seed: int) -> tuple[Cage, ImportReport]:
    """Cage from a ``type: ifc`` config (bars from IFC, crossings inferred)."""
    from ctrl_weld.cage.importer import build_cage_from_chains, finish_cage

    bars = read_ifc(cfg.model.path)
    built = build_cage_from_chains(
        [(b.points, b.radius) for b in bars],
        None,
        crossing_tol=cfg.model.crossing_tol,
        min_crossing_angle_deg=cfg.model.min_crossing_angle_deg,
    )
    return finish_cage(
        built, cfg, seed, {"ifc_global_ids": [b.global_id for b in bars]}
    )


# =============================================================================
# Writing
# =============================================================================
def _guid(*parts: object) -> str:
    import ifcopenshell.guid

    return ifcopenshell.guid.compress(
        uuid.uuid5(_GUID_NS, "/".join(map(str, parts))).hex
    )


def write_ifc(cage: Cage, path: str | Path, *, name: str = "cage") -> Path:
    """Write the bars of ``cage`` (cage frame) as IFC4 rebar in millimetres."""
    ifcopenshell = _require_ifcopenshell()
    f = ifcopenshell.file(schema="IFC4")
    mm = 1000.0
    key = hashlib.sha256(
        b"".join(np.round(b.points * mm, 3).tobytes() for b in cage.bars)
    ).hexdigest()[:16]

    origin = f.createIfcCartesianPoint((0.0, 0.0, 0.0))
    place = f.createIfcAxis2Placement3D(
        origin,
        f.createIfcDirection((0.0, 0.0, 1.0)),
        f.createIfcDirection((1.0, 0.0, 0.0)),
    )
    ctx = f.createIfcGeometricRepresentationContext(None, "Model", 3, 1e-5, place, None)
    body = f.createIfcGeometricRepresentationSubContext(
        "Body", "Model", None, None, None, None, ctx, None, "MODEL_VIEW", None
    )
    axis_ctx = f.createIfcGeometricRepresentationSubContext(
        "Axis", "Model", None, None, None, None, ctx, None, "GRAPH_VIEW", None
    )
    units = f.createIfcUnitAssignment(
        [
            f.createIfcSIUnit(None, "LENGTHUNIT", "MILLI", "METRE"),
            f.createIfcSIUnit(None, "AREAUNIT", "MILLI", "SQUARE_METRE"),
            f.createIfcSIUnit(None, "VOLUMEUNIT", None, "CUBIC_METRE"),
            f.createIfcSIUnit(None, "PLANEANGLEUNIT", None, "RADIAN"),
        ]
    )
    project = f.createIfcProject(
        _guid(key, "project"), None, name, None, None, None, None, [ctx], units
    )
    site_pl = f.createIfcLocalPlacement(None, place)
    site = f.createIfcSite(
        _guid(key, "site"),
        None,
        "Site",
        None,
        None,
        site_pl,
        None,
        None,
        "ELEMENT",
        None,
        None,
        None,
        None,
        None,
    )
    bldg_pl = f.createIfcLocalPlacement(site_pl, place)
    building = f.createIfcBuilding(
        _guid(key, "building"),
        None,
        "Building",
        None,
        None,
        bldg_pl,
        None,
        None,
        "ELEMENT",
        None,
        None,
        None,
    )
    storey_pl = f.createIfcLocalPlacement(bldg_pl, place)
    storey = f.createIfcBuildingStorey(
        _guid(key, "storey"),
        None,
        "Cage",
        None,
        None,
        storey_pl,
        None,
        None,
        "ELEMENT",
        0.0,
    )
    f.createIfcRelAggregates(_guid(key, "agg", 1), None, None, None, project, [site])
    f.createIfcRelAggregates(_guid(key, "agg", 2), None, None, None, site, [building])
    f.createIfcRelAggregates(_guid(key, "agg", 3), None, None, None, building, [storey])

    elements = []
    for b in cage.bars:
        pts = [tuple(float(round(v, 4)) for v in p) for p in b.points * mm]
        curve = f.createIfcIndexedPolyCurve(
            f.createIfcCartesianPointList3D(pts), None, False
        )
        r_mm = float(b.radius * mm)
        solid = f.createIfcSweptDiskSolid(curve, r_mm, None, None, None)
        shape = f.createIfcProductDefinitionShape(
            None,
            None,
            [
                f.createIfcShapeRepresentation(
                    body, "Body", "AdvancedSweptSolid", [solid]
                ),
                f.createIfcShapeRepresentation(axis_ctx, "Axis", "Curve3D", [curve]),
            ],
        )
        elements.append(
            f.create_entity(
                "IfcReinforcingBar",
                GlobalId=_guid(key, "bar", b.id),
                Name=f"Bar {b.id}",
                Description=b.role,
                ObjectPlacement=f.createIfcLocalPlacement(storey_pl, place),
                Representation=shape,
                Tag=str(b.id),
                NominalDiameter=2.0 * r_mm,
                CrossSectionArea=math.pi * r_mm**2,
                BarLength=float(b.length * mm),
                PredefinedType="MAIN",
            )
        )
    f.createIfcRelContainedInSpatialStructure(
        _guid(key, "contained"), None, None, None, elements, storey
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    f.header.file_name.name = out.name
    f.header.file_name.time_stamp = "2026-01-01T00:00:00"  # reproducible
    f.header.file_name.preprocessor_version = f"ctrl_weld.cage.ifc {WRITER_VERSION}"
    f.write(str(out))
    return out


# =============================================================================
# CLI
# =============================================================================
def main(argv: list[str] | None = None) -> int:
    from ctrl_weld.cage.generate import summary
    from ctrl_weld.cage.generator import generate_from_config

    ap = argparse.ArgumentParser(description="Export a cage config's bars to IFC4.")
    ap.add_argument("--config", required=True, help="cage config name or YAML path")
    ap.add_argument("--out", type=Path, required=True, help="output .ifc path")
    ap.add_argument("--name", default=None, help="IFC project name (default: stem)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cage = generate_from_config(args.config, args.seed)
    out = write_ifc(cage, args.out, name=args.name or args.out.stem)
    back = read_ifc(out)
    print(
        f"{summary(cage)}\n  -> {out} ({len(back)} bars, sha256 {file_sha256(out)[:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
