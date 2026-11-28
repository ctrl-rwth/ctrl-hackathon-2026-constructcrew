"""IFC rebar reader/writer and the ST1000 model files (STL, IFC)."""

import math

import numpy as np
import pytest
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.importer import ModelCageConfig, cage_from_model, read_mesh
from ctrl_weld.config import REPO_ROOT

ifcopenshell = pytest.importorskip("ifcopenshell")

from ctrl_weld.cage.ifc import (
    IfcFormatError,
    cage_from_ifc,
    curve_points,
    read_ifc,
    write_ifc,
)

R = 0.006  # [m]


# --------------------------------------------------------------------------- #
# Hand-built IFC files
# --------------------------------------------------------------------------- #
def _file(unit_prefix: str | None = "MILLI") -> tuple:
    f = ifcopenshell.file(schema="IFC4")
    o = f.createIfcCartesianPoint((0.0, 0.0, 0.0))
    ax = f.createIfcAxis2Placement3D(o, None, None)
    ctx = f.createIfcGeometricRepresentationContext(None, "Model", 3, 1e-5, ax, None)
    units = f.createIfcUnitAssignment(
        [f.createIfcSIUnit(None, "LENGTHUNIT", unit_prefix, "METRE")]
    )
    f.createIfcProject(
        ifcopenshell.guid.new(), None, "t", None, None, None, None, [ctx], units
    )
    return f, ctx


def _bar(f, ctx, items, *, placement=None, ident="Body", diameter=None):
    rep = f.createIfcShapeRepresentation(ctx, ident, "SweptSolid", items)
    return f.create_entity(
        "IfcReinforcingBar",
        GlobalId=ifcopenshell.guid.new(),
        Name="b",
        ObjectPlacement=placement,
        Representation=f.createIfcProductDefinitionShape(None, None, [rep]),
        NominalDiameter=diameter,
    )


def test_polyline_bar_with_placement_in_mm(tmp_path) -> None:
    f, ctx = _file("MILLI")
    line = f.createIfcPolyline(
        [
            f.createIfcCartesianPoint((0.0, 0.0, 0.0)),
            f.createIfcCartesianPoint((1000.0, 0.0, 0.0)),
        ]
    )
    loc = f.createIfcAxis2Placement3D(
        f.createIfcCartesianPoint((100.0, 200.0, 300.0)),
        f.createIfcDirection((0.0, 0.0, 1.0)),
        f.createIfcDirection((0.0, 1.0, 0.0)),  # x of the bar -> world y
    )
    _bar(
        f,
        ctx,
        [f.createIfcSweptDiskSolid(line, 6.0, None, None, None)],
        placement=f.createIfcLocalPlacement(None, loc),
    )
    path = tmp_path / "a.ifc"
    f.write(str(path))
    (bar,) = read_ifc(path)
    np.testing.assert_allclose(
        bar.points, [[0.1, 0.2, 0.3], [0.1, 1.2, 0.3]], atol=1e-12
    )
    assert bar.radius == pytest.approx(0.006)


def test_indexed_polycurve_with_arc_is_sampled(tmp_path) -> None:
    f, ctx = _file(None)  # metres
    r = 0.03
    c = (1.0, r, 0.0)  # bend centre: leg along +x, then up +y
    pts = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0 + r * math.sin(math.pi / 4), r - r * math.cos(math.pi / 4), 0.0),
        (1.0 + r, r, 0.0),
        (1.0 + r, 1.0, 0.0),
    ]
    curve = f.createIfcIndexedPolyCurve(
        f.createIfcCartesianPointList3D(pts),
        [
            f.createIfcLineIndex((1, 2)),
            f.createIfcArcIndex((2, 3, 4)),
            f.createIfcLineIndex((4, 5)),
        ],
        False,
    )
    _bar(f, ctx, [f.createIfcSweptDiskSolid(curve, R, None, None, None)])
    path = tmp_path / "b.ifc"
    f.write(str(path))
    (bar,) = read_ifc(path)
    assert len(bar.points) == 2 + 9 + 1  # line, 90 deg arc at 10 deg steps, line
    arc = bar.points[1:-1]
    np.testing.assert_allclose(np.linalg.norm(arc - c, axis=1), r, atol=1e-12)
    np.testing.assert_allclose(bar.points[-1], [1.0 + r, 1.0, 0.0])


def test_composite_of_trimmed_line_and_circle() -> None:
    f, _ = _file(None)
    p = f.createIfcCartesianPoint
    d = f.createIfcDirection
    line = f.createIfcTrimmedCurve(
        f.createIfcLine(p((0.0, 0.0, 0.0)), f.createIfcVector(d((1.0, 0.0, 0.0)), 1.0)),
        [p((0.0, 0.0, 0.0))],
        [p((1.0, 0.0, 0.0))],
        True,
        "CARTESIAN",
    )
    circ = f.createIfcCircle(
        f.createIfcAxis2Placement3D(p((1.0, 0.1, 0.0)), None, None), 0.1
    )
    arc = f.createIfcTrimmedCurve(
        circ, [p((1.0, 0.0, 0.0))], [p((1.1, 0.1, 0.0))], True, "CARTESIAN"
    )
    comp = f.createIfcCompositeCurve(
        [
            f.createIfcCompositeCurveSegment("CONTINUOUS", True, line),
            f.createIfcCompositeCurveSegment("CONTINUOUS", True, arc),
        ],
        False,
    )
    pts = curve_points(comp)
    np.testing.assert_allclose(pts[0], [0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(pts[-1], [1.1, 0.1, 0], atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(pts[1:] - [1.0, 0.1, 0.0], axis=1), 0.1, atol=1e-12
    )
    assert len(pts) == 1 + 10  # start, then 90 deg arc (10 points incl. its start)


def test_mapped_item_and_axis_fallback(tmp_path) -> None:
    f, ctx = _file(None)
    line = f.createIfcPolyline(
        [
            f.createIfcCartesianPoint((0.0, 0.0, 0.0)),
            f.createIfcCartesianPoint((1.0, 0.0, 0.0)),
        ]
    )
    src = f.createIfcShapeRepresentation(
        ctx,
        "Body",
        "SweptSolid",
        [f.createIfcSweptDiskSolid(line, R, None, None, None)],
    )
    origin = f.createIfcAxis2Placement3D(
        f.createIfcCartesianPoint((0.0, 0.0, 0.5)), None, None
    )
    rmap = f.createIfcRepresentationMap(origin, src)
    op = f.createIfcCartesianTransformationOperator3D(
        None, None, f.createIfcCartesianPoint((0.0, 1.0, 0.0)), None, None
    )
    _bar(f, ctx, [f.createIfcMappedItem(rmap, op)], ident="Body")
    _bar(f, ctx, [line], ident="Axis", diameter=0.016)  # axis + nominal diameter
    path = tmp_path / "c.ifc"
    f.write(str(path))
    mapped, axis = read_ifc(path)
    np.testing.assert_allclose(mapped.points, [[0, 1, 0.5], [1, 1, 0.5]], atol=1e-12)
    assert axis.radius == pytest.approx(0.008)


def test_mesh_only_bar_is_rejected(tmp_path) -> None:
    f, ctx = _file("MILLI")
    pts = f.createIfcCartesianPointList3D(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    )
    mesh = f.createIfcPolygonalFaceSet(
        pts, None, [f.createIfcIndexedPolygonalFace((1, 2, 3))], None
    )
    _bar(f, ctx, [mesh])
    path = tmp_path / "mesh.ifc"
    f.write(str(path))
    with pytest.raises(IfcFormatError, match="IfcPolygonalFaceSet"):
        read_ifc(path)


# --------------------------------------------------------------------------- #
# Writer round trip
# --------------------------------------------------------------------------- #
def test_write_read_round_trip(tmp_path) -> None:
    cage = generate_from_config("mat", 0)
    a, b = tmp_path / "x" / "mat.ifc", tmp_path / "y" / "mat.ifc"
    write_ifc(cage, a)
    write_ifc(cage, b)
    assert a.read_bytes() == b.read_bytes()  # reproducible
    bars = read_ifc(a)
    assert len(bars) == len(cage.bars)
    for got, want in zip(bars, cage.bars, strict=True):
        np.testing.assert_allclose(
            got.points, want.points, atol=1e-6
        )  # 0.1 um rounding
        assert got.radius == pytest.approx(want.radius)


# --------------------------------------------------------------------------- #
# ST1000 (committed assets)
# --------------------------------------------------------------------------- #
ST1000_STL = REPO_ROOT / "assets/cages/ST1000_bars_mm.stl"
ST1000_IFC = REPO_ROOT / "assets/cages/ST1000.ifc"


def test_st1000_ifc_matches_stl_import() -> None:
    stl = generate_from_config("st1000_stl", 0)  # raises if expect: fails
    ifc = generate_from_config("st1000_ifc", 0)
    assert len(ifc.crossings) == len(stl.crossings) == 374
    p_stl = np.array([c.point for c in stl.crossings])
    p_ifc = np.array([c.point for c in ifc.crossings])
    np.testing.assert_allclose(p_ifc, p_stl, atol=5e-4)  # same ids, within 0.5 mm
    assert [c.bar_ids for c in ifc.crossings] == [c.bar_ids for c in stl.crossings]
    assert ifc.meta["source_sha256"] and len(ifc.meta["ifc_global_ids"]) == 28
    # Two layers of 17 x 11 crossings on the 100 mm grid.
    z = np.round(p_ifc[:, 2], 3)
    levels, counts = np.unique(z, return_counts=True)
    assert counts.tolist() == [187, 187]
    assert levels[1] - levels[0] == pytest.approx(0.316, abs=1e-3)


def test_st1000_ifc_file_is_current(tmp_path) -> None:
    """assets/cages/ST1000.ifc is what the writer makes from the STL (make ifc)."""
    stl = generate_from_config("st1000_stl", 0)
    out = write_ifc(stl, tmp_path / "ST1000.ifc", name="ST1000")
    assert out.read_bytes() == ST1000_IFC.read_bytes()


def test_mesh_reader_on_st1000_stl() -> None:
    cfg = ModelCageConfig.from_dict(
        {"type": "model", "model": {"path": str(ST1000_STL), "scale": 0.001}}
    )
    model = read_mesh(cfg.model)
    assert model.crossing_points is None
    _cage, report = cage_from_model(model, cfg, 0)
    assert report.n_crossings == 374
    assert report.max_crossing_gap_m < 1e-4


def test_ifc_config_reads_through_importer() -> None:
    cfg = ModelCageConfig.from_dict({"type": "ifc", "model": {"path": str(ST1000_IFC)}})
    cage, report = cage_from_ifc(cfg, 0)
    assert cage.meta["type"] == "ifc"
    assert report.n_bars == 28
