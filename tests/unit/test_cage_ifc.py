import numpy as np
from ctrl_weld.cage.ifc import (
    cage_from_ifc,
    contact_points,
    ifc_guid,
    parse_step,
    read_ifc_segments,
    write_ifc,
)
from ctrl_weld.cage.importer import chain_segments
from loc_fixtures import grid_cage


def test_parse_step_arguments():
    ents = parse_step(
        "DATA;\n#1=IFCCARTESIANPOINT((1.5,-2.,3.E-1));\n"
        "#2=IFCFOO('it''s',$,.MAIN.,(#1,#3),*,IFCLENGTHMEASURE(2.));\nENDSEC;\n"
    )
    assert ents[1] == ("IFCCARTESIANPOINT", [[1.5, -2.0, 0.3]])
    t, a = ents[2]
    assert t == "IFCFOO" and a[0] == "it's" and a[1] is None and a[2] == ".MAIN."
    assert [r.id for r in a[3]] == [1, 3]


def test_guid_is_stable_and_22_chars():
    assert ifc_guid("a") == ifc_guid("a") != ifc_guid("b")
    assert len(ifc_guid("a")) == 22


def test_write_read_round_trip(tmp_path):
    cage = grid_cage(5, 4)
    path = tmp_path / "grid.ifc"
    write_ifc(cage, path, "grid")
    segs, points, info = read_ifc_segments(path)
    assert info["products"] == len(cage.bars)
    assert info["crossings_in_file"] == len(cage.crossings)
    assert np.allclose(points, [c.point for c in cage.crossings], atol=1e-6)
    assert len(segs) == sum(len(b.points) - 1 for b in cage.bars)
    assert np.isclose(segs[0].radius, cage.bars[0].radius)


def test_contact_points_find_every_crossing_without_annotations(tmp_path):
    cage = grid_cage(5, 4)
    path = tmp_path / "grid.ifc"
    write_ifc(cage, path, "grid")
    segs, _, _ = read_ifc_segments(path)
    pts = contact_points(chain_segments(segs, 0.0015), 0.005)
    want = np.array([c.point for c in cage.crossings])
    assert len(pts) == len(want)
    d = np.linalg.norm(pts[:, None] - want[None], axis=2).min(axis=1)
    assert d.max() < 1e-6


def test_cage_from_ifc_summary(tmp_path):
    cage = grid_cage(5, 4)
    path = tmp_path / "grid.ifc"
    write_ifc(cage, path, "grid")
    got, summary = cage_from_ifc(path, config="st1000")
    assert summary["bars"] == len(cage.bars)
    assert summary["crossings"] == len(cage.crossings)
    assert summary["crossing_source"] == "from the file"
    assert len(got.crossings) == len(cage.crossings)
