"""Cell fixtures (floor, stand, sawhorses) and cage placement on the sawhorses."""

import dataclasses
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml
from ctrl_weld.cage.model import Bar, Cage
from ctrl_weld.cell import (
    add_cell_parts,
    cage_support_parts,
    cell_parts,
    place_cage,
    stand_parts,
)
from ctrl_weld.hardware import ConfigError, load_cell_config

PRESETS = ("default", "test_stand_short", "test_stand_long")
URDF = """<?xml version="1.0"?>
<robot name="t"><link name="world"/><link name="table"><visual><geometry>
<box size="0.24 0.24 0.83"/></geometry></visual></link>
<joint name="world-table" type="fixed"><parent link="world"/><child link="table"/>
<origin xyz="0 0 -0.415" rpy="0 0 0"/></joint></robot>"""


def _box_corners(part) -> np.ndarray:
    """World corners of a box part."""
    half = np.array(part.size) / 2.0
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    T = part.matrix()
    return (signs * half) @ T[:3, :3].T + T[:3, 3]


@pytest.mark.parametrize("name", PRESETS)
def test_presets_load(name) -> None:
    cell = load_cell_config(name)
    assert cell.table_top_z == pytest.approx(0.0)
    assert cell.floor_z == pytest.approx(-0.83)
    assert cell.stand is not None
    names = [p.name for p in cell_parts(cell)]
    assert len(names) == len(set(names))


def test_stand_geometry() -> None:
    cell = load_cell_config("default")
    parts = {p.name: p for p in stand_parts(cell)}
    plate = parts["stand_top_plate"]
    assert _box_corners(plate)[:, 2].max() == pytest.approx(0.0)
    for foot in ("px", "nx", "py", "ny"):
        assert f"stand_foot_{foot}" in parts
        caster = parts[f"stand_caster_{foot}"]
        # Wheel touches the floor.
        assert caster.xyz[2] - caster.size[0] == pytest.approx(cell.floor_z)
    # Diagonal braces end on the foot top and at the column face.
    brace = parts["stand_brace_px"]
    corners = _box_corners(brace)
    s = cell.stand
    foot_top = cell.floor_z + s.base_height + s.profile[1]
    assert corners[:, 2].min() == pytest.approx(foot_top, abs=0.03)
    assert corners[:, 0].min() == pytest.approx(cell.table_size[0] / 2, abs=0.03)
    # The +x foot reaches its configured length.
    foot = _box_corners(parts["stand_foot_px"])
    assert foot[:, 0].max() == pytest.approx(s.feet[0])


def test_default_has_no_cage_support() -> None:
    cell = load_cell_config("default")
    assert cell.cage_support is None
    assert cage_support_parts(cell) == []
    cage = Cage([Bar(0, [[0, 0, 0], [1, 0, 0]], 0.006)], [])
    assert place_cage(cage, cell) is cage
    assert place_cage(None, cell) is None


@pytest.mark.parametrize("name", ["test_stand_short", "test_stand_long"])
def test_sawhorses_carry_the_cage(name) -> None:
    cell = load_cell_config(name)
    sup = cell.cage_support
    parts = cage_support_parts(cell)
    assert len(parts) == 5 * len(sup.positions)
    beams = [p for p in parts if p.name.endswith("_beam")]
    for beam in beams:
        # Beam top = support plane (underside of the cage bars).
        assert _box_corners(beam)[:, 2].max() == pytest.approx(sup.xyz[2])
    for leg in (p for p in parts if "_leg_" in p.name):
        z = _box_corners(leg)[:, 2]
        assert z.min() == pytest.approx(cell.floor_z, abs=0.03)  # stands on the floor
        assert z.max() < sup.xyz[2]  # below the beam top
    # The beams run across the cage long axis (support x) in world.
    R = sup.matrix()[:3, :3]
    for beam in beams:
        long_axis = beam.matrix()[:3, 1]  # box y = beam length
        assert abs(long_axis @ R[:, 0]) < 1e-9
    # Placing a cage: cage frame = support frame.
    cage = Cage([Bar(0, [[0, 0, 0.006], [1, 0, 0.006]], 0.006)], [])
    placed = place_cage(cage, cell)
    np.testing.assert_allclose(placed.T_world_cage, sup.matrix())
    assert placed.meta["placed_by_cell"] == name
    np.testing.assert_allclose(cage.T_world_cage, np.eye(4))  # input unchanged


def test_presets_differ_by_yaw() -> None:
    short = load_cell_config("test_stand_short").cage_support
    long = load_cell_config("test_stand_long").cage_support
    assert short.yaw == pytest.approx(0.0)
    assert long.yaw == pytest.approx(math.pi / 2, abs=1e-4)
    # The cage x axis (1.80 m side) runs along world x resp. world y.
    np.testing.assert_allclose(short.matrix()[:3, 0], [1, 0, 0], atol=1e-4)
    np.testing.assert_allclose(long.matrix()[:3, 0], [0, 1, 0], atol=1e-4)


def test_add_cell_parts_to_urdf() -> None:
    cell = load_cell_config("test_stand_short")
    xml = add_cell_parts(URDF, cell)
    root = ET.fromstring(xml)
    table = next(e for e in root.findall("link") if e.get("name") == "table")
    n = len(cell_parts(cell))
    assert len(table.findall("visual")) == n + 1  # + the column
    assert len(table.findall("collision")) == n
    names = {m.get("name") for m in root.findall("material")}
    assert {"cell_floor", "cell_sawhorse_wood", "cell_profile_blue"} <= names
    # Origins are relative to the link frame (column centre at z = -0.415).
    plate = next(
        v for v in table.findall("visual") if v.get("name") == "stand_top_plate"
    )
    z = float(plate.find("origin").get("xyz").split()[2])
    assert z == pytest.approx(0.415 - 0.0125)
    with pytest.raises(KeyError):
        add_cell_parts(URDF.replace('"table"', '"desk"'), cell)


def test_cage_support_validation(tmp_path) -> None:
    data = yaml.safe_load(load_cell_config("test_stand_short").source.read_text())
    data["cage_support"]["xyz"][2] = -0.80  # beam would sit on the floor
    path = tmp_path / "low.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match="floor"):
        load_cell_config(path)
    data["cage_support"]["xyz"][2] = -0.38
    data["cage_support"]["sawhorse"]["positions"] = []
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match="positions"):
        load_cell_config(path)


def test_cell_config_without_stand(tmp_path) -> None:
    path = tmp_path / "bare.yaml"
    path.write_text(
        yaml.safe_dump(
            {"name": "bare", "table": {"size": [0.2, 0.2, 0.8], "xyz": [0, 0, -0.4]}}
        )
    )
    cell = load_cell_config(path)
    assert cell.stand is None and cell.cage_support is None
    assert [p.name for p in cell_parts(cell)] == ["floor_slab"]
    assert dataclasses.replace(cell, name="x").floor == cell.floor
