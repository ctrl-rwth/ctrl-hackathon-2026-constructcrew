"""Cell fixtures (stand, sawhorses) and cage placement on the sawhorses."""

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
<robot name="t"><link name="world"/><link name="stand"/>
<joint name="world-stand" type="fixed"><parent link="world"/><child link="stand"/>
<origin xyz="0 0 -0.83" rpy="0 0 0"/></joint></robot>"""


def _box_corners(part) -> np.ndarray:
    """World corners of a box part."""
    half = np.array(part.size) / 2.0
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    T = part.matrix()
    return (signs * half) @ T[:3, :3].T + T[:3, 3]


@pytest.mark.parametrize("name", PRESETS)
def test_presets_load(name) -> None:
    cell = load_cell_config(name)
    assert cell.stand.height == pytest.approx(0.83)
    assert cell.floor_z == pytest.approx(-0.83)
    assert cell.stand_xyz == pytest.approx((0.0, 0.0, -0.83))
    assert cell.stand.base is not None and cell.stand.base.brace is not None
    parts = cell_parts(cell)
    names = [p.name for p in parts]
    assert len(names) == len(set(names))
    assert {p.group for p in parts} <= {"stand", "cage_support"}
    assert not any("floor" in n for n in names)  # no floor geometry


def test_stand_geometry() -> None:
    cell = load_cell_config("default")
    s, b = cell.stand, cell.stand.base
    parts = {p.name: p for p in stand_parts(cell)}
    floor = cell.floor_z
    # Top plate flush with the robot base mounting face (world z = 0).
    plate = _box_corners(parts["stand_top_plate"])
    assert plate[:, 2].max() == pytest.approx(0.0)
    # Column: centred under the base, from the top of the H base to the plate.
    col = _box_corners(parts["stand_column"])
    assert col[:, 2].min() == pytest.approx(floor + b.height + b.profile[1])
    assert col[:, 2].max() == pytest.approx(plate[:, 2].min())
    np.testing.assert_allclose(col[:, :2].max(axis=0), np.array(s.column) / 2)
    # H base: two rails along x at +-spacing/2, a crossbar along y between them.
    for side, sy in (("py", 1), ("ny", -1)):
        rail = _box_corners(parts[f"stand_rail_{side}"])
        assert rail[:, 0].max() == pytest.approx(b.rail_front)
        assert rail[:, 0].min() == pytest.approx(-b.rail_back)
        assert rail[:, 1].mean() == pytest.approx(sy * b.rail_spacing / 2)
        assert rail[:, 2].min() == pytest.approx(floor + b.height)
        for end in ("front", "back"):
            caster = parts[f"stand_caster_{side}_{end}"]
            assert caster.xyz[2] - caster.size[0] == pytest.approx(floor)  # on floor
            assert caster.xyz[1] == pytest.approx(sy * b.rail_spacing / 2)
    bar = _box_corners(parts["stand_crossbar"])
    assert bar[:, 1].max() == pytest.approx(b.rail_spacing / 2 - b.profile[0] / 2)
    assert bar[:, 0].max() == pytest.approx(b.profile[0] / 2)
    # The column stands on the crossbar.
    assert col[:, 2].min() == pytest.approx(bar[:, 2].max())
    # Braces run from the crossbar top up to the column faces (+-y).
    corners = _box_corners(parts["stand_brace_py"])
    assert corners[:, 2].min() == pytest.approx(bar[:, 2].max(), abs=0.03)
    assert corners[:, 1].min() == pytest.approx(s.column[1] / 2, abs=0.03)
    assert corners[:, 1].max() <= b.rail_spacing / 2 - b.profile[0] / 2
    # Nothing below the floor.
    for p in parts.values():
        if p.kind == "box":
            assert _box_corners(p)[:, 2].min() >= floor - 1e-9, p.name


def test_stand_options(tmp_path) -> None:
    """Braces, base and top plate are optional; without a base the column
    reaches the floor."""
    data = yaml.safe_load(load_cell_config("default").source.read_text())
    data["stand"]["base"].pop("brace")
    path = tmp_path / "nobrace.yaml"
    path.write_text(yaml.safe_dump(data))
    names = {p.name for p in stand_parts(load_cell_config(path))}
    assert "stand_crossbar" in names and not any("brace" in n for n in names)
    data["stand"].pop("base")
    data["stand"].pop("top_plate")
    path.write_text(yaml.safe_dump(data))
    cell = load_cell_config(path)
    (col,) = stand_parts(cell)
    z = _box_corners(col)[:, 2]
    assert z.min() == pytest.approx(cell.floor_z) and z.max() == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda s: s["base"]["rails"].update(spacing=0.25), "spacing"),
        (lambda s: s["base"]["brace"].update(run=0.5), "run"),
        (lambda s: s.update(height=0.15), "height"),
    ],
)
def test_stand_validation(tmp_path, mutate, match) -> None:
    data = yaml.safe_load(load_cell_config("default").source.read_text())
    mutate(data["stand"])
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match=match):
        load_cell_config(path)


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
    parts = cell_parts(cell)
    n_stand = sum(p.group == "stand" for p in parts)
    # Default: stand only (robot_description: RViz, MoveIt).
    plain = ET.fromstring(add_cell_parts(URDF, cell))
    stand = next(e for e in plain.findall("link") if e.get("name") == "stand")
    assert len(stand.findall("visual")) == len(stand.findall("collision")) == n_stand
    # With the sawhorses (MuJoCo, twin): visuals only, no collisions.
    xml = add_cell_parts(URDF, cell, groups=("stand", "cage_support"))
    root = ET.fromstring(xml)
    stand = next(e for e in root.findall("link") if e.get("name") == "stand")
    assert len(stand.findall("visual")) == len(parts)
    assert len(stand.findall("collision")) == n_stand
    names = {m.get("name") for m in root.findall("material")}
    assert {"cell_sawhorse_wood", "cell_profile_black", "cell_plate_wood"} <= names
    # Origins are relative to the stand frame (on the floor, z = -0.83 in world).
    plate = next(
        v for v in stand.findall("visual") if v.get("name") == "stand_top_plate"
    )
    z = float(plate.find("origin").get("xyz").split()[2])
    assert z == pytest.approx(0.83 - 0.0125)
    caster = next(
        v for v in stand.findall("visual") if v.get("name") == "stand_caster_py_front"
    )
    z = float(caster.find("origin").get("xyz").split()[2])
    assert z == pytest.approx(cell.stand.base.caster_diameter / 2)
    with pytest.raises(KeyError):
        add_cell_parts(URDF.replace('"stand"', '"desk"'), cell)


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


def test_cell_config_minimal(tmp_path) -> None:
    path = tmp_path / "bare.yaml"
    path.write_text(
        yaml.safe_dump(
            {"name": "bare", "stand": {"height": 0.8, "column": {"size": [0.2, 0.2]}}}
        )
    )
    cell = load_cell_config(path)
    assert cell.stand.base is None and cell.cage_support is None
    assert [p.name for p in cell_parts(cell)] == ["stand_column"]
    assert cell.floor_z == pytest.approx(-0.8)
    assert dataclasses.replace(cell, name="x").stand == cell.stand
