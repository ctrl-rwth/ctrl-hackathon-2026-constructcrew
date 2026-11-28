"""Cell URDF generation (needs xacro + the ABB description: Docker image)."""

import itertools
import re

import numpy as np
import pytest
from ctrl_weld.description import (
    add_inertials,
    build_cell_urdf,
    cell_xacro_args,
    cell_xacro_path,
    main,
    missing_inertials,
    package_share_dir,
    xacro_available,
)
from ctrl_weld.hardware import Inertial, load_camera_config, load_weld_head_config
from ctrl_weld.urdf import UrdfModel


def _abb_available() -> bool:
    try:
        package_share_dir("abb_crb15000_support")
    except FileNotFoundError:
        return False
    return True


needs_xacro = pytest.mark.skipif(
    not (xacro_available() and _abb_available()),
    reason="xacro / abb_crb15000_support not available (run in Docker)",
)


@needs_xacro
def test_xacro_defaults_match_default_configs() -> None:
    """The <xacro:arg> defaults in cell.urdf.xacro equal the default YAML configs."""
    text = cell_xacro_path().read_text()
    defaults = dict(re.findall(r'<xacro:arg name="([^"]+)" default="([^"]*)"/>', text))
    args = cell_xacro_args()
    assert set(defaults) == set(args)
    share = str(package_share_dir("abb_crb15000_support"))
    for key, value in args.items():
        default = defaults[key].replace("$(find abb_crb15000_support)", share)
        try:
            ok = np.allclose(
                [float(v) for v in default.split()], [float(v) for v in value.split()]
            )
        except ValueError:
            ok = default == value
        assert ok, f"{key}: xacro default {default!r} != config {value!r}"


@needs_xacro
def test_default_cell() -> None:
    urdf = build_cell_urdf()
    model = UrdfModel(urdf)
    assert model.root == "world"
    assert missing_inertials(urdf) == []
    head = load_weld_head_config("dummy_torch")
    np.testing.assert_allclose(
        model.fk("weld_tcp", base="tool0"), head.tcp_in_mount(), atol=1e-9
    )
    cam = load_camera_config("d405")
    np.testing.assert_allclose(
        model.fk("camera_color_optical_frame", base="tool0"),
        cam.optical_in_parent(),
        atol=1e-9,
    )
    # Collision primitives are inflated by the margin, visuals are nominal.
    nozzle = model.links["torch_nozzle"]
    r_vis = float(nozzle.find("visual/geometry/cylinder").get("radius"))
    r_col = float(nozzle.find("collision/geometry/cylinder").get("radius"))
    assert r_col - r_vis == pytest.approx(head.collision_margin)
    # Nozzle collision does not reach past the nozzle tip (nozzle_tip_margin = 0).
    col = nozzle.find("collision")
    z = float(col.find("origin").get("xyz").split()[2])
    length = float(col.find("geometry/cylinder").get("length"))
    assert z + length / 2 == pytest.approx(head.nozzle.length)


def _cylinder_ends(elem) -> tuple[np.ndarray, np.ndarray, float]:
    """End points (link frame) and radius of a <visual>/<collision> cylinder."""
    origin = elem.find("origin")
    xyz = np.array([float(v) for v in origin.get("xyz").split()])
    rpy = np.array([float(v) for v in origin.get("rpy", "0 0 0").split()])
    cyl = elem.find("geometry/cylinder")
    half = float(cyl.get("length")) / 2
    # Neck cylinders are only pitched (rpy = 0, phi, 0).
    assert rpy[0] == pytest.approx(0) and rpy[2] == pytest.approx(0)
    axis = np.array([np.sin(rpy[1]), 0.0, np.cos(rpy[1])])
    return xyz - half * axis, xyz + half * axis, float(cyl.get("radius"))


@needs_xacro
def test_weld_head_shape() -> None:
    """The bent neck is a closed chain of cylinders from the body to the nozzle,
    and the clamp bracket / hose box / camera block hang off tool0."""
    head = load_weld_head_config("dummy_torch")
    model = UrdfModel(build_cell_urdf())
    visuals = model.links["torch_neck"].element.findall("visual")
    assert len(visuals) == 1 + head.neck.bend_segments + 1  # lead, arc, straight
    ends = [_cylinder_ends(v) for v in visuals]
    np.testing.assert_allclose(ends[0][0], [0, 0, 0], atol=1e-9)
    for (_, end, r), (start, _, _) in itertools.pairwise(ends):
        # chords are lengthened by r tan(half angle) at each end to close the joint
        assert np.linalg.norm(end - start) < r
    neck_T_nozzle = model.fk("torch_nozzle", base="torch_neck")
    np.testing.assert_allclose(ends[-1][1], neck_T_nozzle[:3, 3], atol=1e-9)
    # Collision: every neck visual has an inflated twin.
    cols = model.links["torch_neck"].element.findall("collision")
    assert len(cols) == len(visuals)
    for vis, col in zip(visuals, cols, strict=True):
        r_vis = float(vis.find("geometry/cylinder").get("radius"))
        r_col = float(col.find("geometry/cylinder").get("radius"))
        assert r_col - r_vis == pytest.approx(head.collision_margin)
    # Clamp bracket: three inflated boxes, frame = tool0.
    bracket = model.links["torch_bracket"]
    assert len(bracket.element.findall("collision")) == 3
    np.testing.assert_allclose(
        model.fk("torch_bracket", base="tool0"), np.eye(4), atol=1e-12
    )
    for name in ("torch_cable_box", "camera_bracket", "weld_adapter"):
        assert model.links[name].find("collision") is not None, name
    box_cols = model.links["torch_cable_box"].element.findall("collision")
    assert len(box_cols) == 2  # box + hose stub


@needs_xacro
def test_test_stand_cell_urdf() -> None:
    """Stand details, floor and sawhorses are geometry of the static link `table`."""
    urdf = build_cell_urdf(cell="test_stand_short")
    model = UrdfModel(urdf)
    table = model.links["table"]
    visuals = {v.name: v for v in table.visuals}
    assert {
        "floor_slab",
        "stand_top_plate",
        "sawhorse_0_beam",
        "sawhorse_1_leg_pp",
    } <= set(visuals)
    # Named materials resolve to colours (RViz, Rerun twin).
    assert visuals["sawhorse_0_beam"].color[0] > 0.8
    # Every part also has a collision element (MoveIt, MuJoCo).
    assert len(table.element.findall("collision")) == len(table.visuals)
    default = UrdfModel(build_cell_urdf()).links["table"]
    assert not any("sawhorse" in (v.name or "") for v in default.visuals)


@needs_xacro
def test_cli_writes_file(tmp_path) -> None:
    out = tmp_path / "cell.urdf"
    assert main(["--camera", "d405", "--out", str(out)]) == 0
    assert "camera_color_optical_frame" in out.read_text()


def test_add_inertials() -> None:
    urdf = '<robot name="r"><link name="a"/><link name="b"><inertial/></link></robot>'
    out = add_inertials(
        urdf, {"a": Inertial(1.0, (0.1, 0, 0), (0.1, 0.1, 0.1, 0, 0, 0))}
    )
    assert '<mass value="1.0"' in out
    with pytest.raises(ValueError, match="already"):
        add_inertials(urdf, {"b": Inertial(1.0, (0, 0, 0), (0.1, 0.1, 0.1, 0, 0, 0))})
    with pytest.raises(KeyError, match="unknown link"):
        add_inertials(urdf, {"c": Inertial(1.0, (0, 0, 0), (0.1, 0.1, 0.1, 0, 0, 0))})


def test_missing_inertials_ignores_static_links() -> None:
    urdf = """<robot name="r">
      <link name="world"/><link name="table"><collision/></link><link name="arm"><visual/></link>
      <joint name="t" type="fixed"><parent link="world"/><child link="table"/></joint>
      <joint name="j" type="revolute"><parent link="world"/><child link="arm"/></joint>
    </robot>"""
    assert missing_inertials(urdf) == ["arm"]
