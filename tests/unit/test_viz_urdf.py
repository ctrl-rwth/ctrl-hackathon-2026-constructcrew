import shutil
from pathlib import Path

import numpy as np
import pytest
from ctrl_weld.urdf import (
    UrdfModel,
    find_package_share,
    make_transform,
    resolve_uri,
    rpy_to_matrix,
)
from scipy.spatial.transform import Rotation

URDF = """<?xml version="1.0"?>
<robot name="toy">
  <material name="blue"><color rgba="0 0 1 1"/></material>
  <link name="base">
    <visual><geometry><box size="0.2 0.2 0.1"/></geometry><material name="blue"/></visual>
  </link>
  <link name="link1">
    <visual>
      <origin xyz="0 0 0.25" rpy="0 0 0"/>
      <geometry><cylinder radius="0.05" length="0.5"/></geometry>
      <material name="red"><color rgba="1 0 0 1"/></material>
    </visual>
  </link>
  <link name="link2">
    <visual><geometry><mesh filename="meshes/part.stl" scale="0.001"/></geometry></visual>
    <visual><geometry><mesh filename="package://toy_pkg/m.stl" scale="1 2 3"/></geometry></visual>
  </link>
  <link name="tool"><visual><geometry><sphere radius="0.02"/></geometry></visual></link>
  <link name="finger"/>
  <joint name="j1" type="revolute">
    <origin xyz="0 0 1"/><axis xyz="0 0 1"/>
    <parent link="base"/><child link="link1"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
  <joint name="j2" type="prismatic">
    <origin xyz="1 0 0" rpy="0 0 1.5707963267948966"/><axis xyz="1 0 0"/>
    <parent link="link1"/><child link="link2"/>
    <limit lower="0" upper="0.5" effort="1" velocity="1"/>
  </joint>
  <joint name="j3" type="fixed">
    <origin xyz="0 0 0.5"/><parent link="link2"/><child link="tool"/>
  </joint>
  <joint name="j4" type="continuous">
    <axis xyz="0 0 2"/><parent link="tool"/><child link="finger"/>
    <mimic joint="j1" multiplier="-1" offset="0.1"/>
  </joint>
</robot>
"""


@pytest.fixture
def toy() -> UrdfModel:
    return UrdfModel.from_string(URDF, base_dir="/robots/toy")


def test_rpy_matches_scipy_extrinsic_xyz() -> None:
    rpy = [0.3, -0.7, 1.9]
    expected = Rotation.from_euler("xyz", rpy).as_matrix()
    np.testing.assert_allclose(rpy_to_matrix(rpy), expected, atol=1e-12)


def test_parse_tree_and_joints(toy: UrdfModel) -> None:
    assert toy.name == "toy"
    assert toy.root == "base"
    assert toy.order == ["base", "link1", "link2", "tool", "finger"]
    assert toy.joint_names == ["j1", "j2"]  # mimic j4 is not actuated
    assert toy.link_chain("finger") == ["base", "link1", "link2", "tool", "finger"]
    j1 = toy.joints["j1"]
    assert (j1.type, j1.lower, j1.upper) == ("revolute", -3.0, 3.0)
    np.testing.assert_allclose(toy.joints["j4"].axis, [0, 0, 1])  # normalised
    assert toy.joints["j4"].mimic == ("j1", -1.0, 0.1)


def test_parse_visuals(toy: UrdfModel) -> None:
    (box,) = toy.links["base"].visuals
    assert box.geometry.kind == "box"
    np.testing.assert_allclose(box.geometry.size, [0.2, 0.2, 0.1])
    assert box.color == (0.0, 0.0, 1.0, 1.0)  # named top-level material
    (cyl,) = toy.links["link1"].visuals
    assert (cyl.geometry.radius, cyl.geometry.length) == (0.05, 0.5)
    assert cyl.color == (1.0, 0.0, 0.0, 1.0)
    np.testing.assert_allclose(cyl.origin[:3, 3], [0, 0, 0.25])
    m1, m2 = toy.links["link2"].visuals
    np.testing.assert_allclose(m1.geometry.scale, [0.001] * 3)
    np.testing.assert_allclose(m2.geometry.scale, [1, 2, 3])
    assert m1.color is None
    assert toy.links["tool"].visuals[0].geometry.radius == 0.02
    assert toy.links["finger"].visuals == []


def test_fk_zero(toy: UrdfModel) -> None:
    T = toy.fk_all({})
    np.testing.assert_allclose(T["base"], np.eye(4))
    np.testing.assert_allclose(T["link1"][:3, 3], [0, 0, 1])
    np.testing.assert_allclose(T["link2"][:3, 3], [1, 0, 1], atol=1e-12)
    np.testing.assert_allclose(T["tool"][:3, 3], [1, 0, 1.5], atol=1e-12)


def test_fk_known_values(toy: UrdfModel) -> None:
    q1, q2 = np.pi / 2, 0.3
    T = toy.fk_all({"j1": q1, "j2": q2})
    # link2 = (0,0,1) + Rz(q1) @ ((1,0,0) + Rz(pi/2) @ (q2,0,0)) = (-q2, 1, 1)
    np.testing.assert_allclose(T["link2"][:3, 3], [-q2, 1, 1], atol=1e-12)
    np.testing.assert_allclose(
        T["link2"][:3, :3], rpy_to_matrix([0, 0, np.pi]), atol=1e-12
    )
    np.testing.assert_allclose(T["tool"][:3, 3], [-q2, 1, 1.5], atol=1e-12)
    # Mimic: j4 = -q1 + 0.1 about z, so finger yaw = pi + (-q1 + 0.1).
    yaw = np.pi - q1 + 0.1
    np.testing.assert_allclose(
        T["finger"][:3, :3], rpy_to_matrix([0, 0, yaw]), atol=1e-12
    )


def test_local_transforms_compose_to_fk(toy: UrdfModel) -> None:
    q = {"j1": 0.4, "j2": 0.1}
    local = toy.local_transforms(q)
    T = make_transform() @ local["link1"] @ local["link2"] @ local["tool"]
    np.testing.assert_allclose(T, toy.fk_all(q)["tool"], atol=1e-12)


def test_invalid_trees() -> None:
    two_roots = '<robot name="x"><link name="a"/><link name="b"/></robot>'
    with pytest.raises(ValueError, match="exactly one root"):
        UrdfModel.from_string(two_roots)
    bad_ref = (
        '<robot name="x"><link name="a"/><joint name="j" type="fixed">'
        '<parent link="a"/><child link="zz"/></joint></robot>'
    )
    with pytest.raises(ValueError, match="unknown"):
        UrdfModel.from_string(bad_ref)


def test_resolve_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_uri("meshes/a.stl", "/r") == Path("/r/meshes/a.stl")
    assert resolve_uri("file:///abs/a.stl") == Path("/abs/a.stl")
    assert resolve_uri("package://p/m/a.stl", package_dirs={"p": "/x"}) == Path(
        "/x/m/a.stl"
    )
    share = tmp_path / "prefix" / "share" / "ctrl_weld_fake_pkg"
    share.mkdir(parents=True)
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path / "prefix"))
    assert find_package_share("ctrl_weld_fake_pkg") == share
    assert resolve_uri("package://ctrl_weld_fake_pkg/a.stl") == share / "a.stl"
    with pytest.raises(FileNotFoundError):
        resolve_uri("package://ctrl_weld_no_such_pkg/a.stl")


ABB_SHARE = find_package_share("abb_crb15000_support")


@pytest.mark.skipif(
    ABB_SHARE is None or shutil.which("xacro") is None,
    reason="ABB support package / xacro not available (run in the container)",
)
def test_abb_crb15000_xacro_smoke() -> None:
    assert ABB_SHARE is not None
    model = UrdfModel.from_xacro(ABB_SHARE / "urdf" / "crb15000_12_127.xacro")
    assert model.root == "base_link"
    assert model.joint_names == [f"joint_{i}" for i in range(1, 7)]
    T = model.fk_all({})["tool0"]
    # 12/1.27 at zero: x = 0.534 + 0.101, z = 0.338 + 0.707 + 0.110 + 0.080 [m].
    np.testing.assert_allclose(T[:3, 3], [0.635, 0.0, 1.235], atol=1e-9)
    np.testing.assert_allclose(T[:3, 2], [1.0, 0.0, 0.0], atol=1e-9)  # tool z out
    meshes = [v.geometry for link in model.links.values() for v in link.visuals]
    assert len(meshes) == 7
    for geom in meshes:
        assert geom.kind == "mesh" and geom.filename is not None
        assert resolve_uri(geom.filename).is_file()
