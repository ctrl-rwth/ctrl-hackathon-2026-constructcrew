from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import trimesh
from ctrl_weld.viz import robot as robot_mod
from ctrl_weld.viz.robot import (
    RobotLogger,
    geometry_to_trimesh,
    primitive_to_trimesh,
    trimesh_to_mesh3d,
)
from ctrl_weld.viz.urdf import Geometry, UrdfModel


def _arr(batch: object) -> np.ndarray:
    return np.asarray(batch.as_arrow_array().flatten().to_numpy())  # type: ignore[attr-defined]


def entity_paths(rrd: Path) -> set[str]:
    rec = rr.dataframe.load_recording(str(rrd))
    return {c.entity_path for c in rec.schema().component_columns()}


@pytest.fixture
def stl(tmp_path: Path) -> Path:
    path = tmp_path / "meshes" / "part.stl"
    path.parent.mkdir()
    trimesh.creation.box(extents=[1000.0, 2000.0, 3000.0]).export(path)
    return path


@pytest.fixture
def model(stl: Path) -> UrdfModel:
    urdf = f"""<robot name="arm">
      <link name="base"><visual><geometry><box size="0.2 0.2 0.1"/></geometry></visual></link>
      <link name="upper">
        <visual><geometry><mesh filename="meshes/{stl.name}" scale="0.001"/></geometry></visual>
        <visual><origin xyz="0 0 0.5"/><geometry><cylinder radius="0.03" length="1"/></geometry>
          <material name="m"><color rgba="1 0 0 1"/></material></visual>
      </link>
      <link name="tip"><visual><geometry><sphere radius="0.02"/></geometry></visual></link>
      <link name="tcp"/>
      <joint name="j1" type="revolute"><origin xyz="0 0 0.1"/><axis xyz="0 0 1"/>
        <parent link="base"/><child link="upper"/></joint>
      <joint name="j2" type="prismatic"><origin xyz="0 0 1"/><axis xyz="0 0 1"/>
        <parent link="upper"/><child link="tip"/></joint>
      <joint name="fixed" type="fixed"><origin xyz="0 0 0.05"/>
        <parent link="tip"/><child link="tcp"/></joint>
    </robot>"""
    return UrdfModel.from_string(urdf, base_dir=stl.parent.parent)


def test_primitives() -> None:
    box = primitive_to_trimesh(Geometry("box", size=np.array([0.2, 0.4, 0.6])))
    np.testing.assert_allclose(box.bounds, [[-0.1, -0.2, -0.3], [0.1, 0.2, 0.3]])
    cyl = primitive_to_trimesh(Geometry("cylinder", radius=0.05, length=0.5))
    np.testing.assert_allclose(cyl.bounds[:, 2], [-0.25, 0.25])
    np.testing.assert_allclose(cyl.bounds[1, :2], [0.05, 0.05], atol=1e-3)
    sph = primitive_to_trimesh(Geometry("sphere", radius=0.02))
    np.testing.assert_allclose(np.linalg.norm(sph.vertices, axis=1), 0.02)
    with pytest.raises(ValueError):
        primitive_to_trimesh(Geometry("mesh", filename="x.stl"))


def test_mesh_scale(stl: Path) -> None:
    geom = Geometry("mesh", filename=f"meshes/{stl.name}", scale=np.full(3, 0.001))
    mesh = geometry_to_trimesh(geom, base_dir=stl.parent.parent)
    np.testing.assert_allclose(mesh.extents, [1.0, 2.0, 3.0])
    # The cache returns copies: scaling one must not affect the next load.
    again = geometry_to_trimesh(geom, base_dir=stl.parent.parent)
    np.testing.assert_allclose(again.extents, [1.0, 2.0, 3.0])


def test_trimesh_to_mesh3d_shapes() -> None:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    arch = trimesh_to_mesh3d(mesh, (1.0, 0.5, 0.0, 0.5))
    n = len(arch.vertex_positions)
    assert n >= len(mesh.vertices)
    assert len(arch.vertex_normals) == n
    assert len(arch.triangle_indices) == len(mesh.faces)
    assert _arr(arch.triangle_indices).max() < n
    normals = _arr(arch.vertex_normals).reshape(-1, 3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)
    # Box: sharp edges are split, so every vertex normal is axis-aligned.
    box = trimesh_to_mesh3d(trimesh.creation.box())
    bn = np.abs(_arr(box.vertex_normals).reshape(-1, 3))
    np.testing.assert_allclose(np.sort(bn, axis=1)[:, :2], 0.0, atol=1e-6)


def test_entity_paths_mirror_tree(model: UrdfModel) -> None:
    logger = RobotLogger(model, root="world/robot")
    assert logger.entity_path("base") == "world/robot/base"
    assert logger.entity_path("tcp") == "world/robot/base/upper/tip/tcp"


def test_log_into_memory_recording(model: UrdfModel) -> None:
    rec = rr.new_recording("test_viz_robot")
    mem = rec.memory_recording()
    logger = RobotLogger(model, recording=rec, axes_links=["tcp"])
    logger.log_static()
    for k in range(5):
        logger.log_joint_state({"j1": 0.1 * k, "j2": 0.01 * k}, time=k * 0.1)
    logger.log_trajectory([1.0, 1.1], np.array([[0.0, 0.0], [0.2, 0.05]]))
    rec.flush()
    assert mem.num_msgs() > 0
    assert len(mem.drain_as_bytes()) > 0


def test_joint_state_logs_only_transforms(
    model: UrdfModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = rr.new_recording("test_viz_robot_calls")
    rec.memory_recording()
    logger = RobotLogger(model, recording=rec)
    logger.log_static()
    calls: list[tuple[str, object]] = []
    real_log = robot_mod.rr.log

    def spy(path: str, entity: object, *a: object, **kw: object) -> None:
        calls.append((path, entity))
        real_log(path, entity, *a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(robot_mod.rr, "log", spy)
    logger.log_joint_state({"j1": 0.3, "j2": 0.1}, time=0.0)
    assert [p for p, _ in calls] == [
        "world/robot/base/upper",
        "world/robot/base/upper/tip",
    ]
    assert all(isinstance(e, rr.Transform3D) for _, e in calls)


def test_saved_recording_has_link_entities(model: UrdfModel, tmp_path: Path) -> None:
    rrd = tmp_path / "robot.rrd"
    rec = rr.new_recording("test_viz_robot_save")
    rec.save(rrd)
    RobotLogger(model, recording=rec).log_joint_state({"j1": 0.5}, time=0.0)
    ghost = RobotLogger(
        model, root="world/ghost", color=(0, 0, 1), alpha=0.3, recording=rec
    )
    ghost.log_joint_state({"j1": -0.5}, time=0.0)
    rr.disconnect(recording=rec)
    paths = entity_paths(rrd)
    for root in ("/world/robot", "/world/ghost"):
        assert f"{root}/base/visual_0" in paths  # primitive box
        assert f"{root}/base/upper/visual_0" in paths  # STL mesh
        assert f"{root}/base/upper/visual_1" in paths  # cylinder
        assert f"{root}/base/upper/tip/tcp" in paths  # fixed joint transform
