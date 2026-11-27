import math

import numpy as np
import pytest
from ctrl_weld.urdf import UrdfModel, matrix_to_rpy, rpy_to_matrix

URDF = """<robot name="two_link">
  <link name="base"/><link name="a"/><link name="b"/><link name="tip"/>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="a"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" velocity="1" effort="0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="a"/><child link="b"/>
    <origin xyz="1 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
  </joint>
  <joint name="fixed" type="fixed">
    <parent link="b"/><child link="tip"/>
    <origin xyz="1 0 0" rpy="0 0 0"/>
  </joint>
</robot>"""


def test_fk_two_link() -> None:
    model = UrdfModel(URDF)
    assert model.root == "base"
    assert [j.name for j in model.movable_joints] == ["j1", "j2"]
    np.testing.assert_allclose(model.fk("tip")[:3, 3], [2, 0, 0.5])
    pose = model.fk("tip", {"j1": math.pi / 2, "j2": math.pi / 2})
    # j1 turns the arm to +y; j2 (about the rotated y = -x world) tilts the tip down.
    np.testing.assert_allclose(pose[:3, 3], [0, 1, -0.5], atol=1e-12)
    np.testing.assert_allclose(model.fk("tip", base="b")[:3, 3], [1, 0, 0])
    assert model.joints["j1"].upper == 3.0
    assert model.is_descendant("tip", "a") and not model.is_descendant("a", "tip")


def test_unknown_link() -> None:
    with pytest.raises(KeyError):
        UrdfModel(URDF).fk("nope")


@pytest.mark.parametrize("rpy", [(0.1, 0.2, 0.3), (-2.0, 1.2, 3.0), (0.0, -1.5, 0.7)])
def test_rpy_round_trip(rpy: tuple[float, float, float]) -> None:
    np.testing.assert_allclose(
        rpy_to_matrix(matrix_to_rpy(rpy_to_matrix(rpy))), rpy_to_matrix(rpy)
    )


def test_cell_fk_matches_golden() -> None:
    """FK of the default cell URDF (CRB 15000-12/1.27) at fixed joint configs.

    Regenerate ``data/cell_fk_golden.json`` only for a deliberate model change.
    """
    import json
    from pathlib import Path

    from ctrl_weld.description import build_cell_urdf, xacro_available

    if not xacro_available():
        pytest.skip("xacro not available")
    gold = json.loads((Path(__file__).parent / "data/cell_fk_golden.json").read_text())
    model = UrdfModel(build_cell_urdf())
    assert [j.name for j in model.movable_joints] == gold["joints"]
    for case in gold["cases"]:
        for tip, key in (("weld_tcp", "tcp"), ("camera_color_optical_frame", "cam")):
            np.testing.assert_allclose(
                model.fk(tip, case["q"]), case[key], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                model.fk_all(case["q"])[tip], case[key], atol=1e-12, rtol=0
            )
