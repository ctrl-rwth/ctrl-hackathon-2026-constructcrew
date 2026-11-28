"""colcon tests for ctrl_weld_description.

Every robot x camera config must process through xacro, contain the expected
links/joints, carry inertials on all moving links with geometry, and hang the
weld head + camera off the robot's tool mount. Uses the repo's pure-Python
``ctrl_weld`` package (on PYTHONPATH inside the Docker image).
"""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory

ctrl_weld = pytest.importorskip("ctrl_weld")

from ctrl_weld.config import CONFIG_ROOT
from ctrl_weld.description import build_cell_urdf, missing_inertials, run_xacro
from ctrl_weld.hardware import (
    load_camera_config,
    load_robot_config,
    load_weld_head_config,
)
from ctrl_weld.urdf import UrdfModel

PACKAGE = "ctrl_weld_description"
ROBOTS = sorted(p.stem for p in (CONFIG_ROOT / "robot").glob("*.yaml"))
CAMERAS = sorted(p.stem for p in (CONFIG_ROOT / "camera").glob("*.yaml"))
WELD_HEADS = sorted(p.stem for p in (CONFIG_ROOT / "weld_head").glob("*.yaml"))
TOOL_LINKS = ["weld_adapter", "torch_body", "torch_neck", "torch_nozzle", "weld_tcp"]
CAMERA_LINKS = ["camera_link", "camera_color_frame", "camera_color_optical_frame"]


def test_configs_present() -> None:
    assert ROBOTS == ["gofa_crb15000_12_127"]
    assert CAMERAS == ["d405"]
    assert "dummy_torch" in WELD_HEADS


def test_installed_xacro_defaults_process() -> None:
    share = Path(get_package_share_directory(PACKAGE))
    urdf = run_xacro(share / "urdf" / "cell.urdf.xacro")
    model = UrdfModel(urdf)
    assert {"world", "stand", "weld_tcp", "camera_color_optical_frame"} <= set(
        model.links
    )
    assert (share / "launch" / "view.launch.py").exists()
    assert (share / "config" / "view.rviz").exists()


@pytest.mark.parametrize(("robot", "camera"), list(itertools.product(ROBOTS, CAMERAS)))
def test_cell_urdf(robot: str, camera: str) -> None:
    robot_cfg = load_robot_config(robot)
    urdf = build_cell_urdf(robot, camera, "dummy_torch")
    model = UrdfModel(urdf)

    assert model.root == "world"
    for joint in robot_cfg.joint_names:
        assert joint in model.joints and model.joints[joint].movable, joint
    assert [j.name for j in model.movable_joints] == list(robot_cfg.joint_names)
    for link in [*TOOL_LINKS, *CAMERA_LINKS, "stand", robot_cfg.base_frame]:
        assert link in model.links, link

    # Tool chain and camera hang off the robot's tool mount.
    for tip in [
        "weld_tcp",
        "camera_color_optical_frame",
        "torch_cable_box",
        "torch_bracket",
        "camera_bracket",
    ]:
        assert model.is_descendant(tip, robot_cfg.tool_mount_frame), tip
    chain = [j.name for j in model.chain("weld_tcp")]
    assert all(j in chain for j in robot_cfg.joint_names)

    # Every moving link with geometry has mass (its own inertial or one it is
    # fixed to: the tool links hang off weld_adapter); the arm links all do.
    assert missing_inertials(urdf) == []
    for link in ["link_1", "link_2", "link_3", "link_4", "link_5", "link_6"]:
        assert model.links[link].find("inertial") is not None, link

    # Optical frame is REP-103 (z forward = camera_link x).
    link_T_opt = model.fk("camera_color_optical_frame", base="camera_link")
    np.testing.assert_allclose(link_T_opt[:3, 2], [1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(link_T_opt[:3, 0], [0.0, -1.0, 0.0], atol=1e-9)


@pytest.mark.parametrize("weld_head", WELD_HEADS)
def test_tcp_matches_config(weld_head: str) -> None:
    urdf = build_cell_urdf("gofa_crb15000_12_127", "d405", weld_head)
    model = UrdfModel(urdf)
    expected = load_weld_head_config(weld_head).tcp_in_mount()
    np.testing.assert_allclose(model.fk("weld_tcp", base="tool0"), expected, atol=1e-9)


def test_camera_mount_matches_config() -> None:
    cam = load_camera_config("d405")
    model = UrdfModel(build_cell_urdf(camera=cam))
    got = model.fk("camera_color_optical_frame", base=cam.mount_parent)
    np.testing.assert_allclose(got, cam.optical_in_parent(), atol=1e-9)


def test_launch_description_loads() -> None:
    share = Path(get_package_share_directory(PACKAGE))
    spec = importlib.util.spec_from_file_location(
        "view_launch", share / "launch" / "view.launch.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = {
        a.name for a in module.generate_launch_description().get_launch_arguments()
    }
    assert {"robot", "camera", "weld_head", "rviz"} <= names
