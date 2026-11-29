"""Launch files load; real.launch.py refuses without robot:=real."""

import importlib.util
from pathlib import Path

import pytest
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import Shutdown

SHARE = Path(get_package_share_directory("ctrl_weld_bringup")) / "launch"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, SHARE / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sim_launch_args() -> None:
    mod = load("sim.launch.py")
    ld = mod.generate_launch_description()
    names = {a.name for a in ld.get_launch_arguments()}
    assert {
        "robot",
        "camera",
        "weld_head",
        "cell",
        "cage",
        "seed",
        "rviz",
        "twin",
        "viewer",
    } <= names


@pytest.mark.parametrize("robot", ["", "gofa_crb15000_12_127", "REAL"])
def test_real_launch_refuses(robot: str) -> None:
    mod = load("real.launch.py")
    ctx = LaunchContext()
    ctx.launch_configurations["robot"] = robot
    actions = mod._setup(ctx)
    assert any(isinstance(a, Shutdown) for a in actions)
    assert (
        "REFUSING" in actions[0].msg[0].text
        if hasattr(actions[0].msg[0], "text")
        else True
    )


@pytest.mark.parametrize("hardware", ["abb", "mock"])
def test_real_launch_with_real(hardware: str) -> None:
    from launch_ros.actions import Node

    mod = load("real.launch.py")
    ctx = LaunchContext()
    ctx.launch_configurations.update(
        {"robot": "real", "hardware": hardware, "moveit": "false", "twin": "false"}
    )
    actions = mod._setup(ctx)
    assert not any(isinstance(a, Shutdown) for a in actions)
    nodes = [a for a in actions if isinstance(a, Node)]
    executables = sorted(n.node_executable for n in nodes)
    expected = ["robot_state_publisher", "ros2_control_node", "spawner", "spawner"]
    if hardware == "abb":  # ADR-008: real hardware gets the RWS activation gate
        expected = ["activation_gate", *expected]
    assert executables == expected
    spawner_args = [
        [str(x) for x in n._Node__arguments]  # private: no public accessor
        for n in nodes
        if n.node_executable == "spawner"
    ]
    (jtc_args,) = [a for a in spawner_args if "joint_trajectory_controller" in a]
    # ADR-008: on real hardware the trajectory controller starts INACTIVE.
    assert ("--inactive" in jtc_args) == (hardware == "abb")


def test_real_launch_rejects_bad_hardware() -> None:
    mod = load("real.launch.py")
    ctx = LaunchContext()
    ctx.launch_configurations.update({"robot": "real", "hardware": "ur"})
    actions = mod._setup(ctx)
    assert isinstance(actions[-1], Shutdown)


def test_camera_launch_matches_topics_and_config() -> None:
    import yaml
    from ctrl_weld.config import CONFIG_ROOT
    from launch_ros.actions import Node

    mod = load("camera.launch.py")
    params = mod.realsense_params("d405")
    assert params["depth_module.color_profile"] == "848x480x30"  # D405 colour source
    assert params["depth_module.depth_profile"] == "848x480x30"
    assert params["align_depth.enable"] is True
    assert params["publish_tf"] is False  # frames come from the cell URDF
    # Node /camera in the root namespace -> /camera/color/image_raw etc.
    topics = yaml.safe_load((CONFIG_ROOT / "topics.yaml").read_text())["camera"]
    for key in ("color_image", "color_info", "depth_image", "depth_info"):
        assert (
            topics[key].startswith("/camera/") and "/camera/camera/" not in topics[key]
        )
    ctx = LaunchContext()
    (node,) = mod._setup(ctx)
    assert isinstance(node, Node) and node.node_executable == "realsense2_camera_node"


def test_real_launch_moveit_adds_move_group_and_rviz() -> None:
    from launch.actions import LogInfo
    from launch_ros.actions import Node

    mod = load("real.launch.py")
    ctx = LaunchContext()
    ctx.launch_configurations.update(
        {"robot": "real", "hardware": "mock", "moveit": "true"}
    )
    actions = mod._setup(ctx)
    executables = {a.node_executable for a in actions if isinstance(a, Node)}
    assert {"move_group", "rviz2"} <= executables
    msgs = " ".join(s.text for a in actions if isinstance(a, LogInfo) for s in a.msg)
    from ctrl_weld.hardware import load_robot_config

    cap = load_robot_config("gofa_crb15000_12_127").real.max_joint_velocity
    assert f"MoveIt: every joint capped at {cap:.3f} rad/s" in msgs
