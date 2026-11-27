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
    ctx.launch_configurations.update({"robot": "real", "hardware": hardware})
    actions = mod._setup(ctx)
    assert not any(isinstance(a, Shutdown) for a in actions)
    nodes = [a for a in actions if isinstance(a, Node)]
    executables = sorted(n.node_executable for n in nodes)
    assert executables == [
        "robot_state_publisher",
        "ros2_control_node",
        "spawner",
        "spawner",
    ]


def test_real_launch_rejects_bad_hardware() -> None:
    mod = load("real.launch.py")
    ctx = LaunchContext()
    ctx.launch_configurations.update({"robot": "real", "hardware": "ur"})
    actions = mod._setup(ctx)
    assert isinstance(actions[-1], Shutdown)
