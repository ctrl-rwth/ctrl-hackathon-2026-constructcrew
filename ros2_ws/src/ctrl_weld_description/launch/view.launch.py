"""View the ctrl_weld cell: robot_state_publisher + joint_state_publisher (+ RViz).

    ros2 launch ctrl_weld_description view.launch.py \
        robot:=gofa_crb15000_12_127 camera:=d405 weld_head:=dummy_torch rviz:=true

The URDF comes from ``ctrl_weld.description.build_cell_urdf`` (configs/*.yaml,
including the robot inertial estimates). joint_state_publisher (no GUI)
publishes the robot config's home pose. Topic names come from configs/topics.yaml.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

PACKAGE = "ctrl_weld_description"


def _setup(context: LaunchContext) -> list:
    try:
        from ctrl_weld.config import CONFIG_ROOT
        from ctrl_weld.description import build_cell_urdf
        from ctrl_weld.hardware import load_robot_config
    except ImportError as exc:  # pragma: no cover - environment problem
        raise RuntimeError(
            "ctrl_weld (python/) is not importable; run inside the Docker image "
            "(entrypoint puts /ws/python on PYTHONPATH)"
        ) from exc

    def arg(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    robot_cfg = load_robot_config(arg("robot"))
    urdf = build_cell_urdf(robot_cfg, arg("camera"), arg("weld_head"), arg("cell"))
    topics = yaml.safe_load((Path(CONFIG_ROOT) / "topics.yaml").read_text())["robot"]
    remaps = [
        ("robot_description", topics["robot_description"]),
        ("joint_states", topics["joint_states"]),
    ]
    rviz_config = Path(get_package_share_directory(PACKAGE)) / "config" / "view.rviz"
    return [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": ParameterValue(urdf, value_type=str)}],
            remappings=remaps,
            output="screen",
        ),
        Node(
            package="joint_state_publisher",
            executable="joint_state_publisher",
            parameters=[{"zeros": dict(robot_cfg.home), "rate": 20}],
            remappings=remaps,
            output="screen",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", str(rviz_config)],
            remappings=remaps,
            condition=IfCondition(LaunchConfiguration("rviz")),
            output="screen",
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot",
                default_value="gofa_crb15000_12_127",
                description="configs/robot/<name>.yaml or a path",
            ),
            DeclareLaunchArgument(
                "camera",
                default_value="d405",
                description="configs/camera/<name>.yaml or a path",
            ),
            DeclareLaunchArgument(
                "weld_head",
                default_value="dummy_torch",
                description="configs/weld_head/<name>.yaml or a path",
            ),
            DeclareLaunchArgument(
                "cell",
                default_value="default",
                description="configs/cell/<name>.yaml or a path",
            ),
            DeclareLaunchArgument(
                "rviz",
                default_value="false",
                description="start RViz (RobotModel + TF)",
            ),
            OpaqueFunction(function=_setup),
        ]
    )
