"""Twin without the sim: robot_state_publisher + fake sources + twin_node.

    ros2 launch ctrl_weld_viz twin_fake.launch.py                  # web viewer
    ros2 launch ctrl_weld_viz twin_fake.launch.py mode:=save:data/twin_fake.rrd
    make viz-fake [VIZ_ARGS="web_port:=9190 ws_port:=9977"]

The cell URDF comes from ``ctrl_weld.description.build_cell_urdf`` (same
config args as the twin). ``twin_fake_sources`` publishes joints, camera,
ground truth and (``fake_perception:=true``) fake perception and plans.
"""

from __future__ import annotations

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

TWIN_ARGS = [
    "mode",
    "web_port",
    "ws_port",
    "robot",
    "camera",
    "weld_head",
    "cell",
    "record",
    "log_level",
]


def _setup(context: LaunchContext) -> list:
    from ctrl_weld.description import build_cell_urdf
    from ctrl_weld.viz import live

    def arg(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    urdf = build_cell_urdf(arg("robot"), arg("camera"), arg("weld_head"), arg("cell"))
    topics = live.load_topics()
    remaps = [
        (
            "robot_description",
            live.topic(topics, "robot.robot_description", "/robot_description"),
        ),
        ("joint_states", live.topic(topics, "robot.joint_states", "/joint_states")),
    ]
    twin = (
        Path(get_package_share_directory("ctrl_weld_viz")) / "launch" / "twin.launch.py"
    )
    return [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": ParameterValue(urdf, value_type=str)}],
            remappings=remaps,
            output="log",
        ),
        Node(
            package="ctrl_weld_viz",
            executable="twin_fake_sources",
            parameters=[
                {
                    "robot": arg("robot"),
                    "camera": arg("camera"),
                    "weld_head": arg("weld_head"),
                    "cell": arg("cell"),
                    "cage": arg("cage"),
                    "seed": int(arg("seed")),
                    "fake_perception": arg("fake_perception").lower() == "true",
                }
            ],
            output="screen",
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(twin)),
            launch_arguments={
                **{name: arg(name) for name in TWIN_ARGS},
                "urdf_source": "topic",
            }.items(),
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    defaults = {
        "mode": "web",
        "web_port": "9090",
        "ws_port": "9877",
        "robot": "gofa_crb15000_12_127",
        "camera": "d405",
        "weld_head": "dummy_torch",
        "cell": "default",
        "record": "",
        "log_level": "info",
        "cage": "mat",
        "seed": "0",
        "fake_perception": "true",
    }
    return LaunchDescription(
        [
            *(DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()),
            OpaqueFunction(function=_setup),
        ]
    )
