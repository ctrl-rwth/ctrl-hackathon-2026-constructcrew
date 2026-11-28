"""MuJoCo cell simulation: sim_node + robot_state_publisher (+ RViz, twin, viewer).

    ros2 launch ctrl_weld_bringup sim.launch.py cage:=beam seed:=0
    ros2 launch ctrl_weld_bringup sim.launch.py cage:=mat rviz:=true twin:=true
    ros2 launch ctrl_weld_bringup sim.launch.py cage:=data/cages/beam_s3.json

``sim_node`` exposes the same boundary as the real robot + camera
(configs/topics.yaml, ADR-004). robot_state_publisher publishes the robot TF
from ``/joint_states`` with the same cell URDF (``build_cell_urdf``); the sim
publishes only the static ``world -> cage`` TF. With ``publish_clock:=true``
(default) every node here runs on sim time (``use_sim_time``).
"""

from __future__ import annotations

from pathlib import Path

import yaml
from ament_index_python.packages import (
    PackageNotFoundError,
    get_package_share_directory,
)
from launch import LaunchContext, LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGS = {
    "robot": ("gofa_crb15000_12_127", "configs/robot/<name>.yaml or a path"),
    "camera": ("d405", "configs/camera/<name>.yaml or a path"),
    "weld_head": ("dummy_torch", "configs/weld_head/<name>.yaml or a path"),
    "cell": ("default", "configs/cell/<name>.yaml or a path"),
    "cage": ("beam", "cage generator config (beam|mat|<yaml>), a cage .json, or none"),
    "seed": ("0", "cage generator + depth noise seed"),
    "rtf": ("1.0", "target real-time factor (<= 0: as fast as possible)"),
    "camera_rate": (
        "0.0",
        "camera publish rate [Hz, sim time]; 0 = camera config rate",
    ),
    "camera_decimation": ("1", "render at (W, H) / n (K scaled)"),
    "camera_noise": ("true", "depth noise model on/off"),
    "publish_clock": ("true", "publish /clock; all nodes use sim time"),
    "abort_on_contact": ("true", "abort a trajectory on robot contact"),
    "start_pose": ("auto", "auto (home, lifted until contact-free) | home"),
    "rviz": ("false", "start RViz"),
    "moveit": (
        "false",
        "start MoveIt move_group + MotionPlanning RViz, executing into MuJoCo",
    ),
    "twin": ("false", "start the Rerun twin (ctrl_weld_viz/twin.launch.py)"),
    "web_port": ("9090", "twin web viewer HTTP port"),
    "ws_port": ("9877", "twin Rerun WebSocket port"),
    "viewer": ("false", "passive MuJoCo window (X11, MUJOCO_GL=glfw)"),
}


def _truthy(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def _setup(context: LaunchContext) -> list:
    try:
        from ctrl_weld.config import CONFIG_ROOT
        from ctrl_weld.description import build_cell_urdf
    except ImportError as exc:  # pragma: no cover - environment problem
        raise RuntimeError(
            "ctrl_weld (python/) is not importable; run inside the Docker image"
        ) from exc

    a = {name: context.launch_configurations[name] for name in ARGS}
    sim_time = _truthy(a["publish_clock"])
    urdf = build_cell_urdf(a["robot"], a["camera"], a["weld_head"], a["cell"])
    topics = yaml.safe_load((Path(CONFIG_ROOT) / "topics.yaml").read_text())["robot"]
    remaps = [
        ("robot_description", topics["robot_description"]),
        ("joint_states", topics["joint_states"]),
    ]
    scene_params = {
        "robot": a["robot"],
        "camera": a["camera"],
        "weld_head": a["weld_head"],
        "cell": a["cell"],
        "cage": a["cage"],
        "seed": int(a["seed"]),
    }
    actions: list = [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[
                {
                    "robot_description": ParameterValue(urdf, value_type=str),
                    "use_sim_time": sim_time,
                }
            ],
            remappings=remaps,
            output="screen",
        ),
        Node(
            package="ctrl_weld_sim",
            executable="sim_node",
            name="sim",
            parameters=[
                {
                    **scene_params,
                    "rtf": float(a["rtf"]),
                    "camera_rate": float(a["camera_rate"]),
                    "camera_decimation": int(a["camera_decimation"]),
                    "camera_noise": _truthy(a["camera_noise"]),
                    "publish_clock": sim_time,
                    "abort_on_contact": _truthy(a["abort_on_contact"]),
                    "start_pose": a["start_pose"],
                }
            ],
            output="screen",
            emulate_tty=True,
        ),
    ]
    if _truthy(a["rviz"]):
        rviz_config = (
            Path(get_package_share_directory("ctrl_weld_description"))
            / "config"
            / "view.rviz"
        )
        actions.append(
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", str(rviz_config)],
                parameters=[{"use_sim_time": sim_time}],
                remappings=remaps,
                output="screen",
            )
        )
    if _truthy(a["viewer"]):
        actions.append(
            Node(
                package="ctrl_weld_sim",
                executable="sim_viewer",
                parameters=[scene_params],
                additional_env={"MUJOCO_GL": "glfw"},
                output="screen",
            )
        )
    if _truthy(a["moveit"]):
        from ctrl_weld.planning.moveit_config import check_generated, move_group_params

        share = Path(get_package_share_directory("ctrl_weld_moveit_config"))
        config_dir = share / "config"
        check_generated(config_dir, a["robot"])
        params = move_group_params(
            config_dir, urdf, use_sim_time=sim_time
        )
        rviz_params = {
            key: params[key]
            for key in (
                "robot_description",
                "robot_description_semantic",
                "robot_description_kinematics",
                "robot_description_planning",
                "default_planning_pipeline",
            )
        }
        actions.extend(
            [
                Node(
                    package="moveit_ros_move_group",
                    executable="move_group",
                    parameters=[params],
                    remappings=[("joint_states", topics["joint_states"])],
                    output="screen",
                ),
                Node(
                    package="rviz2",
                    executable="rviz2",
                    name="rviz_moveit",
                    arguments=["-d", str(config_dir / "moveit.rviz")],
                    parameters=[rviz_params, {"use_sim_time": sim_time}],
                    remappings=remaps,
                    output="screen",
                ),
                LogInfo(
                    msg="[sim.launch] MoveIt Execute sends FollowJointTrajectory "
                    "goals to the MuJoCo sim controller."
                ),
            ]
        )
    if _truthy(a["twin"]):
        try:
            share = Path(get_package_share_directory("ctrl_weld_viz"))
        except PackageNotFoundError:
            actions.append(
                LogInfo(
                    msg="[sim.launch] ERROR: twin:=true but package ctrl_weld_viz is "
                    "not installed (build it with `make build`); continuing without "
                    "the twin."
                )
            )
        else:
            actions.append(
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(
                        str(share / "launch" / "twin.launch.py")
                    ),
                    launch_arguments={
                        "mode": "web",
                        "web_port": a["web_port"],
                        "ws_port": a["ws_port"],
                        "use_sim_time": str(sim_time).lower(),
                        "robot": a["robot"],
                        "camera": a["camera"],
                        "weld_head": a["weld_head"],
                        "cell": a["cell"],
                    }.items(),
                )
            )
    return actions


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            *(
                DeclareLaunchArgument(name, default_value=default, description=desc)
                for name, (default, desc) in ARGS.items()
            ),
            OpaqueFunction(function=_setup),
        ]
    )
