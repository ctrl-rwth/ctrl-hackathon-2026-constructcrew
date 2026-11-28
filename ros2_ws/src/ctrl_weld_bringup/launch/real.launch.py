"""REAL ROBOT: ros2_control with abb_hardware_interface (EGM) for the CRB 15000.

    ros2 launch ctrl_weld_bringup real.launch.py robot:=real                 # robot
    ros2 launch ctrl_weld_bringup real.launch.py robot:=real hardware:=mock  # dry run

Refuses to start unless ``robot:=real`` (AGENTS.md rule 4). Starts nothing that
moves by itself: the robot only moves when a client sends a FollowJointTrajectory
goal to ``/joint_trajectory_controller/follow_joint_trajectory``, the same boundary
as the sim (ADR-004), so MoveIt, the planner and the twin are unchanged.

- ``ros2_control_node`` with ``abb_hardware_interface/ABBSystemHardware`` (abb_ros2,
  ``configure_via_rws=false``): listens for the controller's EGM UDP stream on
  ``egm_port`` (configs/robot ``real.egm_port``, 6511) and streams joint
  references back at ``real.controller_rate`` (250 Hz). Start the RAPID module
  ``ctrl_weld_bringup/rapid/CtrlWeldEGM.mod`` on the controller first or within
  ~50 s (the driver waits for the first EGM message, then gives up).
- ``joint_state_broadcaster`` -> ``/joint_states``; ``joint_trajectory_controller``
  (path tolerance aborts a goal on large tracking error).
- ``robot_state_publisher`` with the same cell URDF as the sim (+ ``<ros2_control>``).
- The RealSense D405 driver (``camera.launch.py``, ``camera_driver:=false`` to
  skip); camera TF comes from the cell URDF.
- The Rerun twin (default ``twin:=true``); optional ``rviz:=true``.
- ``moveit:=true`` (default): ``move_group`` (ctrl_weld_moveit_config, wall time) and RViz
  with the MotionPlanning panel (drag the goal, Plan, Execute). Every joint is
  capped at ``real.max_joint_velocity`` / ``max_joint_acceleration`` (below the
  RAPID speed cap), whatever the RViz scaling sliders say.

Speed: nothing here limits speed. Limits come from the clients (MoveIt scaling
``motion.velocity_scaling``, ``jog_joint`` caps), the RAPID module
(``\\MaxSpeedDeviation``, deg/s, enforced by the controller) and the GoFa's
safety controller. See docs/real_robot.md.
"""

from __future__ import annotations

import tempfile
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
    Shutdown,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGS = {
    "robot": ("", "must be exactly 'real' (safety interlock)"),
    "hardware": ("abb", "abb (EGM to the controller) | mock (no robot, dry run)"),
    "robot_config": ("gofa_crb15000_12_127", "configs/robot/<name>.yaml or a path"),
    "camera": ("d405", "configs/camera/<name>.yaml or a path"),
    "weld_head": ("dummy_torch", "configs/weld_head/<name>.yaml or a path"),
    "cell": ("default", "configs/cell/<name>.yaml or a path"),
    "egm_port": ("", "UDP port for EGM on this PC (default: robot config)"),
    "rviz": ("false", "start RViz (robot model only; moveit:=true has its own)"),
    "moveit": (
        "true",
        "start move_group + RViz MotionPlanning (joints capped at real.max_joint_*)",
    ),
    "twin": ("true", "start the Rerun twin"),
    "web_port": ("9090", "twin web viewer HTTP port"),
    "ws_port": ("9877", "twin Rerun WebSocket port"),
    "camera_driver": ("true", "start the RealSense D405 driver (camera.launch.py)"),
    "gate": (
        "auto",
        (
            "rws: trajectory controller starts INACTIVE and activation_gate enables it "
            "only if /joint_states match the robot's RWS joints (default for "
            "hardware:=abb); none: active at once (default for mock; offline tests)"
        ),
    ),
}


def _truthy(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def _refuse(msg: str, reason: str) -> list:
    return [
        LogInfo(msg=f"[real.launch] REFUSING TO START: {msg}"),
        Shutdown(reason=reason),
    ]


def _setup(context: LaunchContext) -> list:
    a = {
        name: context.launch_configurations.get(name, d)
        for name, (d, _) in ARGS.items()
    }
    if a["robot"] != "real":
        return _refuse(
            "pass robot:=real explicitly to acknowledge that this targets real "
            "hardware (use hardware:=mock for a dry run).",
            "robot:=real not given",
        )
    if a["hardware"] not in ("abb", "mock"):
        return _refuse(
            f"hardware must be abb or mock, got {a['hardware']!r}", "bad hardware"
        )

    from dataclasses import replace

    from ctrl_weld.config import CONFIG_ROOT
    from ctrl_weld.description import build_cell_urdf
    from ctrl_weld.hardware import load_robot_config
    from ctrl_weld.robot.ros2_control import (
        JOINT_STATE_BROADCASTER,
        add_ros2_control,
        controllers_params,
        joint_limits,
        ros2_control_xml,
    )

    robot = load_robot_config(a["robot_config"])
    if a["egm_port"]:
        robot = replace(robot, real=replace(robot.real, egm_port=int(a["egm_port"])))
    urdf = build_cell_urdf(robot, a["camera"], a["weld_head"], a["cell"])
    urdf = add_ros2_control(
        urdf,
        ros2_control_xml(robot, joint_limits(urdf, robot.joint_names), a["hardware"]),
    )
    params_file = Path(tempfile.mkdtemp(prefix="ctrl_weld_real_")) / "controllers.yaml"
    params_file.write_text(yaml.safe_dump(controllers_params(robot), sort_keys=False))

    topics = yaml.safe_load((Path(CONFIG_ROOT) / "topics.yaml").read_text())["robot"]
    remaps = [
        ("robot_description", topics["robot_description"]),
        ("joint_states", topics["joint_states"]),
    ]
    jtc = robot.controller_name
    gate = (
        a["gate"]
        if a["gate"] != "auto"
        else ("rws" if a["hardware"] == "abb" else "none")
    )
    if gate not in ("rws", "none"):
        return _refuse(f"gate must be auto, rws or none, got {a['gate']!r}", "bad gate")
    actions: list = [
        LogInfo(
            msg=f"[real.launch] hardware={a['hardware']} robot={robot.name} "
            + (
                f"EGM: listening on UDP {robot.real.egm_port}; start CtrlWeldEGM.mod "
                "on the controller (ROB_1 transmission protocol -> this PC)."
                if a["hardware"] == "abb"
                else "MOCK hardware: no robot is connected."
            )
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": ParameterValue(urdf, value_type=str)}],
            remappings=remaps,
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            parameters=[str(params_file)],
            remappings=[
                ("~/robot_description", topics["robot_description"]),
                ("joint_states", topics["joint_states"]),
            ],
            output="screen",
            emulate_tty=True,
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            arguments=[
                JOINT_STATE_BROADCASTER,
                "--controller-manager",
                "/controller_manager",
            ],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            arguments=[jtc, "--controller-manager", "/controller_manager"]
            + (["--inactive"] if gate == "rws" else []),
            output="screen",
        ),
    ]
    if gate == "rws":
        actions.append(
            Node(
                package="ctrl_weld_bringup",
                executable="activation_gate",
                arguments=["--controller", jtc, "--robot", a["robot_config"]],
                output="screen",
                emulate_tty=True,
            )
        )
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
                remappings=remaps,
                output="screen",
            )
        )
    if _truthy(a["moveit"]):
        actions += _moveit_actions(robot, a, remaps)
    if _truthy(a["twin"]):
        try:
            share = Path(get_package_share_directory("ctrl_weld_viz"))
        except PackageNotFoundError:
            actions.append(
                LogInfo(msg="[real.launch] ctrl_weld_viz not built; no twin.")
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
                        "use_sim_time": "false",
                        "robot": robot.name,
                        "camera": a["camera"],
                        "weld_head": a["weld_head"],
                        "cell": a["cell"],
                    }.items(),
                )
            )
    if _truthy(a["camera_driver"]):
        share = Path(get_package_share_directory("ctrl_weld_bringup"))
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    str(share / "launch" / "camera.launch.py")
                ),
                launch_arguments={"camera": a["camera"]}.items(),
            )
        )
    return actions


def _moveit_actions(robot, a: dict[str, str], remaps: list) -> list:
    """move_group (wall time, capped joint limits) + RViz MotionPlanning."""
    from ctrl_weld.description import build_cell_urdf
    from ctrl_weld.planning.moveit_config import check_generated, move_group_params

    share = Path(get_package_share_directory("ctrl_weld_moveit_config"))
    config_dir = share / "config"
    check_generated(config_dir, robot.name)
    # Plain cell URDF (no <ros2_control>), same geometry as robot_state_publisher.
    urdf = build_cell_urdf(robot, a["camera"], a["weld_head"], a["cell"])
    caps = (robot.real.max_joint_velocity, robot.real.max_joint_acceleration)
    params = move_group_params(
        config_dir,
        urdf,
        use_sim_time=False,
        joint_caps=caps,
        joint_window=robot.joint_window,
    )
    rviz_params = {
        k: params[k]
        for k in (
            "robot_description",
            "robot_description_semantic",
            "robot_description_kinematics",
            "robot_description_planning",
            # The MotionPlanning panel's initial "Planning Library" (else Pilz,
            # which refuses requests without a planner id).
            "default_planning_pipeline",
        )
    }
    return [
        LogInfo(
            msg=f"[real.launch] MoveIt: every joint capped at {caps[0]:.3f} rad/s, "
            f"{caps[1]:.3f} rad/s^2"
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            parameters=[params],
            remappings=[("joint_states", remaps[1][1])],
            output="screen",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz_moveit",
            arguments=["-d", str(config_dir / "moveit.rviz")],
            parameters=[rviz_params],
            output="screen",
        ),
    ]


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
