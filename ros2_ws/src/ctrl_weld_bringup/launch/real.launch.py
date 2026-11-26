"""REAL ROBOT launch -- STUB (Phase 7). Refuses to start unless ``robot:=real``.

    ros2 launch ctrl_weld_bringup real.launch.py robot:=real

Nothing here drives hardware yet (AGENTS.md rule 4). What will be wired:

- ``abb_ros2`` (``abb_bringup``): ``abb_hardware_interface`` talking to the
  controller over EGM (UDP, joint streaming) + RWS (HTTP, state / RAPID control),
  ros2_control ``joint_trajectory_controller`` named as in ``configs/topics.yaml``
  (``/joint_trajectory_controller/follow_joint_trajectory``) and
  ``joint_state_broadcaster`` -> ``/joint_states``. Robot model and controller IP
  from ``configs/robot/<name>.yaml``; speed limited by ``motion.velocity_scaling``.
- ``realsense2_camera`` (``rs_launch.py``) with ``align_depth.enable:=true``
  -> ``/camera/color/*`` and ``/camera/aligned_depth_to_color/*``, the same
  names the sim publishes.
- ``robot_state_publisher`` with the same cell URDF (``build_cell_urdf``), wall
  time (no ``/clock``).

Until then this file only validates the ``robot`` argument and exits.
"""

from __future__ import annotations

from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction, Shutdown


def _setup(context: LaunchContext) -> list:
    robot = context.launch_configurations["robot"]
    if robot != "real":
        return [
            LogInfo(
                msg="[real.launch] REFUSING TO START: pass robot:=real explicitly to "
                "acknowledge that this targets real hardware."
            ),
            Shutdown(reason="robot:=real not given"),
        ]
    return [
        LogInfo(
            msg="[real.launch] STUB: abb_ros2 (EGM/RWS) and realsense2_camera are "
            "not wired yet (Phase 7). Nothing was started."
        ),
        Shutdown(reason="real.launch.py is a stub"),
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot",
                default_value="",
                description="must be exactly 'real' to proceed (safety interlock)",
            ),
            OpaqueFunction(function=_setup),
        ]
    )
