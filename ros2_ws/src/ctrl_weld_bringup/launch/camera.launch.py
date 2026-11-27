"""RealSense D405 ROS 2 driver with the topic names from configs/topics.yaml.

    ros2 launch ctrl_weld_bringup camera.launch.py
    ros2 launch ctrl_weld_bringup camera.launch.py serial_no:=_123456789 publish_tf:=true

Runs ``realsense2_camera_node`` as ``/camera`` (empty namespace), so it publishes
``/camera/color/image_raw``, ``/camera/color/camera_info``,
``/camera/aligned_depth_to_color/image_raw`` (16UC1, mm, 0 = invalid; the driver
rescales the D405's 0.1 mm units) and ``/camera/aligned_depth_to_color/camera_info``,
the same names the sim publishes. Resolution and rate come from
``configs/camera/<camera>.yaml``. On the D405 colour comes from the depth module,
hence ``depth_module.color_profile``.

``publish_tf`` defaults to false: on the robot, the camera frames come from the
cell URDF (robot_state_publisher, hand-eye calibrated mount). Set it to true for
a standalone camera test in RViz.
"""

from __future__ import annotations

from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node

ARGS = {
    "camera": ("d405", "configs/camera/<name>.yaml or a path"),
    "serial_no": (
        "",
        "device serial, prefixed with _ (e.g. _123456789012); empty = first",
    ),
    "publish_tf": ("false", "publish the camera's internal TF (standalone tests only)"),
    "pointcloud": ("false", "publish /camera/depth/color/points"),
    "initial_reset": (
        "false",
        "hardware-reset the camera on start (helps after a crash)",
    ),
}


def _truthy(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def realsense_params(
    camera: str,
    serial_no: str = "",
    publish_tf: bool = False,
    pointcloud: bool = False,
    initial_reset: bool = False,
) -> dict:
    """Parameters for realsense2_camera_node from a camera config."""
    from ctrl_weld.hardware import load_camera_config

    cam = load_camera_config(camera)
    color = f"{cam.color.width}x{cam.color.height}x{round(cam.color.rate_hz)}"
    depth = f"{cam.depth.width}x{cam.depth.height}x{round(cam.depth.rate_hz)}"
    params = {
        "camera_name": "camera",
        "camera_namespace": "",
        "enable_color": True,
        "enable_depth": True,
        "enable_infra1": False,
        "enable_infra2": False,
        "rgb_camera.color_profile": color,  # D4xx with an RGB module
        "depth_module.color_profile": color,  # D405: colour from the depth module
        "depth_module.depth_profile": depth,
        "rgb_camera.color_format": "RGB8",
        "depth_module.color_format": "RGB8",
        "align_depth.enable": True,
        "enable_sync": True,
        "publish_tf": publish_tf,
        "pointcloud.enable": pointcloud,
        "initial_reset": initial_reset,
    }
    if serial_no:
        params["serial_no"] = serial_no
    return params


def _setup(context: LaunchContext) -> list:
    a = {n: context.launch_configurations.get(n, d) for n, (d, _) in ARGS.items()}
    return [
        Node(
            package="realsense2_camera",
            executable="realsense2_camera_node",
            name="camera",
            namespace="",
            parameters=[
                realsense_params(
                    a["camera"],
                    a["serial_no"],
                    _truthy(a["publish_tf"]),
                    _truthy(a["pointcloud"]),
                    _truthy(a["initial_reset"]),
                )
            ],
            output="screen",
            emulate_tty=True,
        )
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            *(
                DeclareLaunchArgument(n, default_value=d, description=desc)
                for n, (d, desc) in ARGS.items()
            ),
            OpaqueFunction(function=_setup),
        ]
    )
