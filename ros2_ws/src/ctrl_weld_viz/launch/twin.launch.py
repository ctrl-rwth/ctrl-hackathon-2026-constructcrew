"""Live Rerun digital twin (``twin_node``).

    ros2 launch ctrl_weld_viz twin.launch.py                       # web viewer
    ros2 launch ctrl_weld_viz twin.launch.py mode:=save:data/twin.rrd
    ros2 launch ctrl_weld_viz twin.launch.py web_port:=9190 ws_port:=9977 \
        record:=data/twin_live.rrd use_sim_time:=true

Web mode prints ``http://localhost:<web_port>/?url=ws://localhost:<ws_port>``.
Included by ``ctrl_weld_bringup/launch/sim.launch.py`` (``twin:=true``) with
the args ``mode web_port ws_port use_sim_time robot camera weld_head cell``.
Standalone it works too: without a ``/robot_description`` publisher the node
builds the cell URDF from the config args after ``robot_description_timeout``.
``record:=<file.rrd>`` starts a second twin node in ``save:`` mode, because a
Rerun 0.22 recording has only one sink (web OR file).
"""

from __future__ import annotations

from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = {
    "mode": ("web", "Rerun sink: web | save:<file.rrd> | connect[:host:port] | spawn"),
    "web_port": ("9090", "web viewer HTTP port (web mode)"),
    "ws_port": ("9877", "Rerun WebSocket port (web mode)"),
    "use_sim_time": ("false", "use /clock (sim) for the node clock"),
    "robot": ("gofa_crb15000_12_127", "configs/robot/<name> (URDF fallback)"),
    "camera": ("d405", "configs/camera/<name> (URDF fallback)"),
    "weld_head": ("dummy_torch", "configs/weld_head/<name> (URDF fallback)"),
    "cell": ("default", "configs/cell/<name> (URDF fallback)"),
    "urdf_source": ("auto", "auto (topic, then config) | topic | config"),
    "show_ground_truth": ("true", "log /sim/gt/* under world/gt"),
    "record": ("", "also record to this .rrd with a second node (empty = off)"),
    "log_level": ("info", "ROS log level of the twin node (debug: callback costs)"),
}


def _nodes(context: LaunchContext) -> list[Node]:
    def arg(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    def truthy(name: str) -> bool:
        return arg(name).strip().lower() in ("1", "true", "yes", "on")

    params = {
        "mode": arg("mode"),
        "web_port": int(arg("web_port")),
        "ws_port": int(arg("ws_port")),
        "use_sim_time": truthy("use_sim_time"),
        "robot": arg("robot"),
        "camera": arg("camera"),
        "weld_head": arg("weld_head"),
        "cell": arg("cell"),
        "urdf_source": arg("urdf_source"),
        "show_ground_truth": truthy("show_ground_truth"),
    }
    ros_args = ["--log-level", f"twin:={arg('log_level')}"]
    nodes = [
        Node(
            package="ctrl_weld_viz",
            executable="twin_node",
            name="twin",
            parameters=[params],
            ros_arguments=ros_args,
            output="screen",
            emulate_tty=True,
        )
    ]
    record = arg("record").strip()
    if record:
        nodes.append(
            Node(
                package="ctrl_weld_viz",
                executable="twin_node",
                name="twin_recorder",
                parameters=[{**params, "mode": f"save:{record}"}],
                output="screen",
            )
        )
    return nodes


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            *(
                DeclareLaunchArgument(name, default_value=value, description=desc)
                for name, (value, desc) in ARGS.items()
            ),
            OpaqueFunction(function=_nodes),
        ]
    )
