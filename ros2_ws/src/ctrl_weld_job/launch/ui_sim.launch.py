"""Worker workflow test setup: MuJoCo sim + Rerun twin + job node with the web UI.

    ros2 launch ctrl_weld_job ui_sim.launch.py [cage:=st1000_ifc] [cell:=test_stand_short]

Then open http://localhost:8080 (UI) and, inside it, the 3D twin tab
(http://localhost:9090/?url=ws://localhost:9877). Localization is the
simulator's ground-truth cage pose (test only; ctrl_weld.job.motion_cell).
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

ARGS = {
    "robot": ("gofa_crb15000_12_127", "configs/robot/<name>.yaml"),
    "camera": ("d405", "configs/camera/<name>.yaml"),
    "weld_head": ("dummy_torch", "configs/weld_head/<name>.yaml"),
    "cell": ("test_stand_short", "configs/cell/<name>.yaml (cage on the sawhorses)"),
    "cage": ("st1000_ifc", "sim cage config; load the same cage in the UI"),
    "seed": ("0", "sim seed"),
    "params": ("default", "configs/job/<name>.yaml"),
    "ui_config": ("default", "configs/ui/<name>.yaml"),
    "twin": ("true", "start the Rerun twin and show its tab in the UI"),
    "rtf": ("1.0", "sim real-time factor"),
    "viewer": ("false", "MuJoCo viewer window (X11 on the host)"),
}


def _setup(context: LaunchContext) -> list:
    a = {k: context.launch_configurations[k] for k in ARGS}
    bringup = Path(get_package_share_directory("ctrl_weld_bringup")) / "launch"
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(bringup / "sim.launch.py")),
        launch_arguments={
            k: a[k]
            for k in (
                "robot",
                "camera",
                "weld_head",
                "cell",
                "cage",
                "seed",
                "rtf",
                "twin",
            )
        }.items(),
    )
    job = Node(
        package="ctrl_weld_job",
        executable="job_node",
        name="job",
        parameters=[
            {
                **{
                    k: a[k]
                    for k in (
                        "robot",
                        "camera",
                        "weld_head",
                        "cell",
                        "params",
                        "ui_config",
                    )
                },
                "localizer": "sim_gt",
                "twin": a["twin"].lower() in ("1", "true", "yes", "on"),
            }
        ],
        output="screen",
        emulate_tty=True,
    )
    return [sim, job]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            *(
                DeclareLaunchArgument(k, default_value=d, description=h)
                for k, (d, h) in ARGS.items()
            ),
            OpaqueFunction(function=_setup),
        ]
    )
