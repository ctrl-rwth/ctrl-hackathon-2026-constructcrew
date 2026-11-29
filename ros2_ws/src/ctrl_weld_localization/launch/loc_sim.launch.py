"""Cage localization in the MuJoCo cell: sim + move_group + localize_node.

    ros2 launch ctrl_weld_localization loc_sim.launch.py
    ros2 launch ctrl_weld_localization loc_sim.launch.py \
        as_built:='{"shift": 0.1, "yaw_deg": 8}' as_built_seed:=3 twin:=true
    ros2 service call /ctrl_weld/localize std_srvs/srv/Trigger

The sim places the cage on the cell's sawhorses and, with ``as_built``, moves
it like a hand-placed cage (ground truth only, ``/sim/gt/cage``). The localize
node only knows the nominal cell pose (the prior).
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
from launch_ros.actions import Node

ARGS = {
    "robot": ("gofa_crb15000_12_127", "configs/robot/<name>"),
    "camera": ("d405", "configs/camera/<name>"),
    "weld_head": ("dummy_torch", "configs/weld_head/<name>"),
    "cell": ("test_stand_short", "configs/cell/<name> (cage_support = prior)"),
    "cage": ("st1000", "configs/cage/<name> (the model)"),
    "seed": ("0", "sim seed (cage states, depth noise)"),
    "as_built": ("", "ground truth only: JSON AsBuiltParams moving the sim cage"),
    "as_built_seed": ("-1", "as-built seed (< 0: seed)"),
    "localization": ("default", "configs/localization/<name>"),
    "crossings": ("weld", "weld | top | all"),
    "visit": ("true", "hover over the OK crossings"),
    "max_visits": ("0", "0 = all"),
    "pose": ("hover", "hover (top-down) | weld (tilted weld pose)"),
    "auto_start": ("false", "localize once after start-up"),
    "assist": ("false", "wait for an RViz Publish Point click on the corner crossing"),
    "save_dir": ("", "save the survey frames (.npz per view) here"),
    "job_file": ("", "JSON progress across rounds (done crossings are skipped)"),
    "camera_decimation": ("2", "sim camera at (W, H) / n"),
    "rtf": ("1.0", "sim real-time factor (<= 0: as fast as possible)"),
    "rviz": ("false", "RViz"),
    "twin": ("false", "Rerun twin"),
}


def _setup(context: LaunchContext) -> list:
    a = {k: context.launch_configurations[k] for k in ARGS}
    bringup = Path(get_package_share_directory("ctrl_weld_bringup")) / "launch"
    moveit = Path(get_package_share_directory("ctrl_weld_moveit_config")) / "launch"
    common = {k: a[k] for k in ("robot", "camera", "weld_head", "cell")}
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(bringup / "sim.launch.py")),
            launch_arguments={
                **common,
                "cage": a["cage"],
                "seed": a["seed"],
                "as_built": a["as_built"],
                "as_built_seed": a["as_built_seed"],
                # the nozzle touches the crossing it welds (weld_standoff 0)
                "no_cage_contact_bodies": "torch_nozzle",
                "camera_decimation": a["camera_decimation"],
                "rtf": a["rtf"],
                "rviz": a["rviz"],
                "twin": a["twin"],
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(moveit / "move_group.launch.py")),
            launch_arguments={**common, "use_sim_time": "true"}.items(),
        ),
        Node(
            package="ctrl_weld_localization",
            executable="localize_node",
            parameters=[
                {
                    "robot": a["robot"],
                    "camera": a["camera"],
                    "cell": a["cell"],
                    "cage": a["cage"],
                    "localization": a["localization"],
                    "crossings": a["crossings"],
                    "visit": a["visit"].lower() == "true",
                    "max_visits": int(a["max_visits"]),
                    "pose": a["pose"],
                    "auto_start": a["auto_start"].lower() == "true",
                    "assist": a["assist"].lower() == "true",
                    "save_dir": a["save_dir"],
                    "job_file": a["job_file"],
                    "use_sim_time": True,
                }
            ],
            output="screen",
            emulate_tty=True,
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            *(
                DeclareLaunchArgument(k, default_value=v, description=d)
                for k, (v, d) in ARGS.items()
            ),
            OpaqueFunction(function=_setup),
        ]
    )
