"""ros2_control description and controller config for the real robot (ADR-006).

The real cell uses the same URDF as the sim (:func:`ctrl_weld.description.build_cell_urdf`)
plus a ``<ros2_control>`` block. ``hardware="abb"`` selects
``abb_hardware_interface/ABBSystemHardware`` (EGM joint streaming, from abb_ros2)
with ``configure_via_rws=false``: the driver then builds the robot setup from the
joints listed here, so RWS is not needed (OmniCore runs RWS 2.0, which the RWS
client of abb_ros2 was not written for). ``hardware="mock"`` selects
``mock_components/GenericSystem`` for a dry run without a robot.

Everything is derived from ``configs/robot/<name>.yaml``, so another robot config
regenerates it. Units: rad, rad/s, Hz.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import yaml

from ctrl_weld.hardware import RobotConfig, load_robot_config
from ctrl_weld.urdf import UrdfModel

HARDWARE = ("abb", "mock")
ABB_PLUGIN = "abb_hardware_interface/ABBSystemHardware"
MOCK_PLUGIN = "mock_components/GenericSystem"
# abb_hardware_interface needs exactly position + velocity, in this order.
INTERFACES = ("position", "velocity")
JOINT_STATE_BROADCASTER = "joint_state_broadcaster"


def joint_limits(urdf: str, joints: Sequence[str]) -> dict[str, tuple[float, float]]:
    """``{joint: (lower, upper)}`` [rad] from the URDF ``<limit>`` tags."""
    model = UrdfModel(urdf)
    out: dict[str, tuple[float, float]] = {}
    for name in joints:
        if name not in model.joints:
            raise ValueError(f"joint {name!r} not in URDF")
        j = model.joints[name]
        if j.lower is None or j.upper is None or not j.lower < j.upper:
            raise ValueError(f"joint {name!r} has no valid position limits")
        out[name] = (float(j.lower), float(j.upper))
    return out


def ros2_control_xml(
    robot: RobotConfig,
    limits: Mapping[str, tuple[float, float]],
    hardware: str = "abb",
    initial: Mapping[str, float] | None = None,
    name: str = "ctrl_weld_robot",
) -> str:
    """The ``<ros2_control type="system">`` element as XML text.

    ``initial`` [rad] only matters for the mock (the real driver reads the robot's
    joints over EGM before it accepts commands); it defaults to the home pose.
    """
    if hardware not in HARDWARE:
        raise ValueError(f"hardware must be one of {HARDWARE}, got {hardware!r}")
    initial = dict(robot.home if initial is None else initial)
    if hardware == "abb":
        params = {
            "configure_via_rws": "false",
            "rws_ip": robot.real.rws_ip,
            "rws_port": str(robot.real.rws_port),
            "egm_port": str(robot.real.egm_port),
            # ctrl_weld driver patch (ADR-008): refuse commands further than this
            # from the measured joint [rad] (5 deg); normal tracking lag is ~1 deg.
            "max_command_state_diff": "0.0872665",
        }
        plugin = ABB_PLUGIN
    else:
        params = {"fake_sensor_commands": "false", "state_following_offset": "0.0"}
        plugin = MOCK_PLUGIN
    lines = [f'<ros2_control name={quoteattr(name)} type="system">', "  <hardware>"]
    lines.append(f"    <plugin>{plugin}</plugin>")
    lines += [f"    <param name={quoteattr(k)}>{v}</param>" for k, v in params.items()]
    lines.append("  </hardware>")
    for joint in robot.joint_names:
        lo, hi = limits[joint]
        lines += [
            f"  <joint name={quoteattr(joint)}>",
            '    <command_interface name="position">',
            f'      <param name="min">{lo!r}</param>',
            f'      <param name="max">{hi!r}</param>',
            "    </command_interface>",
            '    <command_interface name="velocity"/>',
            '    <state_interface name="position">',
            f'      <param name="initial_value">{float(initial.get(joint, 0.0))!r}</param>',
            "    </state_interface>",
            '    <state_interface name="velocity"/>',
            "  </joint>",
        ]
    lines.append("</ros2_control>")
    return "\n".join(lines)


def add_ros2_control(urdf: str, block: str) -> str:
    """Insert a ``<ros2_control>`` block before the closing ``</robot>`` tag."""
    if "<ros2_control" in urdf:
        raise ValueError("URDF already has a <ros2_control> block")
    end = urdf.rfind("</robot>")
    if end < 0:
        raise ValueError("no </robot> tag in URDF")
    indented = "\n".join("  " + line for line in block.splitlines())
    return f"{urdf[:end]}{indented}\n{urdf[end:]}"


def real_robot_description(
    robot: str | Path | RobotConfig = "gofa_crb15000_12_127",
    camera: str = "d405",
    weld_head: str = "dummy_torch",
    cell: str = "default",
    hardware: str = "abb",
) -> str:
    """Cell URDF + ``<ros2_control>`` for ``ros2_control_node``."""
    from ctrl_weld.description import build_cell_urdf

    cfg = robot if isinstance(robot, RobotConfig) else load_robot_config(robot)
    urdf = build_cell_urdf(cfg, camera, weld_head, cell)
    block = ros2_control_xml(cfg, joint_limits(urdf, cfg.joint_names), hardware)
    return add_ros2_control(urdf, block)


def controllers_params(
    robot: RobotConfig,
    path_tolerance: float = 0.1,
    goal_tolerance: float = 0.01,
    goal_time: float = 1.0,
) -> dict[str, Any]:
    """controller_manager parameter file content (``--params-file`` YAML).

    ``path_tolerance`` [rad]: the trajectory controller aborts the goal if any
    joint lags its reference by more than this (a safety stop, not a tuning knob).
    ``goal_tolerance`` [rad] and ``goal_time`` [s] decide when a goal succeeded.
    """
    jtc = robot.controller_name
    constraints: dict[str, Any] = {
        "goal_time": goal_time,
        "stopped_velocity_tolerance": 0.02,  # rad/s
    }
    for joint in robot.joint_names:
        constraints[joint] = {"trajectory": path_tolerance, "goal": goal_tolerance}
    return {
        "controller_manager": {
            "ros__parameters": {
                "update_rate": round(robot.real.controller_rate),
                JOINT_STATE_BROADCASTER: {
                    "type": "joint_state_broadcaster/JointStateBroadcaster"
                },
                jtc: {"type": "joint_trajectory_controller/JointTrajectoryController"},
            }
        },
        jtc: {
            "ros__parameters": {
                "joints": list(robot.joint_names),
                "command_interfaces": list(INTERFACES),
                "state_interfaces": list(INTERFACES),
                "state_publish_rate": 100.0,
                "action_monitor_rate": 20.0,
                "allow_partial_joints_goal": False,
                # Hold the MEASURED pose on activation, never the last command
                # (2026-11-28 incident: a stale all-zero command was held, ADR-008).
                "set_last_command_interface_value_as_state_on_activation": False,
                "open_loop_control": False,
                "constraints": constraints,
            }
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ctrl_weld.robot.ros2_control", description=__doc__
    )
    parser.add_argument("--robot", default="gofa_crb15000_12_127")
    parser.add_argument("--camera", default="d405")
    parser.add_argument("--weld-head", default="dummy_torch")
    parser.add_argument("--cell", default="default")
    parser.add_argument("--hardware", choices=HARDWARE, default="abb")
    parser.add_argument("--urdf-out", type=Path, help="write the URDF here")
    parser.add_argument("--controllers-out", type=Path, help="write controllers YAML")
    ns = parser.parse_args(argv)
    urdf = real_robot_description(
        ns.robot, ns.camera, ns.weld_head, ns.cell, ns.hardware
    )
    params = yaml.safe_dump(
        controllers_params(load_robot_config(ns.robot)), sort_keys=False
    )
    if ns.urdf_out is None and ns.controllers_out is None:
        sys.stdout.write(urdf)
        return 0
    if ns.urdf_out is not None:
        ns.urdf_out.parent.mkdir(parents=True, exist_ok=True)
        ns.urdf_out.write_text(urdf)
    if ns.controllers_out is not None:
        ns.controllers_out.parent.mkdir(parents=True, exist_ok=True)
        ns.controllers_out.write_text(params)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
