"""ros2_control block + controller params for the real robot (ADR-006)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import pytest
import yaml
from ctrl_weld.config import CONFIG_ROOT
from ctrl_weld.hardware import load_robot_config
from ctrl_weld.robot.ros2_control import (
    ABB_PLUGIN,
    MOCK_PLUGIN,
    add_ros2_control,
    controllers_params,
    ros2_control_xml,
)

ROBOT = load_robot_config("gofa_crb15000_12_127")
LIMITS = {j: (-1.0 - i, 1.0 + i) for i, j in enumerate(ROBOT.joint_names)}


def _params(elem: ET.Element) -> dict[str, str]:
    return {p.get("name"): p.text for p in elem.find("hardware").findall("param")}


def test_real_config() -> None:
    assert ROBOT.real.egm_port == 6511
    assert ROBOT.real.rws_ip == "192.168.125.1"
    assert ROBOT.real.controller_rate == pytest.approx(250.0)


def test_abb_block_matches_driver_expectations() -> None:
    elem = ET.fromstring(ros2_control_xml(ROBOT, LIMITS, "abb"))
    assert elem.tag == "ros2_control" and elem.get("type") == "system"
    assert elem.find("hardware/plugin").text == ABB_PLUGIN
    params = _params(elem)
    # EGM only: the driver must not try to configure itself over RWS (OmniCore).
    assert params["configure_via_rws"] == "false"
    assert params["egm_port"] == "6511"
    assert float(params["max_command_state_diff"]) == pytest.approx(
        math.radians(5.0), rel=1e-5
    )
    joints = elem.findall("joint")
    assert [j.get("name") for j in joints] == list(ROBOT.joint_names)
    for i, j in enumerate(joints):
        # abb_hardware_interface requires exactly position, velocity (in order).
        assert [c.get("name") for c in j.findall("command_interface")] == [
            "position",
            "velocity",
        ]
        assert [s.get("name") for s in j.findall("state_interface")] == [
            "position",
            "velocity",
        ]
        pos = j.find("command_interface")
        lo = float(pos.find("param[@name='min']").text)
        hi = float(pos.find("param[@name='max']").text)
        assert (lo, hi) == LIMITS[ROBOT.joint_names[i]]


def test_mock_block_starts_at_home() -> None:
    elem = ET.fromstring(ros2_control_xml(ROBOT, LIMITS, "mock"))
    assert elem.find("hardware/plugin").text == MOCK_PLUGIN
    for j in elem.findall("joint"):
        init = j.find("state_interface/param[@name='initial_value']")
        assert float(init.text) == pytest.approx(ROBOT.home[j.get("name")])


def test_bad_hardware() -> None:
    with pytest.raises(ValueError, match="hardware"):
        ros2_control_xml(ROBOT, LIMITS, "ur")


def test_add_ros2_control() -> None:
    urdf = '<robot name="r"><link name="a"/></robot>'
    out = add_ros2_control(urdf, ros2_control_xml(ROBOT, LIMITS, "mock"))
    root = ET.fromstring(out)
    assert root.find("ros2_control") is not None
    with pytest.raises(ValueError, match="already"):
        add_ros2_control(out, "<ros2_control/>")
    with pytest.raises(ValueError, match="</robot>"):
        add_ros2_control("<robot/>", "<ros2_control/>")


def test_controllers_params_match_topics() -> None:
    params = controllers_params(ROBOT)
    cm = params["controller_manager"]["ros__parameters"]
    assert cm["update_rate"] == 250
    jtc_name = ROBOT.controller_name
    assert (
        cm[jtc_name]["type"] == "joint_trajectory_controller/JointTrajectoryController"
    )
    jtc = params[jtc_name]["ros__parameters"]
    assert jtc["joints"] == list(ROBOT.joint_names)
    assert jtc["command_interfaces"] == ["position", "velocity"]
    # ADR-008: hold the measured pose on activation, not the last command.
    assert jtc["set_last_command_interface_value_as_state_on_activation"] is False
    assert jtc["open_loop_control"] is False
    for j in ROBOT.joint_names:
        assert 0 < jtc["constraints"][j]["trajectory"] <= 0.2  # rad, safety abort
    topics = yaml.safe_load((CONFIG_ROOT / "topics.yaml").read_text())
    assert topics["robot"]["follow_joint_trajectory"] == (
        f"/{jtc_name}/follow_joint_trajectory"
    )
    yaml.safe_dump(params)  # serializable as a --params-file


def test_real_robot_description_from_cell() -> None:
    from ctrl_weld.robot.ros2_control import real_robot_description

    urdf = real_robot_description(hardware="abb")
    root = ET.fromstring(urdf)
    block = root.find("ros2_control")
    assert block is not None
    assert [j.get("name") for j in block.findall("joint")] == list(ROBOT.joint_names)
    # Limits come from the URDF and are finite and ordered.
    for j in block.findall("joint"):
        lo = float(j.find("command_interface/param[@name='min']").text)
        hi = float(j.find("command_interface/param[@name='max']").text)
        assert -7.0 < lo < hi < 7.0
