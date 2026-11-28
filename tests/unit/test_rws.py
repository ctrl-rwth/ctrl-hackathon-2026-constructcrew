"""RWS 2.0 response parsing (responses recorded from the hackathon OmniCore)."""

from __future__ import annotations

import json

import pytest
from ctrl_weld.calib.poses import parse_pose
from ctrl_weld.robot.rws import (
    Panel,
    RobotState,
    RwsError,
    parse_jointtarget,
    parse_panel_value,
    parse_robtarget,
)

JOINTS = json.loads(
    '{ "state" : [ { "_type" : "ms-jointtarget", "_title" : "ROB_1", "rax_1" : "21.654857635498",'
    ' "rax_2" : "20.902515411377", "rax_3" : "9.02303600311279", "rax_4" : "168.058853149414",'
    ' "rax_5" : "-22.8806571960449", "rax_6" : "211.599319458008", "eax_a" : "0" } ]}'
)
ROBTARGET = json.loads(
    '{ "state" : [ { "_type" : "ms-robtargets", "_title" : "ROB_1", "x" : "725.164771080017",'
    ' "y" : "262.648940086365", "z" : "703.826546669006", "q1" : "0.317331671714783",'
    ' "q2" : "0.00741360848769546", "q3" : "0.944740474224091", "q4" : "0.0819215923547745",'
    ' "cf1" : "0" } ]}'
)


def test_parse_responses() -> None:
    j = parse_jointtarget(JOINTS)
    assert j[0] == pytest.approx(21.654857635498) and j[5] == pytest.approx(
        211.599319458008
    )
    t = parse_robtarget(ROBTARGET)
    assert t[:3] == pytest.approx(
        [725.164771080017, 262.648940086365, 703.826546669006]
    )
    assert len(t) == 7
    with pytest.raises(RwsError):
        parse_jointtarget({"state": []})
    with pytest.raises(RwsError):
        parse_robtarget({"state": [{"x": "1"}]})


def test_pose_line_feeds_the_calibration_parser() -> None:
    st = RobotState(parse_jointtarget(JOINTS), parse_robtarget(ROBTARGET))
    line = st.pose_line()
    assert line.startswith("p ") and "; j " in line
    pose = parse_pose(line.split(";")[0])  # robtarget part only (no FK needed)
    assert pose.T_base_tool0[:3, 3] == pytest.approx(
        [0.725164771, 0.262648940, 0.703826547]
    )


def test_panel_values_and_description() -> None:
    doc = {"state": [{"_type": "pnl-opmode", "opmode": "AUTO"}]}
    assert parse_panel_value(doc, "opmode") == "AUTO"
    with pytest.raises(RwsError):
        parse_panel_value({"state": []}, "opmode")
    p = Panel("MANR", 7, "guardstop")
    assert p.describe() == "mode manual reduced speed, speed override 7%, guardstop"
    assert "mode auto" in Panel("AUTO", 100, "motoron").describe()
