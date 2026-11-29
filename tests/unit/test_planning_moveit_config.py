import xml.etree.ElementTree as ET
from dataclasses import replace

import pytest
import yaml
from ctrl_weld.hardware import load_robot_config
from ctrl_weld.planning import moveit_config as mc
from ctrl_weld.urdf import UrdfModel
from planning_fixtures import ARM_URDF, JOINTS


@pytest.fixture
def robot():
    cfg = load_robot_config("gofa_crb15000_12_127")
    old = cfg.joint_names
    return replace(
        cfg,
        joint_names=JOINTS,
        home={j: 0.1 for j in JOINTS},
        max_acceleration={n: cfg.max_acceleration[o] for n, o in zip(JOINTS, old)},
    )


def test_adjacent_pairs_merge_fixed_joints():
    model = UrdfModel(ARM_URDF)
    body = mc.rigid_bodies(model)
    assert body["nozzle"] == body["cam"] == body["tool0"] == body["l6"]
    pairs = {frozenset(p[:2]) for p in mc.adjacent_pairs(model)}
    assert frozenset(("nozzle", "cam")) in pairs


def test_srdf_group_state_and_pairs(robot):
    model = UrdfModel(ARM_URDF)
    srdf = mc.build_srdf(model, robot, "weld_tcp", [("a", "b", "Never")] * 2)
    root = ET.fromstring(srdf)
    chain = root.find("group/chain")
    assert chain.get("tip_link") == "weld_tcp"
    assert chain.get("base_link") == robot.base_frame
    joints = root.findall("group_state/joint")
    assert [j.get("name") for j in joints] == list(JOINTS)
    assert len(root.findall("disable_collisions")) == 1  # deduplicated


def test_joint_limits_from_urdf_and_yaml(robot):
    lim = mc.joint_limits_yaml(UrdfModel(ARM_URDF), robot)
    assert lim["joint_limits"]["j4"]["max_velocity"] == pytest.approx(4.0)
    assert lim["joint_limits"]["j1"]["has_acceleration_limits"]
    assert lim["default_velocity_scaling_factor"] == robot.velocity_scaling


def test_cartesian_limits_and_controllers(robot):
    cart = mc.cartesian_limits_yaml("gofa_crb15000_12_127")["cartesian_limits"]
    assert cart["max_trans_vel"] > 0 and cart["max_trans_dec"] < 0
    ctrl = mc.controllers_yaml(robot)["moveit_simple_controller_manager"]
    c = ctrl[robot.controller_name]
    assert c["action_ns"] == "follow_joint_trajectory"
    assert c["joints"] == list(JOINTS)


def test_generate_and_move_group_params(tmp_path, robot, monkeypatch):
    monkeypatch.setattr(mc, "load_robot_config", lambda _name: robot)
    mc.generate(tmp_path, urdf=ARM_URDF, sample_collisions=False)
    meta = yaml.safe_load((tmp_path / "generated.yaml").read_text())
    assert meta["tip"] == "weld_tcp"
    mc.check_generated(tmp_path, "whatever")  # patched loader: same robot name
    params = mc.move_group_params(tmp_path, ARM_URDF, use_sim_time=True)
    assert params["planning_pipelines"] == list(mc.PIPELINES)
    assert params["robot_description_kinematics"][mc.GROUP]["kinematics_solver"] == (
        "pick_ik/PickIkPlugin"
    )
    assert "cartesian_limits" in params["robot_description_planning"]
    assert params["ompl"][mc.GROUP]["projection_evaluator"] == "joints(j1,j2)"


def test_check_generated_rejects_other_robot(tmp_path):
    (tmp_path / "generated.yaml").write_text("robot: other\ntip: weld_tcp\n")
    with pytest.raises(RuntimeError, match="make moveit-config"):
        mc.check_generated(tmp_path, "gofa_crb15000_12_127")


def test_committed_config_matches_default_robot():
    mc.check_generated(mc.DEFAULT_OUT, "gofa_crb15000_12_127")


def test_joint_caps_clamp_every_joint() -> None:
    planning = {
        "default_velocity_scaling_factor": 0.25,
        "joint_limits": {
            "joint_1": {"max_velocity": 2.0, "max_acceleration": 4.0},
            "joint_2": {"max_velocity": 0.05, "max_acceleration": 0.1},
        },
    }
    out = mc.cap_joint_limits(planning, 0.14, 0.35)
    assert out["joint_limits"]["joint_1"]["max_velocity"] == 0.14
    assert out["joint_limits"]["joint_1"]["max_acceleration"] == 0.35
    assert out["joint_limits"]["joint_2"]["max_velocity"] == 0.05
    assert out["joint_limits"]["joint_1"]["has_velocity_limits"] is True
    assert planning["joint_limits"]["joint_1"]["max_velocity"] == 2.0  # not mutated


def test_real_caps_stay_below_rapid_speed_cap() -> None:
    import math
    import re
    from pathlib import Path

    mod = (
        Path(__file__).parents[2]
        / "ros2_ws/src/ctrl_weld_bringup/rapid/CtrlWeldEGM.mod"
    ).read_text()
    rapid = float(re.search(r"egm_max_speed_dev\s*:=\s*([0-9.]+)", mod).group(1))
    real = load_robot_config("gofa_crb15000_12_127").real
    assert math.degrees(real.max_joint_velocity) < rapid  # deg/s
