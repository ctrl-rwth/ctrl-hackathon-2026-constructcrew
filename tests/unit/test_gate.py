"""Activation gate comparison (ADR-008)."""

from ctrl_weld.robot.gate import compare_joints

ROBOT = [18.097, 26.780, -13.954, -174.840, -66.051, 169.512]


def test_agree() -> None:
    res = compare_joints([v + 0.1 for v in ROBOT], ROBOT)
    assert res.ok and res.max_diff_deg < 0.11


def test_incident_all_zero_state_is_rejected() -> None:
    res = compare_joints([0.0] * 6, ROBOT)  # what the driver held on 2026-11-28
    assert not res.ok and res.worst_joint == 3 and "joint_4" in res.message


def test_full_turn_is_a_real_difference() -> None:
    res = compare_joints([*ROBOT[:5], ROBOT[5] - 360.0], ROBOT)
    assert not res.ok and res.max_diff_deg == 360.0


def test_bad_input() -> None:
    assert not compare_joints([], []).ok
    assert not compare_joints([0.0] * 5, [0.0] * 6).ok
