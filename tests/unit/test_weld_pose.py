"""Welding pose geometry and numerical IK on the cell URDF."""

import numpy as np
import pytest
from ctrl_weld.config import load_config
from ctrl_weld.description import build_cell_urdf
from ctrl_weld.planning.weld_pose import (
    Arm,
    offset_along_axis,
    solve_weld,
    weld_axis,
    weld_pose,
)
from ctrl_weld.urdf import UrdfModel


@pytest.fixture(scope="module")
def arm() -> Arm:
    return Arm(UrdfModel.from_string(build_cell_urdf()), "weld_tcp")


def test_weld_axis_tilts_away_from_robot() -> None:
    n, a, b = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    z = weld_axis(n, a, b, np.array([1.0, 0.2, 0]), np.radians(30), np.zeros(2))
    assert z[2] == pytest.approx(-np.cos(np.radians(30)))
    assert z[0] > 0  # points away from the base at the origin
    assert abs(z[0]) == pytest.approx(abs(z[1]))  # in the bisector plane


def test_pose_standoff_and_frame() -> None:
    T = weld_pose(
        [1, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], 0.006, tilt=0.0, standoff=0.01
    )
    np.testing.assert_allclose(T[:3, 3], [1, 0, 0.022])
    np.testing.assert_allclose(T[:3, 2], [0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(offset_along_axis(T, 0.1)[:3, 3], [1, 0, 0.122])


def test_ik_reaches_fk_pose(arm: Arm) -> None:
    home = load_config("robot", "gofa_crb15000_12_127")["home"]
    q_goal = {**home, "joint_1": 0.3, "joint_2": 0.2}
    target = arm.fk(q_goal)
    res = arm.ik(target, home)
    assert res.ok and res.pos_err < 1e-3


def test_solve_weld_reachable_and_unreachable(arm: Arm) -> None:
    home = load_config("robot", "gofa_crb15000_12_127")["home"]

    def make(p):
        return lambda yaw: weld_pose(p, [0, 0, 1], [1, 0, 0], [0, 1, 0], 0.006,
                                     tilt=np.radians(30), standoff=0.01, yaw=yaw, base_xy=np.zeros(2))  # fmt: skip

    sol = solve_weld(
        arm, home, make_pose=make(np.array([0.7, 0.1, -0.05])), approach=0.1
    )
    assert sol is not None
    np.testing.assert_allclose(arm.fk(sol.q_weld)[:3, 3], sol.T_weld[:3, 3], atol=1e-3)
    assert (
        solve_weld(arm, home, make_pose=make(np.array([2.5, 0, -0.05])), approach=0.1)
        is None
    )


def test_weld_motion_timing_respects_scaled_limits(arm: Arm) -> None:
    from ctrl_weld.planning.weld_motion import WeldMotionPlanner

    home = load_config("robot", "gofa_crb15000_12_127")["home"]
    pl = WeldMotionPlanner(arm, velocity_scaling=0.25, tilt_deg=30, standoff=0.01,
                           approach=0.1, approach_slowdown=0.3, min_segment=0.5)  # fmt: skip
    m = pl.plan(1, home, np.array([0.7, 0.1, -0.05]), np.array([0, 0, 1.0]),
                np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.006, dwell=1.0)  # fmt: skip
    assert m is not None and len(m.knots) == 4
    assert m.knots[2].t - m.knots[1].t == pytest.approx(1.0)  # dwell
    prev_t, prev_q = 0.0, home
    for k in m.knots:
        dq = np.abs(arm._vec(k.q) - arm._vec(prev_q))
        assert np.all(1.5 * dq / max(k.t - prev_t, 1e-9) <= arm.vmax * 0.25 + 1e-9)
        prev_t, prev_q = k.t, k.q
    assert m.knots[-1].q == m.q_above
