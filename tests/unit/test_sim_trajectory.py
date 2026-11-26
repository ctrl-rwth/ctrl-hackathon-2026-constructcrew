"""FollowJointTrajectory goal validation and interpolation (pure numpy)."""

import numpy as np
import pytest
from ctrl_weld.sim.trajectory import (
    FJTErrorCode,
    JointLimits,
    JointTrajectory,
    TrajectoryError,
    TrajectoryPoint,
    tolerance_vector,
)

JOINTS = ("a", "b", "c")
LIMITS = JointLimits(np.full(3, -2.0), np.full(3, 2.0), np.full(3, 1.0))
Q0 = np.zeros(3)


def build(points, joints=JOINTS, limits=LIMITS, q0=Q0) -> JointTrajectory:
    return JointTrajectory.from_goal(JOINTS, joints, points, q0, np.zeros(3), limits)


@pytest.mark.parametrize(
    "joints", [("a", "b"), ("a", "b", "x"), ("a", "b", "c", "a"), ("a", "b", "b")]
)
def test_invalid_joints(joints) -> None:
    with pytest.raises(TrajectoryError) as err:
        build([TrajectoryPoint(1.0, [0.1] * len(joints))], joints=joints)
    assert err.value.code == FJTErrorCode.INVALID_JOINTS


@pytest.mark.parametrize(
    "points",
    [
        [],
        [TrajectoryPoint(1.0, [0.1, 0.1])],  # wrong size
        [TrajectoryPoint(1.0, [0.1] * 3), TrajectoryPoint(1.0, [0.2] * 3)],  # times
        [TrajectoryPoint(2.0, [2.5, 0.0, 0.0])],  # position limit
        [TrajectoryPoint(0.5, [1.0, 0.0, 0.0])],  # 2 rad/s > 1 rad/s
        [TrajectoryPoint(0.0, [0.3, 0.0, 0.0])],  # t=0 point far from current
        [TrajectoryPoint(1.0, [0.1] * 3, velocities=[1.5, 0, 0])],  # velocity limit
        [TrajectoryPoint(1.0, [np.nan] * 3)],
    ],
)
def test_invalid_goal(points) -> None:
    with pytest.raises(TrajectoryError) as err:
        build(points)
    assert err.value.code == FJTErrorCode.INVALID_GOAL


def test_reorders_joints_and_hits_knots() -> None:
    traj = build(
        [
            TrajectoryPoint(1.0, [0.3, 0.2, 0.1]),  # in goal order c, b, a
            TrajectoryPoint(2.0, [0.0, 0.4, 0.5]),
        ],
        joints=("c", "b", "a"),
    )
    assert traj.interpolation == "cubic"
    np.testing.assert_allclose(traj.sample(1.0).positions, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(traj.sample(2.0).positions, [0.5, 0.4, 0.0])
    np.testing.assert_allclose(traj.sample(5.0).velocities, 0.0)
    np.testing.assert_allclose(traj.sample(0.0).positions, Q0)


def test_monotone_no_overshoot() -> None:
    traj = build([TrajectoryPoint(1.0, [0.5] * 3), TrajectoryPoint(2.0, [0.6] * 3)])
    q = np.array([traj.sample(t).positions[0] for t in np.linspace(0, 2, 201)])
    assert np.all(np.diff(q) >= -1e-12)
    assert q.max() <= 0.6 + 1e-12


def test_t0_point_is_replaced_by_current_state() -> None:
    traj = build(
        [TrajectoryPoint(0.0, [0.01, 0.0, 0.0]), TrajectoryPoint(1.0, [0.2] * 3)]
    )
    assert traj.times.tolist() == [0.0, 1.0]
    np.testing.assert_allclose(traj.positions[0], Q0)


def test_quintic_boundary_conditions() -> None:
    pts = [
        TrajectoryPoint(1.0, [0.2] * 3, [0.1] * 3, [0.0] * 3),
        TrajectoryPoint(2.0, [0.4] * 3, [0.0] * 3, [0.0] * 3),
    ]
    traj = build(pts)
    assert traj.interpolation == "quintic"
    s = traj.sample(1.0 - 1e-9)
    np.testing.assert_allclose(s.positions, 0.2, atol=1e-6)
    np.testing.assert_allclose(s.velocities, 0.1, atol=1e-6)
    np.testing.assert_allclose(s.accelerations, 0.0, atol=1e-5)
    # Numerical derivative matches the analytic velocity.
    t, h = 1.37, 1e-6
    num = (traj.sample(t + h).positions - traj.sample(t - h).positions) / (2 * h)
    np.testing.assert_allclose(num, traj.sample(t).velocities, atol=1e-6)


def test_tolerance_semantics() -> None:
    tol = tolerance_vector(JOINTS, {"a": 0.0, "b": -1.0, "c": 0.2}, 0.05)
    assert tol[0] == 0.05 and np.isinf(tol[1]) and tol[2] == 0.2
    assert np.all(np.isinf(tolerance_vector(JOINTS, None, 0.0)))
