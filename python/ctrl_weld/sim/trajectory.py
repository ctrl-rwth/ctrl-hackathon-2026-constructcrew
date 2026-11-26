"""Joint trajectories as received by a FollowJointTrajectory server (no ROS).

Mirrors ros2_control ``joint_trajectory_controller`` semantics where it matters:

- The current state is inserted as the knot at ``t = 0`` (a first point with
  ``time_from_start == 0`` must equal the current state within ``start_tolerance``
  and is then replaced by it).
- Interpolation per segment: quintic Hermite when every point has velocities and
  accelerations, cubic Hermite when every point has velocities, otherwise cubic
  Hermite with monotone (Fritsch-Carlson) knot velocities, zero at the end.
  (JTC interpolates position-only trajectories linearly; a C1 spline is gentler
  on the simulated servos.)
- Error codes are the ``control_msgs/action/FollowJointTrajectory`` result codes.

Units: rad, rad/s, rad/s^2, s. Joint order: the controller's ``joint_names``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class FJTErrorCode(IntEnum):
    """``control_msgs/action/FollowJointTrajectory_Result.error_code`` values."""

    SUCCESSFUL = 0
    INVALID_GOAL = -1
    INVALID_JOINTS = -2
    OLD_HEADER_TIMESTAMP = -3
    PATH_TOLERANCE_VIOLATED = -4
    GOAL_TOLERANCE_VIOLATED = -5


class TrajectoryError(ValueError):
    """Invalid trajectory goal; ``code`` is the FJT result error code."""

    def __init__(self, code: FJTErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class TrajectoryPoint:
    """One ``trajectory_msgs/JointTrajectoryPoint`` in the goal's joint order."""

    time_from_start: float  # s
    positions: Sequence[float]  # rad
    velocities: Sequence[float] | None = None  # rad/s (None or empty = not given)
    accelerations: Sequence[float] | None = None  # rad/s^2


@dataclass(frozen=True)
class JointLimits:
    lower: Array  # rad
    upper: Array  # rad
    velocity: Array  # rad/s (inf = unlimited)


@dataclass(frozen=True)
class Sample:
    positions: Array
    velocities: Array
    accelerations: Array


def _given(values: Sequence[float] | None, n: int, what: str, i: int) -> Array | None:
    if values is None or len(values) == 0:
        return None
    if len(values) != n:
        raise TrajectoryError(
            FJTErrorCode.INVALID_GOAL,
            f"point {i}: {what} has {len(values)} entries, expected {n}",
        )
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise TrajectoryError(
            FJTErrorCode.INVALID_GOAL, f"point {i}: {what} not finite"
        )
    return arr


def _monotone_velocities(t: Array, q: Array, v0: Array) -> Array:
    """Fritsch-Carlson knot velocities (no overshoot); v[0] = v0, v[-1] = 0."""
    k = len(t)
    v = np.zeros_like(q)
    v[0] = v0
    if k <= 2:
        return v
    slopes = np.diff(q, axis=0) / np.diff(t)[:, None]
    for i in range(1, k - 1):
        s0, s1 = slopes[i - 1], slopes[i]
        h0, h1 = t[i] - t[i - 1], t[i + 1] - t[i]
        w0, w1 = 2 * h1 + h0, h1 + 2 * h0
        same = (s0 * s1) > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            harmonic = (w0 + w1) / (w0 / s0 + w1 / s1)
        v[i] = np.where(same, harmonic, 0.0)
    return v


class JointTrajectory:
    """Time-parameterised trajectory in controller joint order (see module doc)."""

    def __init__(
        self,
        times: Array,
        positions: Array,
        velocities: Array,
        accelerations: Array | None,
    ) -> None:
        self.times = np.asarray(times, dtype=np.float64)
        self.positions = np.asarray(positions, dtype=np.float64)
        self.velocities = np.asarray(velocities, dtype=np.float64)
        self.accelerations = (
            None if accelerations is None else np.asarray(accelerations, np.float64)
        )

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    @property
    def final_positions(self) -> Array:
        return self.positions[-1]

    @property
    def interpolation(self) -> str:
        return "quintic" if self.accelerations is not None else "cubic"

    @classmethod
    def from_goal(
        cls,
        controller_joints: Sequence[str],
        goal_joints: Sequence[str],
        points: Sequence[TrajectoryPoint],
        current_positions: Array,
        current_velocities: Array,
        limits: JointLimits | None = None,
        start_tolerance: float = 0.05,
    ) -> JointTrajectory:
        """Validate a goal and build the trajectory (raises :class:`TrajectoryError`)."""
        n = len(controller_joints)
        if len(set(goal_joints)) != len(goal_joints):
            raise TrajectoryError(
                FJTErrorCode.INVALID_JOINTS,
                f"duplicate joint names {list(goal_joints)}",
            )
        unknown = [j for j in goal_joints if j not in controller_joints]
        missing = [j for j in controller_joints if j not in goal_joints]
        if unknown or missing:
            raise TrajectoryError(
                FJTErrorCode.INVALID_JOINTS,
                f"joints must be exactly {list(controller_joints)}; "
                f"unknown {unknown}, missing {missing}",
            )
        if not points:
            raise TrajectoryError(FJTErrorCode.INVALID_GOAL, "trajectory has no points")
        order = [list(goal_joints).index(j) for j in controller_joints]

        times, qs, vs, accs = [], [], [], []
        for i, p in enumerate(points):
            q = _given(p.positions, n, "positions", i)
            if q is None:
                raise TrajectoryError(
                    FJTErrorCode.INVALID_GOAL, f"point {i}: positions missing"
                )
            v = _given(p.velocities, n, "velocities", i)
            a = _given(p.accelerations, n, "accelerations", i)
            t = float(p.time_from_start)
            if not np.isfinite(t) or t < 0:
                raise TrajectoryError(
                    FJTErrorCode.INVALID_GOAL, f"point {i}: bad time_from_start {t}"
                )
            if times and t <= times[-1]:
                raise TrajectoryError(
                    FJTErrorCode.INVALID_GOAL,
                    f"point {i}: time_from_start {t} s not after {times[-1]} s",
                )
            times.append(t)
            qs.append(q[order])
            vs.append(None if v is None else v[order])
            accs.append(None if a is None else a[order])

        q_now = np.asarray(current_positions, dtype=np.float64)
        v_now = np.asarray(current_velocities, dtype=np.float64)
        if times[0] == 0.0:
            dev = np.abs(qs[0] - q_now)
            if dev.max() > start_tolerance:
                j = int(dev.argmax())
                raise TrajectoryError(
                    FJTErrorCode.INVALID_GOAL,
                    f"first point at t=0 is {dev[j]:.4f} rad from the current state "
                    f"of {controller_joints[j]} (> {start_tolerance} rad)",
                )
            times, qs, vs, accs = times[1:], qs[1:], vs[1:], accs[1:]
            if not times:  # only the current state: hold
                times, qs, vs, accs = [1e-3], [q_now], [np.zeros(n)], [np.zeros(n)]

        if limits is not None:
            for i, q in enumerate(qs):
                bad = (q < limits.lower - 1e-6) | (q > limits.upper + 1e-6)
                if bad.any():
                    j = int(np.argmax(bad))
                    raise TrajectoryError(
                        FJTErrorCode.INVALID_GOAL,
                        f"point {i}: {controller_joints[j]} = {q[j]:.4f} rad outside "
                        f"[{limits.lower[j]:.4f}, {limits.upper[j]:.4f}]",
                    )

        t_all = np.array([0.0, *times])
        q_all = np.vstack([q_now, *qs])
        if all(v is not None for v in vs):
            v_all = np.vstack([v_now, *vs])
        else:
            v_all = _monotone_velocities(t_all, q_all, v_now)
        a_all = None
        if all(v is not None for v in vs) and all(a is not None for a in accs):
            a_all = np.vstack([np.zeros(n), *accs])

        if limits is not None:
            chord = np.abs(np.diff(q_all, axis=0)) / np.diff(t_all)[:, None]
            vmax = np.maximum(chord.max(axis=0), np.abs(v_all[1:]).max(axis=0))
            over = vmax > limits.velocity * 1.001
            if over.any():
                j = int(np.argmax(over))
                raise TrajectoryError(
                    FJTErrorCode.INVALID_GOAL,
                    f"{controller_joints[j]} needs {vmax[j]:.3f} rad/s > limit "
                    f"{limits.velocity[j]:.3f} rad/s",
                )
        return cls(t_all, q_all, v_all, a_all)

    def sample(self, t: float) -> Sample:
        """Desired state at ``t`` [s] after the trajectory start (clamped)."""
        n = self.positions.shape[1]
        if t <= 0.0:
            return Sample(
                self.positions[0].copy(), self.velocities[0].copy(), np.zeros(n)
            )
        if t >= self.times[-1]:
            return Sample(self.positions[-1].copy(), np.zeros(n), np.zeros(n))
        k = int(np.searchsorted(self.times, t, side="right") - 1)
        T = self.times[k + 1] - self.times[k]
        s = t - self.times[k]
        p0, p1 = self.positions[k], self.positions[k + 1]
        v0, v1 = self.velocities[k], self.velocities[k + 1]
        if self.accelerations is not None:
            a0, a1 = self.accelerations[k], self.accelerations[k + 1]
            return _quintic(p0, v0, a0, p1, v1, a1, T, s)
        return _cubic(p0, v0, p1, v1, T, s)


def _cubic(p0: Array, v0: Array, p1: Array, v1: Array, T: float, s: float) -> Sample:
    c2 = (3 * (p1 - p0) - (2 * v0 + v1) * T) / T**2
    c3 = (2 * (p0 - p1) + (v0 + v1) * T) / T**3
    q = p0 + v0 * s + c2 * s**2 + c3 * s**3
    qd = v0 + 2 * c2 * s + 3 * c3 * s**2
    qdd = 2 * c2 + 6 * c3 * s
    return Sample(q, qd, qdd)


def _quintic(
    p0: Array,
    v0: Array,
    a0: Array,
    p1: Array,
    v1: Array,
    a1: Array,
    T: float,
    s: float,
) -> Sample:
    c3 = (20 * (p1 - p0) - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T**2) / (2 * T**3)
    c4 = (30 * (p0 - p1) + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T**2) / (
        2 * T**4
    )
    c5 = (12 * (p1 - p0) - 6 * (v1 + v0) * T - (a1 - a0) * T**2) / (2 * T**5)
    q = p0 + v0 * s + a0 / 2 * s**2 + c3 * s**3 + c4 * s**4 + c5 * s**5
    qd = v0 + a0 * s + 3 * c3 * s**2 + 4 * c4 * s**3 + 5 * c5 * s**4
    qdd = a0 + 6 * c3 * s + 12 * c4 * s**2 + 20 * c5 * s**3
    return Sample(q, qd, qdd)


def tolerance_vector(
    joints: Sequence[str],
    overrides: Mapping[str, float] | None,
    default: float,
) -> Array:
    """Per-joint tolerance with FJT semantics: 0 -> default, < 0 -> off (inf)."""
    out = np.full(len(joints), float(default))
    for i, j in enumerate(joints):
        value = (overrides or {}).get(j, 0.0)
        if value < 0:
            out[i] = np.inf
        elif value > 0:
            out[i] = value
    out[out <= 0] = np.inf  # default 0 also means "no check"
    return out


__all__ = [
    "FJTErrorCode",
    "JointLimits",
    "JointTrajectory",
    "Sample",
    "TrajectoryError",
    "TrajectoryPoint",
    "tolerance_vector",
]
