"""Joint-space weld motions for the test executor (no MoveIt, no collision check).

A crossing becomes one trajectory: transit to the approach pose, approach,
dwell at the welding pose, retract back to the approach pose. Segment times
come from the URDF joint velocity limits times the robot config's
``motion.velocity_scaling`` (ADR rule 4: never faster), with approach and
retract slowed further. The sim's FollowJointTrajectory server interpolates
between the knots (C1 spline, zero velocity at each knot).

Units: rad, s, m.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.planning.weld_pose import Arm, WeldSolution, solve_weld, weld_pose


@dataclass
class Knot:
    t: float  # [s] time from start
    q: dict[str, float]  # [rad]


@dataclass
class WeldMotion:
    crossing_id: int
    knots: list[Knot]  # transit, approach, dwell, retract (t = 0 is the start state)
    q_above: dict[str, float]
    solution: WeldSolution

    @property
    def duration(self) -> float:
        return self.knots[-1].t


class WeldMotionPlanner:
    def __init__(
        self, arm: Arm, *, velocity_scaling: float, tilt_deg: float, standoff: float,
        approach: float, approach_slowdown: float, min_segment: float,
        base_xy: Sequence[float] = (0.0, 0.0),
    ) -> None:  # fmt: skip
        if not 0 < velocity_scaling <= 1:
            raise ValueError("velocity_scaling must be in (0, 1]")
        self.arm = arm
        self.vmax = arm.vmax * velocity_scaling  # [rad/s]
        self.tilt = np.radians(tilt_deg)
        self.standoff, self.approach = standoff, approach
        self.slow = approach_slowdown
        self.min_segment = min_segment
        self.base_xy = np.asarray(base_xy, float)

    def segment_time(self, qa: Mapping[str, float], qb: Mapping[str, float], slow: float = 1.0) -> float:  # fmt: skip
        dq = np.abs(self.arm._vec(qb) - self.arm._vec(qa))
        # Peak speed of a rest-to-rest cubic is 1.5x the mean speed.
        return max(self.min_segment, float(np.max(1.5 * dq / (self.vmax * slow))))

    def plan(
        self, crossing_id: int, q_now: Mapping[str, float], point: NDArray, normal: NDArray,
        dir_a: NDArray, dir_b: NDArray, radius: float, dwell: float,
    ) -> WeldMotion | None:  # fmt: skip
        """Trajectory for one crossing, or ``None`` if out of reach."""

        def make(yaw: float):
            return weld_pose(
                point, normal, dir_a, dir_b, radius, tilt=self.tilt,
                standoff=self.standoff, yaw=yaw, base_xy=self.base_xy,
            )  # fmt: skip

        sol = solve_weld(self.arm, q_now, make_pose=make, approach=self.approach)
        if sol is None:
            return None
        q0 = {n: float(q_now.get(n, 0.0)) for n in self.arm.joints}
        t1 = self.segment_time(q0, sol.q_above)
        t2 = t1 + self.segment_time(sol.q_above, sol.q_weld, self.slow)
        t3 = t2 + max(dwell, 0.0)
        t4 = t3 + self.segment_time(sol.q_weld, sol.q_above, self.slow)
        knots = [Knot(t1, sol.q_above), Knot(t2, sol.q_weld)]
        if dwell > 0:
            knots.append(Knot(t3, sol.q_weld))
        knots.append(Knot(t4, sol.q_above))
        return WeldMotion(crossing_id, knots, sol.q_above, sol)

    def move_to(self, q_now: Mapping[str, float], q_goal: Mapping[str, float], slow: float = 1.0) -> list[Knot]:  # fmt: skip
        """A single joint move (recovery, going home)."""
        return [Knot(self.segment_time(q_now, q_goal, slow), dict(q_goal))]


__all__ = ["Knot", "WeldMotion", "WeldMotionPlanner"]
