"""A :class:`~ctrl_weld.job.executor.Cell` on a joint-trajectory robot (sim test setup).

The robot I/O is a small :class:`RobotIO` protocol, implemented by the
``ctrl_weld_job`` ROS node (joint states, FollowJointTrajectory, the cage pose
source). Everything else is here and unit-tested.

Test-setup stand-ins (``docs/web_ui.md`` §13), all logged as such:

* **localize** returns the pose from ``RobotIO.cage_pose()``. In the sim that
  is the simulator's ground-truth cage pose: a deliberate exception to
  AGENTS.md rule 3 until cage localization (M1–M4) exists. Never on the real
  robot: the node refuses ``localizer: sim_gt`` without a running sim.
* **refine** returns the model point (no camera): ``not_found`` and ``gap``
  never happen here.
* **plan** is :class:`~ctrl_weld.planning.weld_motion.WeldMotionPlanner`
  (numerical IK, joint-space moves, no collision checking).
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.job.executor import ExecResult, Refined, Target
from ctrl_weld.planning.weld_motion import Knot, WeldMotion, WeldMotionPlanner


class RobotIO(Protocol):
    def joint_positions(
        self,
    ) -> dict[str, float] | None: ...  # None: no joint state yet
    def run(
        self, knots: list[Knot]
    ) -> ExecResult: ...  # blocking; ok / cancelled / contact
    def cancel(self) -> None: ...
    def cage_pose(self) -> NDArray[np.float64] | None: ...  # T_world_cage or None


class MotionCell:
    def __init__(self, io: RobotIO, planner: WeldMotionPlanner, home: dict[str, float]):
        self.io, self.planner, self.home = io, planner, dict(home)
        self._last_above: dict[str, float] | None = None

    def _q(self) -> dict[str, float]:
        q = self.io.joint_positions()
        if q is None:
            raise RuntimeError("no joint state from the robot")
        return q

    def localize(self) -> NDArray[np.float64]:
        T = self.io.cage_pose()
        if T is None:
            raise RuntimeError("no cage pose (is the sim running with a cage?)")
        return np.asarray(T, dtype=float)

    def refine(self, t: Target) -> Refined | None:
        return Refined(np.asarray(t.point, float).copy(), None)

    def plan(self, t: Target, point: NDArray[np.float64]) -> WeldMotion | None:
        # Planned without dwell (above, weld, above); execute() inserts it.
        return self.planner.plan(
            t.id, self._q(), point, t.normal, t.dir_a, t.dir_b, t.radius, 0.0
        )

    def check_reach(self, t: Target, seed: Any | None) -> tuple[bool, Any | None]:
        """IK for the approach and weld pose, seeded by ``seed`` (joints) or now."""
        q = seed if seed is not None else self._q()
        m = self.planner.plan(
            t.id, q, t.point, t.normal, t.dir_a, t.dir_b, t.radius, 0.0
        )
        return (True, m.q_above) if m is not None else (False, seed)

    def execute(self, plan: Any, dwell: float) -> ExecResult:
        motion: WeldMotion = plan
        above, weld, back = motion.knots
        d = max(float(dwell), 0.0)
        knots = [above, weld]
        if d > 0:
            knots.append(Knot(weld.t + d, weld.q))
        knots.append(Knot(back.t + d, back.q))
        self._last_above = motion.q_above
        return self.io.run(knots)

    def recover(self) -> ExecResult:
        """Back to the last approach pose (slowly), else home."""
        goal = self._last_above or self.home
        return self.io.run(
            self.planner.move_to(self._q(), goal, slow=self.planner.slow)
        )

    def cancel(self) -> None:
        self.io.cancel()

    def tcp_position(self) -> NDArray[np.float64]:
        q = self.io.joint_positions() or self.home
        return self.planner.arm.fk(q)[:3, 3]


__all__ = ["MotionCell", "RobotIO"]
