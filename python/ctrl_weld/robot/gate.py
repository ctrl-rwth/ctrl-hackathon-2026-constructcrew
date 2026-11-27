"""Activation gate for the real robot (ADR-008): compare ROS joint states with RWS.

The trajectory controller on the real robot starts inactive. It is activated
only if the joint states ROS reads over EGM agree with the joints the controller
reports over RWS, for a still robot. A mismatch means the driver's state is wrong
(e.g. not yet valid), and holding it would drive the robot somewhere else.
Units: deg.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class GateResult:
    ok: bool
    max_diff_deg: float
    worst_joint: int  # 0-based
    message: str


def compare_joints(
    ros_deg: Sequence[float], rws_deg: Sequence[float], tol_deg: float = 0.5
) -> GateResult:
    if len(ros_deg) != len(rws_deg) or not ros_deg:
        return GateResult(False, float("inf"), -1, "joint count mismatch")
    # Raw differences, NO wrapping: joints 4 and 6 turn beyond +-180 deg, so a
    # 360 deg difference is a real one (holding it would spin the joint a turn).
    diffs = [abs(a - b) for a, b in zip(ros_deg, rws_deg, strict=True)]
    worst = max(range(len(diffs)), key=diffs.__getitem__)
    ok = diffs[worst] <= tol_deg
    msg = (
        f"joint_{worst + 1}: ROS {ros_deg[worst]:.3f} vs RWS {rws_deg[worst]:.3f} deg "
        f"(diff {diffs[worst]:.3f}, tolerance {tol_deg})"
    )
    return GateResult(ok, diffs[worst], worst, msg)
