"""Welding poses at a crossing and a small numerical IK (no MoveIt).

Stand-in for the Phase 6 weld pose planner, used by the worker workflow test
executor (``ctrl_weld.job.sim_cell``). It has **no collision checking**: in the
sim, the MuJoCo contact abort is the only collision guard.

Torch pose at a crossing (world frame, ``weld_tcp`` convention of
``configs/weld_head/dummy_torch.yaml``: +z out of the nozzle toward the work):

* the approach axis is the outward crossing normal ``n`` tilted by ``tilt``
  toward the bisector ``b`` of the two bar directions, in the plane spanned
  by ``n`` and ``b``; ``b`` is signed so the torch body leans back toward the
  robot base;
* the TCP sits ``2 r + standoff`` above the crossing point along ``n`` (the
  crossing point is the bar contact point, so ``2 r`` is the top of the upper
  bar): the dummy torch does not touch the bars;
* the rotation about the approach axis is free; :func:`solve_weld` tries
  several and keeps the solution closest to the seed.

Units: m, rad.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.geometry import unit
from ctrl_weld.urdf import UrdfModel

Mat4 = NDArray[np.float64]


def weld_axis(
    normal: NDArray, dir_a: NDArray, dir_b: NDArray, point: NDArray, tilt: float,
    base_xy: NDArray | None = None,
) -> NDArray[np.float64]:  # fmt: skip
    """Unit approach axis (TCP +z, pointing into the crossing)."""
    n = unit(np.asarray(normal, dtype=float))
    a, b = unit(np.asarray(dir_a, float)), unit(np.asarray(dir_b, float))
    bis = a + b if np.linalg.norm(a + b) > np.linalg.norm(a - b) else a - b
    bis = bis - (bis @ n) * n
    if np.linalg.norm(bis) < 1e-9:
        return -n
    bis = unit(bis)
    # Lean the torch body toward the robot: the axis then points away from it.
    away = np.asarray(point, float).copy()
    if base_xy is not None:
        away[:2] -= np.asarray(base_xy, float)
    away[2] = 0.0
    if float(bis @ away) < 0:
        bis = -bis
    return unit(-np.cos(tilt) * n + np.sin(tilt) * bis)


def tcp_frame(origin: NDArray, z: NDArray, yaw: float) -> Mat4:
    """4x4 with +z = ``z``; x is the horizontal direction ⟂ z rotated by ``yaw``."""
    z = unit(np.asarray(z, float))
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x0 = unit(np.cross(ref, z))
    y0 = np.cross(z, x0)
    x = np.cos(yaw) * x0 + np.sin(yaw) * y0
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, origin
    return T


def weld_pose(
    point: NDArray, normal: NDArray, dir_a: NDArray, dir_b: NDArray, radius: float,
    *, tilt: float, standoff: float, yaw: float = 0.0, base_xy: NDArray | None = None,
) -> Mat4:  # fmt: skip
    """TCP pose (world) for welding the crossing at ``point``."""
    z = weld_axis(normal, dir_a, dir_b, point, tilt, base_xy)
    origin = np.asarray(point, float) + unit(np.asarray(normal, float)) * (
        2 * radius + standoff
    )
    return tcp_frame(origin, z, yaw)


def offset_along_axis(T: Mat4, distance: float) -> Mat4:
    """``T`` moved back by ``distance`` along its own -z (out of the work)."""
    out = T.copy()
    out[:3, 3] = T[:3, 3] - T[:3, 2] * distance
    return out


# --------------------------------------------------------------------------- IK
def _pose_error(T: Mat4, target: Mat4) -> NDArray[np.float64]:
    dp = target[:3, 3] - T[:3, 3]
    R = target[:3, :3] @ T[:3, :3].T
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        dr = np.zeros(3)
    else:
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        dr = w * angle / (2 * np.sin(angle)) if angle < np.pi - 1e-6 else w
    return np.concatenate([dp, dr])


@dataclass
class IkResult:
    q: dict[str, float]
    ok: bool
    pos_err: float  # [m]
    rot_err: float  # [rad]


class Arm:
    """Numerical IK of ``tip`` over the URDF's movable joints (damped least squares)."""

    def __init__(self, model: UrdfModel, tip: str, joints: Sequence[str] | None = None):
        self.model, self.tip = model, tip
        chain = [j for j in model.chain(tip) if j.movable]
        self.joints = [j.name for j in chain] if joints is None else list(joints)
        by = {j.name: j for j in chain}
        self.lower = np.array(
            [by[n].lower if by[n].lower is not None else -np.pi for n in self.joints]
        )
        self.upper = np.array(
            [by[n].upper if by[n].upper is not None else np.pi for n in self.joints]
        )
        self.vmax = np.array([by[n].velocity or 1.0 for n in self.joints])  # fmt: skip

    def fk(self, q: Mapping[str, float]) -> Mat4:
        return self.model.fk(self.tip, q)

    def _vec(self, q: Mapping[str, float]) -> NDArray[np.float64]:
        return np.array([float(q.get(n, 0.0)) for n in self.joints])

    def _map(self, v: NDArray) -> dict[str, float]:
        return {n: float(x) for n, x in zip(self.joints, v, strict=True)}

    def ik(
        self, target: Mat4, seed: Mapping[str, float], *, iters: int = 200,
        pos_tol: float = 5e-4, rot_tol: float = 5e-3, damping: float = 0.02,
    ) -> IkResult:  # fmt: skip
        v = np.clip(self._vec(seed), self.lower, self.upper)
        eps = 1e-6
        for _ in range(iters):
            T = self.fk(self._map(v))
            e = _pose_error(T, target)
            if np.linalg.norm(e[:3]) < pos_tol and np.linalg.norm(e[3:]) < rot_tol:
                break
            J = np.empty((6, len(v)))
            for k in range(len(v)):
                dv = v.copy()
                dv[k] += eps
                J[:, k] = _pose_error(T, self.fk(self._map(dv))) / eps
            # J maps dq -> change of pose; the error is target - current.
            JJt = J @ J.T + damping**2 * np.eye(6)
            step = J.T @ np.linalg.solve(JJt, e)
            n = np.linalg.norm(step)
            if n > 0.3:
                step *= 0.3 / n
            v = np.clip(v + step, self.lower, self.upper)
        e = _pose_error(self.fk(self._map(v)), target)
        pe, re = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
        return IkResult(self._map(v), pe < pos_tol * 2 and re < rot_tol * 2, pe, re)


@dataclass
class WeldSolution:
    q_above: dict[str, float]  # approach / retract pose
    q_weld: dict[str, float]  # TCP at the welding pose
    T_weld: Mat4
    yaw: float


def solve_weld(
    arm: Arm, seed: Mapping[str, float], *,
    make_pose, approach: float, yaws: Sequence[float] = (0.0, np.pi / 2, -np.pi / 2, np.pi),
) -> WeldSolution | None:  # fmt: skip
    """IK for the welding pose and the pose ``approach`` above it, for several yaws.

    ``make_pose(yaw) -> 4x4`` builds the welding pose. Picks the solution with
    the smallest joint motion from ``seed``; ``None`` if no yaw is reachable.
    """
    best: tuple[float, WeldSolution] | None = None
    s = arm._vec(seed)
    for yaw in yaws:
        T = make_pose(yaw)
        above = arm.ik(offset_along_axis(T, approach), seed)
        if not above.ok:
            continue
        weld = arm.ik(T, above.q)
        if not weld.ok:
            continue
        # The descent must stay on one IK branch: small joint change.
        if np.max(np.abs(arm._vec(weld.q) - arm._vec(above.q))) > 0.6:
            continue
        cost = float(np.sum(np.abs(arm._vec(above.q) - s)))
        if best is None or cost < best[0]:
            best = (cost, WeldSolution(above.q, weld.q, T, yaw))
    return None if best is None else best[1]


__all__ = [
    "Arm",
    "IkResult",
    "WeldSolution",
    "offset_along_axis",
    "solve_weld",
    "tcp_frame",
    "weld_axis",
    "weld_pose",
]
