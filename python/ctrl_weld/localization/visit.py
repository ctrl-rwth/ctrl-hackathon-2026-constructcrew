"""Hover visits of measured crossings (localization test, plan M4/M5).

For the localization test the robot only shows where it thinks each crossing
is: the TCP goes **top-down** (TCP +z = -normal) to a hover point
``clearance`` above the top of the upper bar, dwells and retracts. The tilted
welding pose comes with the weld pose planner (Phase 6).

* :func:`hover_target` -- the TCP pose for one measured crossing;
* :func:`visit_order` -- nearest-neighbour + 2-opt order of the targets from
  the current TCP position (shortest in-plane path);
* :func:`camera_to_tcp` -- the fixed ``T_cam_tcp`` of the cell URDF, to turn a
  survey camera pose into a TCP goal.

Frames: world = robot base; TCP = ``weld_tcp`` (+z out of the nozzle).
Units: m, rad.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.geometry import invert_transform, unit
from ctrl_weld.localization.refine import OK, RefinedCrossing


@dataclass(frozen=True)
class HoverTarget:
    model_id: int
    T_world_tcp: NDArray[np.float64]  # hover pose
    T_world_pre: NDArray[np.float64]  # approach / retreat pose, ``approach`` above it


def hover_target(
    r: RefinedCrossing,
    radius_b: float,
    clearance: float = 0.010,
    approach: float = 0.05,
    x_hint: Sequence[float] = (1.0, 0.0, 0.0),
) -> HoverTarget:
    """Top-down TCP pose ``clearance`` above the top of bar b at ``r``.

    The crossing point lies between the two bars, so the top of the upper bar
    b is ``2 * radius_b`` above it along the normal. The TCP x axis follows
    ``x_hint`` projected onto the crossing plane (keeps the wrist roll steady
    between targets).
    """
    if r.point is None or r.normal is None:
        raise ValueError(f"crossing {r.model_id} has no measurement")
    n = unit(r.normal)
    z = -n
    x = np.asarray(x_hint, float)
    x = x - (x @ z) * z
    if np.linalg.norm(x) < 1e-6:
        x = unit(np.cross(z, [0.0, 1.0, 0.0]))
    x = unit(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z
    T[:3, 3] = r.point + n * (2.0 * radius_b + clearance)
    P = T.copy()
    P[:3, 3] = T[:3, 3] + n * approach
    return HoverTarget(r.model_id, T, P)


def weld_targets(
    r: RefinedCrossing,
    radius_a: float,
    radius_b: float,
    tilt_deg: float = 35.0,
    standoff: float = 0.025,
    approach: float = 0.05,
    base_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    prefer: str = "back",
    quadrant_xy: Sequence[float] | None = None,
) -> list[HoverTarget]:
    """Tilted weld poses at ``r``, one per quadrant, best first (demo version
    of the weld pose planner).

    The wire tip aims at the inside corner of a quadrant (on top of bar a,
    against the side of the upper bar b): ``aim = point + q * sqrt(2) * r_b``
    with ``q`` the quadrant bisector in the crossing plane (``point`` is the
    contact of the two bars, i.e. the top of bar a). The torch leans out over that
    quadrant: tool z = ``-n cos(tilt) - q sin(tilt)`` (into the corner), the
    TCP ``standoff`` back along it. ``prefer="back"``: quadrants on the far
    side of the crossing first, the tool tip pointing back toward the robot
    base; ``"forward"``: quadrants facing the robot first (tip pointing away).
    ``quadrant_xy`` (world x, y): only the quadrant whose bisector points most
    along it (one fixed weld orientation for every crossing). Roll about
    the tool axis is left to the caller (try several).
    """
    if r.point is None or r.normal is None:
        raise ValueError(f"crossing {r.model_id} has no measurement")
    n = unit(r.normal)
    a = r.dir_a if r.dir_a is not None else np.array([1.0, 0.0, 0.0])
    a = unit(a - (a @ n) * n)
    b = unit(np.cross(n, a))
    to_base = np.asarray(base_xyz, float) - r.point
    to_base = to_base - (to_base @ n) * n
    quads = [unit(sa * a + sb * b) for sa in (1.0, -1.0) for sb in (1.0, -1.0)]
    sign = 1.0 if prefer == "back" else -1.0
    quads.sort(key=lambda q: sign * float(q @ to_base))
    if quadrant_xy is not None:
        d = np.array([quadrant_xy[0], quadrant_xy[1], 0.0], float)
        quads = [max(quads, key=lambda q: float(q @ d))]
    t = np.radians(tilt_deg)
    out = []
    for q in quads:
        z = unit(-n * np.cos(t) - q * np.sin(t))
        x = unit(np.cross(n, z)) if abs(z @ n) < 0.999 else a
        y = np.cross(z, x)
        aim = r.point + q * np.sqrt(2.0) * radius_b
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z
        T[:3, 3] = aim - standoff * z
        P = T.copy()
        P[:3, 3] = T[:3, 3] - approach * z
        out.append(HoverTarget(r.model_id, T, P))
    return out


def hover_targets(
    crossings: Sequence[RefinedCrossing],
    radius: dict[int, float],
    clearance: float = 0.010,
    approach: float = 0.05,
    x_hint: Sequence[float] = (1.0, 0.0, 0.0),
) -> list[HoverTarget]:
    """Targets for the OK crossings; ``radius`` maps bar id -> radius [m]."""
    return [
        hover_target(r, radius[r.bar_ids[1]], clearance, approach, x_hint)
        for r in crossings
        if r.status == OK and r.point is not None
    ]


def _two_opt(order: list[int], D: NDArray) -> list[int]:
    best = order[:]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 1):
            for j in range(i + 1, len(best)):
                a, b = best[i - 1], best[i]
                c = best[j]
                d = best[j + 1] if j + 1 < len(best) else None
                old = D[a, b] + (D[c, d] if d is not None else 0.0)
                new = D[a, c] + (D[b, d] if d is not None else 0.0)
                if new < old - 1e-12:
                    best[i : j + 1] = best[i : j + 1][::-1]
                    improved = True
    return best


def visit_order(
    targets: Sequence[HoverTarget], start_xyz: Sequence[float]
) -> list[HoverTarget]:
    """Open path from ``start_xyz`` through all targets: NN, then 2-opt."""
    if not targets:
        return []
    P = np.vstack(
        [np.asarray(start_xyz, float)] + [t.T_world_tcp[:3, 3] for t in targets]
    )
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    left = set(range(1, len(P)))
    order = [0]
    while left:
        k = min(left, key=lambda j: D[order[-1], j])
        order.append(k)
        left.remove(k)
    order = _two_opt(order, D)
    return [targets[k - 1] for k in order[1:]]


def grid_order(
    targets: Sequence[HoverTarget],
    grid: Mapping[int, tuple[int, int]],
    start_xyz: Sequence[float],
    by: str = "column",
) -> list[HoverTarget]:
    """Serpentine order through the targets, one column (or row) at a time.

    ``grid``: crossing id -> ``(i, j)`` grid index (``i`` = column, rank along
    cage x; ``j`` = row, rank along cage y). ``by="column"`` visits all targets
    of one column, then the next column back the other way; ``"row"`` the same
    by rows. Of the 4 start corners, the one whose first target is nearest to
    ``start_xyz`` is used. Targets missing from ``grid`` go last, nearest-first.
    """
    if not targets:
        return []
    on = [t for t in targets if t.model_id in grid]
    off = [t for t in targets if t.model_id not in grid]
    start = np.asarray(start_xyz, float)
    best: list[HoverTarget] = []
    best_d = np.inf
    for outer_rev in (False, True):
        for inner_rev in (False, True):
            lines: dict[int, list[HoverTarget]] = {}
            for t in on:
                i, j = grid[t.model_id]
                a, b = (i, j) if by == "column" else (j, i)
                lines.setdefault(a, []).append((b, t))
            seq: list[HoverTarget] = []
            flip = inner_rev
            for a in sorted(lines, reverse=outer_rev):
                line = [
                    t for _, t in sorted(lines[a], key=lambda x: x[0], reverse=flip)
                ]
                seq += line
                flip = not flip
            d = np.linalg.norm(seq[0].T_world_tcp[:3, 3] - start) if seq else 0.0
            if d < best_d:
                best, best_d = seq, d
    end = best[-1].T_world_tcp[:3, 3] if best else start
    return best + visit_order(off, end)


def camera_to_tcp(T_world_cam: NDArray, T_world_tcp: NDArray) -> NDArray:
    """``T_cam_tcp`` from the camera and TCP poses at any one joint state."""
    return invert_transform(T_world_cam) @ T_world_tcp


__all__ = [
    "HoverTarget",
    "camera_to_tcp",
    "grid_order",
    "hover_target",
    "hover_targets",
    "visit_order",
    "weld_targets",
]
