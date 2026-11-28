"""Survey views for localization (plan section 4).

A few oblique views toward the nearest predicted cage corners (first: the
outline breaks the grid periodicity, so the survey must see at least one
corner), then a serpentine raster of near-top-down views over the reachable
part of the prior footprint grown by ``margin`` (how far the cage may have
moved).

Only the prior pose is used (no measurement), so the same views work for any
true pose within the margin. Reachability is a rough horizontal-distance
check from the robot base; IK and collision checks belong to the scan
planner. Frames: world = robot base, camera optical (x right, y down, z
forward). Units: m, rad.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.geometry import rotation_about_axis, transform_points, unit
from ctrl_weld.localization.model_prior import ModelPrior
from ctrl_weld.localization.params import SurveyParams
from ctrl_weld.perception.synthetic import look_at


def _reach_ok(eye: NDArray, base: NDArray, p: SurveyParams) -> bool:
    r = float(np.linalg.norm(eye[:2] - base[:2]))
    return p.min_reach <= r <= p.max_reach


def survey_views(
    prior: ModelPrior,
    T_prior: NDArray[np.float64],
    params: SurveyParams | None = None,
    base_xyz: Sequence[float] = (0.0, 0.0, 0.0),
) -> list[NDArray[np.float64]]:
    """Camera poses ``T_world_cam`` for the survey (module docstring)."""
    p = params or SurveyParams()
    if p.fixed_views:
        return fixed_views(p)
    base = np.asarray(base_xyz, float)
    fp = transform_points(T_prior, prior.footprint())  # world, top face
    z_top = float(fp[:, 2].mean())
    center = fp.mean(axis=0)
    h = center[:2] - base[:2]
    h = unit(np.r_[h, 0.0]) if np.linalg.norm(h) > 1e-6 else np.array([1.0, 0, 0])
    t = np.cross([0.0, 0.0, 1.0], h)
    # Footprint grown by the margin, in (h, t) coordinates.
    rel = fp[:, :2] - base[:2]
    ah, at = rel @ h[:2], rel @ t[:2]
    h_lo, h_hi = ah.min() - p.margin, ah.max() + p.margin
    t_lo, t_hi = at.min() - p.margin, at.max() + p.margin
    st, sh = p.step
    hs = np.arange(h_lo + 0.5 * sh, h_hi, sh)
    ts = np.arange(t_lo + 0.5 * st, t_hi, st)
    views: list[NDArray] = []
    down = np.array([0.0, 0.0, -1.0])
    # Footprint grown by the margin in the cage frame (rotated rectangle).
    fc = prior.footprint()
    c_lo, c_hi = fc[:, :2].min(axis=0) - p.margin, fc[:, :2].max(axis=0) + p.margin
    T_cw = np.linalg.inv(T_prior)

    def on_cage(target: NDArray) -> bool:
        q = T_cw[:3, :3] @ target + T_cw[:3, 3]
        return bool(np.all(q[:2] >= c_lo) and np.all(q[:2] <= c_hi))

    for i, a in enumerate(hs):
        row = ts if i % 2 == 0 else ts[::-1]  # serpentine
        for j, b in enumerate(row):
            target = np.r_[base[:2] + a * h[:2] + b * t[:2], z_top]
            if not on_cage(target):
                continue
            sign = 1.0 if (i + j) % 2 == 0 else -1.0
            look = rotation_about_axis(t, np.radians(p.tilt_deg) * sign) @ down
            eye = target - p.standoff * look
            if not _reach_ok(eye, base, p):
                continue
            views.append(look_at(eye, target, h))

    # Oblique views toward the nearest reachable predicted corners (first in
    # the list: they reach closest to the cage, so the robot does them from
    # the start pose and ends the survey on a top-down raster view).
    corner_views: list[NDArray] = []
    order = np.argsort(np.linalg.norm(fp[:, :2] - base[:2], axis=1))
    added = 0
    el = np.radians(p.corner_elevation_deg)
    for k in order:
        if added >= p.corner_views:
            break
        corner = fp[k]
        inward = unit(np.r_[center[:2] - corner[:2], 0.0])
        for hor in (inward, -inward):  # camera outside the corner first, then inside
            look = unit(np.cos(el) * hor + np.sin(el) * down)
            eye = corner - p.standoff * look
            if _reach_ok(eye, base, p):
                corner_views.append(look_at(eye, corner, np.array([0.0, 0.0, 1.0])))
                added += 1
                break
    return corner_views + views


def fixed_views(p: SurveyParams) -> list[NDArray[np.float64]]:
    """``T_world_cam`` of the fixed scan poses (robot base frame, no prior).
    Image up = world +x (away from the robot), so the wide image axis runs
    along world y."""
    out = []
    for v in p.fixed_views:
        if len(v) != 6:
            raise ValueError(f"fixed view {v}: need (eye x y z, target x y z)")
        out.append(look_at(np.array(v[:3]), np.array(v[3:]), (1.0, 0.0, 0.0)))
    return out


__all__ = ["fixed_views", "survey_views"]
