"""Localization parameters from ``configs/localization/<name>.yaml``.

Units: m and rad, except keys ending in ``_deg``. See the YAML for comments.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from ctrl_weld.config import load_config


def _build(cls, d: dict[str, Any] | None, section: str):
    d = dict(d or {})
    names = {f.name for f in fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise KeyError(f"unknown localization.{section} params: {sorted(unknown)}")
    for f in fields(cls):
        if f.name in d and isinstance(d[f.name], list):
            d[f.name] = tuple(
                tuple(float(y) for y in x) if isinstance(x, list) else float(x)
                for x in d[f.name]
            )
    return cls(**d)


@dataclass(frozen=True)
class ModelParams:
    sample_step: float = 0.005  # m


@dataclass(frozen=True)
class SurveyParams:
    standoff: float = 0.42  # m
    tilt_deg: float = 10.0
    step: tuple[float, float] = (0.40, 0.26)  # m
    margin: float = 0.20  # m
    min_reach: float = 0.35  # m
    max_reach: float = 1.00  # m
    corner_views: int = 0
    corner_elevation_deg: float = 50.0
    # Fixed scan poses in the robot base frame, (eye x, y, z, target x, y, z)
    # [m] each: the same at every robot position, safe without a good prior.
    # Empty = the raster over the prior footprint.
    fixed_views: tuple[tuple[float, ...], ...] = ()
    # World direction of the image "up" (-y) in the fixed views: (1, 0, 0) =
    # landscape, wide image axis along world y; (0, +-1, 0) = portrait, wide
    # image axis along world x (forward).
    fixed_view_up: tuple[float, ...] = (1.0, 0.0, 0.0)
    # > 0: one fixed view (the first) plus the same arm pose with joint_1
    # turned by -/+ this [deg] (the camera swivels about the robot base; the
    # wrist does not move).
    swivel_deg: float = 0.0


@dataclass(frozen=True)
class GlobalParams:
    voxel: float = 0.004  # m
    crop_margin: float = 0.30  # m
    crop_below: float = 0.03  # m
    top_percentile: float = 99.5
    z_search: float = 0.06  # m
    top_inset: float = 0.20  # m
    top_band_frac: float = 0.2
    yaw_search_deg: float = 30.0
    shift_search: float = 0.25  # m
    shift_step: float = 0.05  # m
    direction_radius: float = 0.015  # m
    coarse_points: int = 3000
    coarse_iters: int = 8
    fine_iters: int = 20
    keep: int = 6
    huber: float = 0.002  # m
    trim: float = 0.8
    max_corr: tuple[float, float] = (0.035, 0.008)  # m
    inlier_dist: float = 0.003  # m
    empty_dist: float = 0.008  # m
    visibility_stride: int = 8  # px
    min_score: float = 0.35
    min_margin: float = 0.10
    dedupe: tuple[float, float] = (0.012, 1.5)  # m, deg
    seed: int = 0


@dataclass(frozen=True)
class RefineParams:
    window: float = 0.060  # m
    normal_window: float = 0.025  # m
    lateral: float = 0.030  # m
    tube: float = 0.010  # m
    exclude: float = 0.015  # m
    direction_radius: float = 0.008  # m
    direction_cos: float = 0.85
    huber: float = 0.0015  # m
    arm_min_points: int = 15
    min_points_ok: int = 60
    min_points_review: int = 25
    min_arms_ok: int = 3
    min_arms_review: int = 2
    rms_ok: float = 0.0025  # m
    rms_review: float = 0.0035  # m
    direction_ok_deg: float = 8.0
    direction_review_deg: float = 15.0
    bar_angle_ok_deg: float = 75.0
    bar_angle_review_deg: float = 60.0
    shift_ok: float = 0.020  # m
    shift_review: float = 0.035  # m
    gap_limit: float = 0.003  # m
    neighbour_lateral: float = 0.003  # m
    neighbour_max_dist: float = 0.15  # m
    seed: int = 0


@dataclass(frozen=True)
class LocalizationParams:
    model: ModelParams = field(default_factory=ModelParams)
    survey: SurveyParams = field(default_factory=SurveyParams)
    global_: GlobalParams = field(default_factory=GlobalParams)
    refine: RefineParams = field(default_factory=RefineParams)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> LocalizationParams:
        d = dict(d or {})
        unknown = set(d) - {"model", "survey", "global", "refine"}
        if unknown:
            raise KeyError(f"unknown localization sections: {sorted(unknown)}")
        return cls(
            _build(ModelParams, d.get("model"), "model"),
            _build(SurveyParams, d.get("survey"), "survey"),
            _build(GlobalParams, d.get("global"), "global"),
            _build(RefineParams, d.get("refine"), "refine"),
        )

    @classmethod
    def load(cls, name_or_path: str | Path = "default") -> LocalizationParams:
        return cls.from_dict(load_config("localization", name_or_path))


__all__ = [
    "GlobalParams",
    "LocalizationParams",
    "ModelParams",
    "RefineParams",
    "SurveyParams",
]
