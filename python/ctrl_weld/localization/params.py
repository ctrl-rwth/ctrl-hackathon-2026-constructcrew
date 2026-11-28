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
            d[f.name] = tuple(float(x) for x in d[f.name])
    return cls(**d)


@dataclass(frozen=True)
class ModelParams:
    sample_step: float = 0.005  # m


@dataclass(frozen=True)
class SurveyParams:
    standoff: float = 0.35  # m
    tilt_deg: float = 10.0
    step: tuple[float, float] = (0.30, 0.22)  # m
    margin: float = 0.20  # m
    min_reach: float = 0.35  # m
    max_reach: float = 1.00  # m
    corner_views: int = 2
    corner_elevation_deg: float = 50.0


@dataclass(frozen=True)
class GlobalParams:
    voxel: float = 0.004  # m
    crop_margin: float = 0.30  # m
    crop_below: float = 0.03  # m
    top_percentile: float = 99.5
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
class LocalizationParams:
    model: ModelParams = field(default_factory=ModelParams)
    survey: SurveyParams = field(default_factory=SurveyParams)
    global_: GlobalParams = field(default_factory=GlobalParams)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> LocalizationParams:
        d = dict(d or {})
        unknown = set(d) - {"model", "survey", "global"}
        if unknown:
            raise KeyError(f"unknown localization sections: {sorted(unknown)}")
        return cls(
            _build(ModelParams, d.get("model"), "model"),
            _build(SurveyParams, d.get("survey"), "survey"),
            _build(GlobalParams, d.get("global"), "global"),
        )

    @classmethod
    def load(cls, name_or_path: str | Path = "default") -> LocalizationParams:
        return cls.from_dict(load_config("localization", name_or_path))


__all__ = ["GlobalParams", "LocalizationParams", "ModelParams", "SurveyParams"]
