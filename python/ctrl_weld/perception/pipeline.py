"""Perception v0: depth frames -> fused cloud -> bars -> crossings with states.

Pure Python (no ROS). Input frames carry a z-depth image [m] (0 = invalid),
the pinhole ``K`` [px] and ``T_world_cam`` (optical RDF camera frame -> world
= robot base frame). Parameters live in ``configs/perception/<name>.yaml``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ctrl_weld.cage.model import Cage
from ctrl_weld.config import load_config
from ctrl_weld.perception.bars import BarParams, FittedBar, fit_bars
from ctrl_weld.perception.crossings import (
    CrossingParams,
    DetectedCrossing,
    detect_crossings,
)
from ctrl_weld.perception.fusion import FusedCloud, FusionParams, fuse_frames
from ctrl_weld.perception.synthetic import Frame


@dataclass
class PerceptionParams:
    fusion: FusionParams = field(default_factory=FusionParams)
    bars: BarParams = field(default_factory=BarParams)
    crossings: CrossingParams = field(default_factory=CrossingParams)
    # Sections other stages ignore (e.g. ``synthetic`` for the eval scanner).
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> PerceptionParams:
        d = dict(d or {})
        return cls(
            FusionParams.from_dict(d.pop("fusion", None)),
            BarParams.from_dict(d.pop("bars", None)),
            CrossingParams.from_dict(d.pop("crossings", None)),
            d,
        )

    @classmethod
    def load(cls, name_or_path: str | Path = "default") -> PerceptionParams:
        """``configs/perception/<name>.yaml`` or a YAML path."""
        return cls.from_dict(load_config("perception", name_or_path))


@dataclass
class Detection:
    """Perception result in the world frame."""

    cloud: FusedCloud
    bars: list[FittedBar]
    crossings: list[DetectedCrossing]
    timings: dict[str, float] = field(default_factory=dict)  # per stage [s]

    def as_cage(self) -> Cage:
        """The detection as a :class:`Cage` (world frame, ``T_world_cage = I``)."""
        return Cage(
            [fb.bar for fb in self.bars],
            [dc.crossing for dc in self.crossings],
            meta={
                "source": "ctrl_weld.perception",
                "confidence": [dc.confidence for dc in self.crossings],
                "needs_review": [dc.needs_review for dc in self.crossings],
            },
        )


def detect(
    frames: Sequence[Frame], params: PerceptionParams | None = None
) -> Detection:
    """Run fusion, bar fitting and crossing detection on depth frames."""
    p = params or PerceptionParams()
    t0 = time.perf_counter()
    cloud = fuse_frames(frames, p.fusion)
    t1 = time.perf_counter()
    fit = fit_bars(cloud.points, cloud.view_dirs, p.bars)
    t2 = time.perf_counter()
    crossings = detect_crossings(
        fit.as_bars(),
        cloud.points,
        cloud.view_dirs,
        p.crossings,
        weights=[len(fb.inliers) for fb in fit.bars],
        ranges=cloud.ranges,
    )
    t3 = time.perf_counter()
    timings = {
        "fusion": t1 - t0,
        "bars": t2 - t1,
        "crossings": t3 - t2,
        "total": t3 - t0,
    }
    for k, v in fit.timings.items():
        timings[f"bars.{k}"] = v
    return Detection(cloud, fit.bars, crossings, timings)


def summary(det: Detection) -> dict[str, Any]:
    """Counts and timings for logging."""
    states: dict[str, int] = {}
    for dc in det.crossings:
        states[dc.state.value] = states.get(dc.state.value, 0) + 1
    return {
        "points": len(det.cloud),
        "bars": len(det.bars),
        "crossings": len(det.crossings),
        "states": states,
        "needs_review": int(np.sum([dc.needs_review for dc in det.crossings])),
        "timings": {k: round(v, 3) for k, v in det.timings.items()},
    }


__all__ = ["Detection", "PerceptionParams", "detect", "summary"]
