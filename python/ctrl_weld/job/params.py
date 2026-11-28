"""Job parameters: ``configs/job/<name>.yaml`` (units: m, s, deg)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ctrl_weld.config import load_config
from ctrl_weld.job.split import SplitRule


@dataclass
class JobParams:
    scenario: str = "A"
    scenarios: dict[str, SplitRule] = field(
        default_factory=lambda: {"A": SplitRule(("edge",), ("inner_even",))}
    )
    faces: tuple[str, ...] = ()  # face labels the plan covers; () = all
    normal_tol_deg: float = 20.0  # [deg] face clustering of crossing normals
    plane_tol: float = 0.03  # [m] face clustering of plane offsets
    search_radius: float = 0.05  # [m] look-and-refine search radius
    gap_limit: float = 0.002  # [m] max bar surface gap the robot welds
    dwell: float = 1.0  # [s] wait at the welding pose
    relocalize_shift: float = 0.010  # [m] consistent shift -> re-localize
    demo_mode: bool = False  # cage fully wired: "already tied" is not a skip reason
    jobs_dir: str = "data/jobs"  # repo-relative
    motion: dict[str, float] = field(
        default_factory=lambda: {
            "tilt_deg": 30.0,  # [deg]
            "standoff": 0.010,  # [m]
            "approach": 0.100,  # [m]
            "approach_slowdown": 0.3,
            "min_segment": 0.5,  # [s]
        }
    )

    def rule(self, scenario: str | None = None) -> SplitRule:
        name = scenario or self.scenario
        if name not in self.scenarios:
            raise KeyError(
                f"no split scenario {name!r}; known: {sorted(self.scenarios)}"
            )
        return self.scenarios[name]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> JobParams:
        d = dict(d)
        grid = d.pop("grid", {}) or {}
        scen = d.pop("scenarios", None)
        kw: dict[str, Any] = {}
        if scen is not None:
            kw["scenarios"] = {str(k): SplitRule.from_dict(v) for k, v in scen.items()}
        if "faces" in d:
            kw["faces"] = tuple(d.pop("faces") or ())
        for k in ("normal_tol_deg", "plane_tol"):
            if k in grid:
                kw[k] = float(grid.pop(k))
        if grid:
            raise ValueError(f"job config grid: unknown keys {sorted(grid)}")
        known = set(cls.__dataclass_fields__) - {"scenarios", "faces"}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"job config: unknown keys {sorted(unknown)}")
        if "motion" in d:
            m = d.pop("motion") or {}
            base = cls().motion
            bad = set(m) - set(base)
            if bad:
                raise ValueError(f"job config motion: unknown keys {sorted(bad)}")
            kw["motion"] = {**base, **{k: float(v) for k, v in m.items()}}
        kw.update(d)
        p = cls(**kw)
        p.rule()  # the default scenario must exist
        return p

    @classmethod
    def load(cls, name_or_path: str | Path = "default") -> JobParams:
        return cls.from_dict(load_config("job", name_or_path))

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "scenarios": {k: v.to_dict() for k, v in self.scenarios.items()},
            "faces": list(self.faces),
            "grid": {
                "normal_tol_deg": self.normal_tol_deg,
                "plane_tol": self.plane_tol,
            },
            "search_radius": self.search_radius,
            "gap_limit": self.gap_limit,
            "dwell": self.dwell,
            "relocalize_shift": self.relocalize_shift,
            "demo_mode": self.demo_mode,
            "jobs_dir": self.jobs_dir,
            "motion": dict(self.motion),
        }


__all__ = ["JobParams"]
