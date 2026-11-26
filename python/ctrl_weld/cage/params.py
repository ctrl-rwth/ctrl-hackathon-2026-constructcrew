"""Typed parameters for the cage generator (mirrors ``configs/cage/*.yaml``).

Units: metres, radians. Every section has defaults, so a YAML file only needs
the keys it changes. Unknown keys are rejected to catch typos.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from typing import Any

CAGE_TYPES = ("beam", "mat")
TIE_PATTERNS = ("corners", "random", "checker")
TIE_STYLES = ("snap", "saddle")


@dataclass
class Placement:
    """Cage frame -> world (robot base) frame."""

    xyz: list[float] = field(default_factory=lambda: [0.5, 0.0, 0.0])  # [m]
    rpy: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])  # [rad]


@dataclass
class StateParams:
    """How crossings are split into tied / welded / open."""

    pattern: str = "corners"  # corners | random | checker (which get tied first)
    tied_fraction: float = 0.35  # share of crossings with a tie wire
    welded_fraction: float = 0.10  # share with a weld bead; the rest are open


@dataclass
class TieParams:
    """Tie wire geometry."""

    styles: dict[str, float] = field(
        default_factory=lambda: {"snap": 0.5, "saddle": 0.5}
    )  # relative weights
    wire_radius: float = 0.0007  # [m] (1.4 mm annealed wire)
    pigtail_length: list[float] = field(
        default_factory=lambda: [0.012, 0.025]
    )  # [min, max] twisted end length [m]


@dataclass
class JitterParams:
    """Uniform placement noise; every shift keeps the bars in contact."""

    bar_end: float = 0.005  # max shift of each bar end along its own axis [m]
    spacing: float = 0.006  # max shift of a stirrup / grid bar from nominal [m]
    lateral: float = 0.004  # max slide of an intermediate beam bar along its face [m]


@dataclass
class BeamParams:
    """Beam cage: longitudinal bars along cage x inside closed stirrups."""

    length: float = 1.1  # longitudinal bar length [m]
    width: float = 0.30  # outer stirrup width along cage y [m]
    height: float = 0.40  # outer stirrup height along cage z [m]
    longitudinal_diameter: float = 0.016  # corner bars [m]
    intermediate_diameter: float | None = None  # [m]; None = longitudinal_diameter
    # Intermediate longitudinal bars per face, between the corner bars (missing
    # faces = 0).
    # left = -y face, right = +y face, bottom = z near 0, top = z near height.
    intermediate: dict[str, int] = field(
        default_factory=lambda: {"top": 0, "bottom": 0, "left": 1, "right": 1}
    )
    stirrup_diameter: float = 0.008  # [m]
    stirrup_spacing: float = 0.15  # centre to centre along x [m]
    end_offset: float = 0.05  # min distance from bar end to the first stirrup [m]
    bend_segments: int = 6  # polyline segments per 90 deg stirrup bend (even)


@dataclass
class TopMatParams:
    """Optional upper mat on vertical spacer bars (chairs): makes the mat 3D."""

    enabled: bool = True
    size: list[float] = field(default_factory=lambda: [0.45, 0.30])  # x, y [m]
    height: float = 0.12  # underside of the upper mat above cage z = 0 [m]
    chair_diameter: float = 0.010  # [m]
    chair_spacing: float = 0.30  # approx. spacing of chairs along x [m]


@dataclass
class MatParams:
    """Two-layer grid: x-bars below, y-bars resting on top."""

    size: list[float] = field(default_factory=lambda: [0.8, 0.6])  # x, y [m]
    x_bar_diameter: float = 0.010  # bars running along x (lower layer) [m]
    y_bar_diameter: float = 0.010  # bars running along y (upper layer) [m]
    x_bar_spacing: float = 0.15  # spacing of x-bars, measured along y [m]
    y_bar_spacing: float = 0.15  # spacing of y-bars, measured along x [m]
    edge_cover: float = 0.05  # min bar overhang past the outermost crossing [m]
    base_height: float = 0.025  # underside of the lower layer above z = 0 [m]
    top_mat: TopMatParams = field(default_factory=TopMatParams)


@dataclass
class CageParams:
    """All generator parameters. ``type`` selects ``beam`` or ``mat``."""

    type: str = "beam"
    placement: Placement = field(default_factory=Placement)
    states: StateParams = field(default_factory=StateParams)
    ties: TieParams = field(default_factory=TieParams)
    jitter: JitterParams = field(default_factory=JitterParams)
    beam: BeamParams = field(default_factory=BeamParams)
    mat: MatParams = field(default_factory=MatParams)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CageParams:
        params = _from_dict(cls, d, "cage")
        params.validate()
        return params

    def to_dict(self) -> dict[str, Any]:
        """Resolved parameters; only the section of the active cage type."""
        d = dataclasses.asdict(self)
        d.pop("mat" if self.type == "beam" else "beam")
        if self.type == "beam" and self.beam.intermediate_diameter is None:
            d["beam"]["intermediate_diameter"] = self.beam.longitudinal_diameter
        return d

    def validate(self) -> None:
        if self.type not in CAGE_TYPES:
            raise ValueError(
                f"cage type must be one of {CAGE_TYPES}, got {self.type!r}"
            )
        s = self.states
        if s.pattern not in TIE_PATTERNS:
            raise ValueError(f"states.pattern must be one of {TIE_PATTERNS}")
        if not (0 <= s.tied_fraction <= 1 and 0 <= s.welded_fraction <= 1):
            raise ValueError("state fractions must be in [0, 1]")
        if s.tied_fraction + s.welded_fraction > 1 + 1e-9:
            raise ValueError("tied_fraction + welded_fraction must be <= 1")
        unknown = set(self.ties.styles) - set(TIE_STYLES)
        if unknown or sum(self.ties.styles.values()) <= 0:
            raise ValueError(
                f"ties.styles: weights for {TIE_STYLES} with a positive sum"
            )
        if len(self.placement.xyz) != 3 or len(self.placement.rpy) != 3:
            raise ValueError("placement.xyz and placement.rpy need 3 values")
        j = self.jitter
        if min(j.bar_end, j.spacing, j.lateral) < 0:
            raise ValueError("jitter amplitudes must be >= 0")
        if self.type == "beam":
            b = self.beam
            if b.bend_segments < 2 or b.bend_segments % 2:
                raise ValueError("beam.bend_segments must be even and >= 2")
            if set(b.intermediate) - {"top", "bottom", "left", "right"}:
                raise ValueError("beam.intermediate keys: top, bottom, left, right")
            if b.end_offset <= j.bar_end + j.spacing + b.stirrup_diameter / 2:
                raise ValueError("beam.end_offset must exceed the end + spacing jitter")
            if b.stirrup_spacing <= 2 * j.spacing + b.stirrup_diameter:
                raise ValueError("beam.stirrup_spacing too small for the jitter")
        else:
            m = self.mat
            if m.edge_cover <= j.bar_end + j.spacing + max(
                m.x_bar_diameter, m.y_bar_diameter
            ):
                raise ValueError("mat.edge_cover must exceed the end + spacing jitter")
            if min(m.x_bar_spacing, m.y_bar_spacing) <= 2 * j.spacing + 0.05:
                raise ValueError(
                    "mat bar spacing too small (needs > 2 * jitter + 50 mm)"
                )
            t = m.top_mat
            if t.enabled and t.height <= m.base_height + 2 * (
                m.x_bar_diameter + m.y_bar_diameter
            ):
                raise ValueError("mat.top_mat.height must clear the lower mat")


def _from_dict(cls: type, d: dict[str, Any] | None, where: str) -> Any:
    """Build dataclass ``cls`` from a (partial) dict, recursing into sections."""
    d = d or {}
    if not isinstance(d, dict):
        raise TypeError(f"{where}: expected a mapping, got {type(d).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(
            f"{where}: unknown keys {sorted(unknown)}; allowed {sorted(names)}"
        )
    kwargs: dict[str, Any] = {}
    for key, value in d.items():
        hint = hints[key]
        if dataclasses.is_dataclass(hint) and isinstance(hint, type):
            kwargs[key] = _from_dict(hint, value, f"{where}.{key}")
        elif typing.get_origin(hint) is dict:
            kwargs[key] = dict(value or {})  # replaces the default mapping
        elif typing.get_origin(hint) is list:
            kwargs[key] = [float(v) for v in value]
        elif hint is float:
            kwargs[key] = float(value)
        elif isinstance(hint, types.UnionType) and value is not None:
            kwargs[key] = float(value)  # float | None
        else:
            kwargs[key] = value
    return cls(**kwargs)
