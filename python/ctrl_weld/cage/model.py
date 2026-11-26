"""Shared rebar cage data model.

This is the contract between the cage generator, the MuJoCo scene builder,
perception (as ground truth for metrics only) and the Rerun twin.

Units and frames: metres, radians. All geometry is expressed in the **cage
frame**; ``Cage.T_world_cage`` places the cage in the world (robot base) frame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Vec3 = NDArray[np.float64]


class CrossingState(str, Enum):
    """Connection state of a bar crossing."""

    OPEN = "open"  # touching bars, no connection yet: needs a weld
    TIED = "tied"  # tie wire present
    WELDED = "welded"  # weld bead present


@dataclass
class Bar:
    """One rebar as a polyline centreline with a nominal radius.

    ``points`` is (N, 3), N >= 2, in the cage frame [m]. Straight bars have
    N = 2; stirrups and bent bars approximate bends with short segments.
    """

    id: int
    points: NDArray[np.float64]
    radius: float  # nominal bar radius [m] (e.g. 0.006 for a 12 mm bar)
    role: str = "bar"  # free text: "longitudinal", "stirrup", "grid_x", ...

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64).reshape(-1, 3)
        if len(self.points) < 2:
            raise ValueError(f"bar {self.id} needs at least 2 points")
        if self.radius <= 0:
            raise ValueError(f"bar {self.id} radius must be positive")

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())


@dataclass
class Crossing:
    """Contact between two bars.

    ``point`` is the contact point between the two bar surfaces (midpoint of
    the closest points of the centrelines). ``dir_a``/``dir_b`` are unit
    tangents of bars ``bar_ids[0]``/``bar_ids[1]`` at the crossing.
    ``normal`` is the unit normal of the plane of the two bars, pointing to the
    side a torch can approach from (outward for an outer cage layer).
    """

    id: int
    bar_ids: tuple[int, int]
    point: Vec3
    dir_a: Vec3
    dir_b: Vec3
    normal: Vec3
    state: CrossingState = CrossingState.OPEN

    def __post_init__(self) -> None:
        self.bar_ids = (int(self.bar_ids[0]), int(self.bar_ids[1]))
        self.point = np.asarray(self.point, dtype=np.float64).reshape(3)
        for name in ("dir_a", "dir_b", "normal"):
            v = np.asarray(getattr(self, name), dtype=np.float64).reshape(3)
            n = np.linalg.norm(v)
            if n < 1e-9:
                raise ValueError(f"crossing {self.id}: {name} has zero length")
            setattr(self, name, v / n)
        self.state = CrossingState(self.state)


@dataclass
class TieWire:
    """Tie wire geometry at a crossing (polyline centreline, cage frame)."""

    crossing_id: int
    points: NDArray[np.float64]
    radius: float = 0.0007  # ~1.4 mm annealed tie wire [m]

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64).reshape(-1, 3)


@dataclass
class WeldBead:
    """Weld bead at a welded crossing, modelled as an ellipsoid (cage frame).

    ``radii`` are the semi-axes [m] along the columns of ``axes`` (a 3x3
    rotation matrix whose columns are the principal axes in the cage frame).
    """

    crossing_id: int
    center: Vec3
    radii: Vec3
    axes: NDArray[np.float64] = field(default_factory=lambda: np.eye(3))

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, dtype=np.float64).reshape(3)
        self.radii = np.asarray(self.radii, dtype=np.float64).reshape(3)
        self.axes = np.asarray(self.axes, dtype=np.float64).reshape(3, 3)
        if np.any(self.radii <= 0):
            raise ValueError(f"weld bead {self.crossing_id}: radii must be positive")


@dataclass
class Cage:
    """A generated or reconstructed rebar cage."""

    bars: list[Bar]
    crossings: list[Crossing]
    tie_wires: list[TieWire] = field(default_factory=list)
    # 4x4 homogeneous transform: cage frame -> world (robot base) frame.
    T_world_cage: NDArray[np.float64] = field(default_factory=lambda: np.eye(4))
    meta: dict[str, Any] = field(default_factory=dict)  # seed, params, generator
    weld_beads: list[WeldBead] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.T_world_cage = np.asarray(self.T_world_cage, dtype=np.float64)
        if self.T_world_cage.shape != (4, 4):
            raise ValueError("T_world_cage must be 4x4")

    def bar(self, bar_id: int) -> Bar:
        for b in self.bars:
            if b.id == bar_id:
                return b
        raise KeyError(bar_id)

    def crossings_in(self, state: CrossingState) -> list[Crossing]:
        return [c for c in self.crossings if c.state == state]

    # --- serialization (JSON, used for ground truth files and the dataset) ---

    def to_dict(self) -> dict[str, Any]:
        return {
            "bars": [
                {
                    "id": b.id,
                    "points": b.points.tolist(),
                    "radius": b.radius,
                    "role": b.role,
                }
                for b in self.bars
            ],
            "crossings": [
                {
                    "id": c.id,
                    "bar_ids": list(c.bar_ids),
                    "point": c.point.tolist(),
                    "dir_a": c.dir_a.tolist(),
                    "dir_b": c.dir_b.tolist(),
                    "normal": c.normal.tolist(),
                    "state": c.state.value,
                }
                for c in self.crossings
            ],
            "tie_wires": [
                {
                    "crossing_id": t.crossing_id,
                    "points": t.points.tolist(),
                    "radius": t.radius,
                }
                for t in self.tie_wires
            ],
            "weld_beads": [
                {
                    "crossing_id": w.crossing_id,
                    "center": w.center.tolist(),
                    "radii": w.radii.tolist(),
                    "axes": w.axes.tolist(),
                }
                for w in self.weld_beads
            ],
            "T_world_cage": self.T_world_cage.tolist(),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Cage:
        return cls(
            bars=[Bar(**b) for b in d["bars"]],
            crossings=[Crossing(**c) for c in d["crossings"]],
            tie_wires=[TieWire(**t) for t in d.get("tie_wires", [])],
            T_world_cage=np.asarray(d.get("T_world_cage", np.eye(4))),
            meta=d.get("meta", {}),
            weld_beads=[WeldBead(**w) for w in d.get("weld_beads", [])],
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> Cage:
        return cls.from_dict(json.loads(Path(path).read_text()))
