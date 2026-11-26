"""Debug mesh export of a cage (bars, tie wires, weld beads) with trimesh.

Bars become capsule chains (a cylinder per segment plus a sphere per vertex),
tie wires thin tubes, weld beads scaled icospheres. Not watertight; meant for
looking at the cage in a mesh viewer, not for simulation.
"""

from __future__ import annotations

import numpy as np
import trimesh

from ctrl_weld.cage.model import Cage
from ctrl_weld.geometry import polyline_segments


def _tube(
    points: np.ndarray, radius: float, sections: int, joints: bool
) -> list[trimesh.Trimesh]:
    parts = []
    for _, a, b in polyline_segments(points):
        if np.linalg.norm(b - a) > 1e-9:
            parts.append(
                trimesh.creation.cylinder(
                    radius=radius, segment=[a, b], sections=sections
                )
            )
    if joints:
        ball = trimesh.creation.icosphere(subdivisions=1, radius=radius)
        for p in points:
            parts.append(ball.copy().apply_translation(p))
    return parts


def cage_mesh(cage: Cage, world: bool = False) -> trimesh.Trimesh:
    """One mesh of the whole cage, in the cage frame (or world if ``world``)."""
    parts: list[trimesh.Trimesh] = []
    for bar in cage.bars:
        parts += _tube(bar.points, bar.radius, 16, joints=True)
    for tie in cage.tie_wires:
        parts += _tube(tie.points, tie.radius, 6, joints=False)
    for bead in cage.weld_beads:
        blob = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        T = np.eye(4)
        T[:3, :3] = bead.axes @ np.diag(bead.radii)
        T[:3, 3] = bead.center
        parts.append(blob.apply_transform(T))
    mesh = trimesh.util.concatenate(parts)
    if world:
        mesh.apply_transform(cage.T_world_cage)
    return mesh
