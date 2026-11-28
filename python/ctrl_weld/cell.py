"""Static cell fixtures from ``configs/cell``: floor, robot stand, cage sawhorses.

:func:`cell_parts` turns a :class:`~ctrl_weld.hardware.CellConfig` into simple
primitives (boxes, cylinders) in the ``world`` frame; :func:`add_cell_parts`
adds them as visual + collision elements to the URDF link ``table`` (the
stand column from ``cell.urdf.xacro``), so every consumer of the cell URDF gets
them: robot_state_publisher / RViz, MoveIt (collision objects of the robot
model: the existing SRDF entries for ``table`` stay valid), the MuJoCo scene
(URDF import) and the Rerun twin (URDF logger).

:func:`place_cage` puts a cage on the cell's sawhorses: with a ``cage_support``
section the cage frame is the support frame (centre of the footprint on top of
the sawhorse beams), whatever the cage's own placement says.

Units: m, rad. Frames: ``world`` (stand top under the robot base, z up).
"""

from __future__ import annotations

import dataclasses
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from ctrl_weld.cage.model import Cage
from ctrl_weld.hardware import CellConfig
from ctrl_weld.urdf import matrix_to_rpy, transform

TABLE_LINK = "table"
FLOOR_GAP = (
    0.001  # [m] floor slab top below floor_z (MuJoCo draws its plane at floor_z)
)

# Colours (rgba) estimated from the photo of the test stand.
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    "cell_floor": (0.58, 0.32, 0.23, 1.0),  # terracotta tiles
    "cell_profile_black": (0.10, 0.10, 0.11, 1.0),  # aluminium profile, black
    "cell_profile_blue": (0.13, 0.22, 0.42, 1.0),  # base frame, blue
    "cell_plate_wood": (0.80, 0.68, 0.50, 1.0),  # top plate (plywood)
    "cell_caster": (0.20, 0.20, 0.21, 1.0),
    "cell_sawhorse_wood": (0.87, 0.77, 0.58, 1.0),  # spruce
}


@dataclass(frozen=True)
class Part:
    """One primitive in ``world``: ``box`` (size x y z) or ``cylinder`` (r, length)."""

    name: str
    kind: str  # "box" | "cylinder"
    size: tuple[float, ...]  # box: (x, y, z); cylinder: (radius, length)
    xyz: tuple[float, float, float]  # centre [m]
    rpy: tuple[float, float, float]  # URDF roll, pitch, yaw [rad]
    material: str  # key of MATERIALS
    group: str  # "floor" | "stand" | "cage_support"

    def matrix(self) -> np.ndarray:
        return transform(self.xyz, self.rpy)


def _box(name, size, xyz, rpy=(0.0, 0.0, 0.0), material="", group="") -> Part:
    return Part(
        name,
        "box",
        tuple(float(v) for v in size),
        tuple(float(v) for v in xyz),  # type: ignore[arg-type]
        tuple(float(v) for v in rpy),  # type: ignore[arg-type]
        material,
        group,
    )


def floor_parts(cell: CellConfig) -> list[Part]:
    f = cell.floor
    z = cell.floor_z - FLOOR_GAP - f.thickness / 2.0
    return [
        _box(
            "floor_slab",
            (*f.size, f.thickness),
            (*f.xy, z),
            material="cell_floor",
            group="floor",
        )
    ]


def stand_parts(cell: CellConfig) -> list[Part]:
    """Top plate, base feet, diagonal braces and casters around the column."""
    s = cell.stand
    if s is None:
        return []
    cx, cy, _ = cell.table_xyz
    top, floor = cell.table_top_z, cell.floor_z
    half = (cell.table_size[0] / 2.0, cell.table_size[1] / 2.0)
    parts = [
        _box(
            "stand_top_plate",
            s.plate_size,
            (cx, cy, top - s.plate_size[2] / 2.0),
            material="cell_plate_wood",
            group="stand",
        )
    ]
    w, h = s.profile
    zf = floor + s.base_height + h / 2.0  # feet centre height
    foot_top = floor + s.base_height + h
    r = s.caster_diameter / 2.0
    # (name, unit direction (dx, dy), length, column half-width along it)
    dirs = [
        ("px", (1.0, 0.0), s.feet[0], half[0]),
        ("nx", (-1.0, 0.0), s.feet[1], half[0]),
        ("py", (0.0, 1.0), s.feet[2], half[1]),
        ("ny", (0.0, -1.0), s.feet[3], half[1]),
    ]
    for name, (dx, dy), length, col_half in dirs:
        if length <= 0:
            continue
        size = (length, w, h) if dx else (w, length, h)
        parts.append(
            _box(
                f"stand_foot_{name}",
                size,
                (cx + dx * length / 2.0, cy + dy * length / 2.0, zf),
                material="cell_profile_blue",
                group="stand",
            )
        )
        # Caster at the foot end: wheel axis horizontal, across the foot.
        end = (cx + dx * (length - w / 2.0), cy + dy * (length - w / 2.0))
        wheel_rpy = (math.pi / 2.0, 0.0, 0.0) if dx else (0.0, math.pi / 2.0, 0.0)
        parts.append(
            Part(
                f"stand_caster_{name}",
                "cylinder",
                (r, s.caster_width),
                (end[0], end[1], floor + r),
                wheel_rpy,
                "cell_caster",
                "stand",
            )
        )
        fork = s.base_height - r
        if fork > 1e-3:
            parts.append(
                _box(
                    f"stand_caster_fork_{name}",
                    (w * 0.6, w * 0.6, fork),
                    (end[0], end[1], floor + r + fork / 2.0),
                    material="cell_caster",
                    group="stand",
                )
            )
        # Diagonal brace from the column face down to the foot.
        run, rise = s.brace_run, s.brace_rise
        if run > 0 and length > col_half + run:
            bl = math.hypot(run, rise)
            mid = col_half + run / 2.0
            centre = (cx + dx * mid, cy + dy * mid, foot_top + rise / 2.0)
            # Box z along (-dx run, -dy run, rise) / bl (pointing up to the column).
            rpy = (math.atan2(dy * run, rise), math.atan2(-dx * run, rise), 0.0)
            parts.append(
                _box(
                    f"stand_brace_{name}",
                    (s.brace_profile, s.brace_profile, bl),
                    centre,
                    rpy,
                    material="cell_profile_blue",
                    group="stand",
                )
            )
    return parts


def cage_support_parts(cell: CellConfig) -> list[Part]:
    """Sawhorses (top beam + 4 splayed legs each) in world, at the support pose."""
    c = cell.cage_support
    if c is None:
        return []
    T = c.matrix()
    yaw = c.yaw
    bl, bw, bh = c.beam
    lx, ly = c.leg
    ax, ay = c.leg_spread
    parts: list[Part] = []

    def world(p_local) -> tuple[float, float, float]:
        p = T[:3, :3] @ np.asarray(p_local, dtype=float) + T[:3, 3]
        return (float(p[0]), float(p[1]), float(p[2]))

    for k, px in enumerate(c.positions):
        parts.append(
            _box(
                f"sawhorse_{k}_beam",
                (bw, bl, bh),
                world((px, 0.0, -bh / 2.0)),
                (0.0, 0.0, yaw),
                material="cell_sawhorse_wood",
                group="cage_support",
            )
        )
        top_z_local = -0.4 * bh  # leg tops (tilted boxes) stay below the beam top
        h = c.xyz[2] + top_z_local - cell.floor_z  # vertical leg drop [m]
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                top = np.array(
                    [
                        px + sx * (bw + lx) / 2.0,
                        sy * (bl / 2.0 - c.leg_inset),
                        top_z_local,
                    ]
                )
                v = np.array([sx * ax, sy * ay, -h])  # top -> foot (support axes)
                length = float(np.linalg.norm(v))
                u = -v / length  # box z (up the leg)
                R_local = transform(
                    (0, 0, 0), (math.asin(-u[1]), math.atan2(u[0], u[2]), 0.0)
                )[:3, :3]
                R = T[:3, :3] @ R_local
                rpy = tuple(float(a) for a in matrix_to_rpy(R))
                parts.append(
                    _box(
                        f"sawhorse_{k}_leg_{'p' if sx > 0 else 'n'}{'p' if sy > 0 else 'n'}",
                        (lx, ly, length),
                        world(top + v / 2.0),
                        rpy,
                        material="cell_sawhorse_wood",
                        group="cage_support",
                    )
                )
    return parts


def cell_parts(cell: CellConfig) -> list[Part]:
    """All fixtures of a cell (floor, stand details, sawhorses) in ``world``."""
    return floor_parts(cell) + stand_parts(cell) + cage_support_parts(cell)


def _fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def add_cell_parts(urdf_xml: str, cell: CellConfig, link: str = TABLE_LINK) -> str:
    """Add :func:`cell_parts` as visuals + collisions of the URDF link ``link``.

    The link frame is the column centre ``cell.table_xyz`` (no rotation; see
    ``world-table`` in ``cell.urdf.xacro``).
    """
    parts = cell_parts(cell)
    root = ET.fromstring(urdf_xml)
    target = next((e for e in root.findall("link") if e.get("name") == link), None)
    if target is None:
        raise KeyError(f"URDF has no link {link!r}")
    used = sorted({p.material for p in parts})
    for name in used:
        if any(m.get("name") == name for m in root.findall("material")):
            continue
        mat = ET.Element("material", name=name)
        ET.SubElement(mat, "color", rgba=_fmt(MATERIALS[name]))
        root.insert(0, mat)
    T_link_world = np.linalg.inv(transform(cell.table_xyz, (0.0, 0.0, 0.0)))
    for p in parts:
        T = T_link_world @ p.matrix()
        xyz, rpy = T[:3, 3], matrix_to_rpy(T[:3, :3])
        for tag in ("visual", "collision"):
            name = p.name if tag == "visual" else f"{p.name}_collision"
            elem = ET.SubElement(target, tag, name=name)
            ET.SubElement(elem, "origin", xyz=_fmt(xyz), rpy=_fmt(rpy))
            geom = ET.SubElement(elem, "geometry")
            if p.kind == "box":
                ET.SubElement(geom, "box", size=_fmt(p.size))
            else:
                ET.SubElement(
                    geom, "cylinder", radius=_fmt(p.size[:1]), length=_fmt(p.size[1:])
                )
            if tag == "visual":
                ET.SubElement(elem, "material", name=p.material)
    ET.indent(root, space="  ")
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def place_cage(cage: Cage | None, cell: CellConfig) -> Cage | None:
    """The cage on the cell's sawhorses (``cage_support`` pose), else unchanged."""
    if cage is None or cell.cage_support is None:
        return cage
    meta = dict(cage.meta)
    meta["placed_by_cell"] = cell.name
    return dataclasses.replace(cage, T_world_cage=cell.cage_support.matrix(), meta=meta)


__all__ = [
    "MATERIALS",
    "TABLE_LINK",
    "Part",
    "add_cell_parts",
    "cage_support_parts",
    "cell_parts",
    "floor_parts",
    "place_cage",
    "stand_parts",
]
