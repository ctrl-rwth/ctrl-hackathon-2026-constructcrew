"""Static cell fixtures from ``configs/cell``: robot stand, cage sawhorses.

:func:`cell_parts` turns a :class:`~ctrl_weld.hardware.CellConfig` into simple
primitives (boxes, cylinders) in the ``world`` frame; :func:`add_cell_parts`
adds them as visual + collision elements to the static URDF link ``stand``
(origin on the floor under the robot base, see ``cell.urdf.xacro``), so every
consumer of the cell URDF gets them: robot_state_publisher / RViz, MoveIt
(collision objects of the robot model; the SRDF disables ``stand`` only
against ``base_link`` / ``link_1``), the MuJoCo scene (URDF import) and the
Rerun twin (URDF logger). There is no floor geometry; the floor is the stand
origin (world z = -stand height), which the sawhorse legs reach down to.

:func:`place_cage` puts a cage on the cell's sawhorses: with a ``cage_support``
section the cage frame is the support frame (centre of the footprint on top of
the sawhorse beams), whatever the cage's own placement says.

Units: m, rad. Frames: ``world`` (robot base mounting face = stand top under
the robot base, z up), ``stand`` (floor, directly below ``world``).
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

STAND_LINK = "stand"

# Colours (rgba) estimated from the photo of the test stand.
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    "cell_profile_black": (0.10, 0.10, 0.11, 1.0),  # aluminium profile, black
    "cell_profile_blue": (0.13, 0.22, 0.42, 1.0),  # braces / plates, blue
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
    group: str  # "stand" | "cage_support"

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


def stand_parts(cell: CellConfig) -> list[Part]:
    """Column, top plate, H base (rails, crossbar, braces) and casters in ``world``.

    Built in the stand frame (origin on the floor under the robot base) and
    shifted by :attr:`CellConfig.stand_xyz`.
    """
    s = cell.stand
    ox, oy, oz = cell.stand_xyz
    parts: list[Part] = []

    def add(name, kind, size, xyz, rpy=(0.0, 0.0, 0.0), material=""):
        x, y, z = xyz
        parts.append(
            Part(
                name,
                kind,
                tuple(float(v) for v in size),
                (float(ox + x), float(oy + y), float(oz + z)),
                tuple(float(v) for v in rpy),  # type: ignore[arg-type]
                material,
                "stand",
            )
        )

    plate_t = s.top_plate[2] if s.top_plate is not None else 0.0
    if s.top_plate is not None:
        add(
            "stand_top_plate",
            "box",
            s.top_plate,
            (0.0, 0.0, s.height - plate_t / 2.0),
            material="cell_plate_wood",
        )
    z0, z1 = s.column_bottom, s.height - plate_t
    add(
        "stand_column",
        "box",
        (*s.column, z1 - z0),
        (0.0, 0.0, (z0 + z1) / 2.0),
        material="cell_profile_black",
    )
    b = s.base
    if b is None:
        return parts
    w, h = b.profile
    zc = b.height + h / 2.0  # rail / crossbar centre height
    half_y = b.rail_spacing / 2.0
    length = b.rail_front + b.rail_back
    r = b.caster_diameter / 2.0
    fork = b.height - r
    for side, sy in (("py", 1.0), ("ny", -1.0)):
        y = sy * half_y
        add(
            f"stand_rail_{side}",
            "box",
            (length, w, h),
            ((b.rail_front - b.rail_back) / 2.0, y, zc),
            material="cell_profile_black",
        )
        for end, x in (
            ("front", b.rail_front - w / 2.0),
            ("back", -(b.rail_back - w / 2.0)),
        ):
            # Wheel rolling along x: axis along y.
            add(
                f"stand_caster_{side}_{end}",
                "cylinder",
                (r, b.caster_width),
                (x, y, r),
                (math.pi / 2.0, 0.0, 0.0),
                material="cell_caster",
            )
            if fork > 1e-3:
                add(
                    f"stand_caster_fork_{side}_{end}",
                    "box",
                    (w * 0.6, w * 0.6, fork),
                    (x, y, r + fork / 2.0),
                    material="cell_caster",
                )
    # Crossbar along y between the rails' inner faces; the column stands on it.
    add(
        "stand_crossbar",
        "box",
        (w, b.rail_spacing - w, h),
        (0.0, 0.0, zc),
        material="cell_profile_black",
    )
    if b.brace is not None:
        # Diagonal braces from the column faces (+-y) down onto the crossbar.
        run, rise, prof = b.brace.run, b.brace.rise, b.brace.profile
        bl = math.hypot(run, rise)
        for side, sy in (("py", 1.0), ("ny", -1.0)):
            mid = s.column[1] / 2.0 + run / 2.0
            add(
                f"stand_brace_{side}",
                "box",
                (prof, prof, bl),
                (0.0, sy * mid, b.top_z + rise / 2.0),
                # box z along (0, -sy run, rise) / bl: up toward the column
                (math.atan2(sy * run, rise), 0.0, 0.0),
                material="cell_profile_blue",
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
    """All fixtures of a cell (stand, sawhorses) in ``world``."""
    return stand_parts(cell) + cage_support_parts(cell)


def _fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def add_cell_parts(
    urdf_xml: str,
    cell: CellConfig,
    link: str = STAND_LINK,
    groups: tuple[str, ...] = ("stand",),
) -> str:
    """Add the :func:`cell_parts` of ``groups`` to the URDF link ``link``.

    The stand gets visuals + collisions. The sawhorses (``"cage_support"``) are
    visuals only and are left out by default: their pose is an estimate, so
    they are not in robot_description (RViz, MoveIt); only the MuJoCo model and
    the Rerun twin add them, for the look.

    The link frame is the stand origin ``cell.stand_xyz`` in ``world`` (no
    rotation; see ``world-stand`` in ``cell.urdf.xacro``).
    """
    parts = [p for p in cell_parts(cell) if p.group in groups]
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
    T_link_world = np.linalg.inv(transform(cell.stand_xyz, (0.0, 0.0, 0.0)))
    for p in parts:
        T = T_link_world @ p.matrix()
        xyz, rpy = T[:3, 3], matrix_to_rpy(T[:3, :3])
        tags = ("visual",) if p.group == "cage_support" else ("visual", "collision")
        for tag in tags:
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
    "STAND_LINK",
    "Part",
    "add_cell_parts",
    "cage_support_parts",
    "cell_parts",
    "place_cage",
    "stand_parts",
]
