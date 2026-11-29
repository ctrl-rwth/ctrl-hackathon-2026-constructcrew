"""Full MuJoCo cell scene: robot + weld head + wrist camera + stand + lights + cage.

:func:`build_cell_scene` starts from :func:`ctrl_weld.sim.robot_mjcf.build_robot_spec`
and adds

- lights (key + fill + headlight ambient) and a visual floor plane at the stand
  origin (sim only: rendering; the URDF has no floor geometry),
- the wrist camera re-defined from the camera YAML intrinsics (``fx, fy, cx, cy``
  exactly, ROS pixel-centre convention), so the published ``camera_info`` K is
  exactly what the renderer produces,
- the cage as **static** geoms on a body ``cage`` at ``Cage.T_world_cage``
  (with a cell ``cage_support``: on the sawhorses, :func:`ctrl_weld.cell.place_cage`):
  bars as one capsule per polyline segment, tie wires as thin capsule chains
  (polyline decimated to ``tie_tolerance`` / ``tie_max_segment``), weld beads as
  ellipsoids.

Geom groups: 1 = robot / cell visual (no collision), 2 = cage (rendered and
colliding), 3 = robot / stand collision (hidden). Collision bits: robot and
stand geoms have ``contype = conaffinity = 1``; cage geoms ``contype = 2,
conaffinity = 1``, so robot-cage contacts are generated and cage-cage pairs are
not (``2 & 1 == 0``). Cage and stand are both static, which MuJoCo never collides.

``SimScene.geom_labels`` maps every geom id to a :class:`GeomLabel` (kind +
bar / crossing id) for contact reports and ground-truth segmentation.
Frames: everything in ``world`` (robot base mounting face, z up, see ADR-005), units m.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import mujoco
import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.model import Cage
from ctrl_weld.cell import place_cage
from ctrl_weld.description import CameraArg, CellArg, RobotArg, WeldHeadArg
from ctrl_weld.hardware import (
    CameraConfig,
    CellConfig,
    RobotConfig,
    load_camera_config,
    load_cell_config,
    load_robot_config,
)
from ctrl_weld.sim.robot_mjcf import (
    COLLISION_GROUP,
    VISUAL_GROUP,
    RobotModel,
    build_robot_spec,
)

CAGE_GROUP = 2
CAGE_BODY = "cage"
ROBOT_CONTYPE = 1
CAGE_CONTYPE = 2  # cage & cage -> no contact; cage & robot -> contact
CAGE_CONAFFINITY = 1

# Colours (rgba). Rusty rebar, darker annealed tie wire, weld bead.
BAR_RGBA = (0.46, 0.27, 0.16, 1.0)
TIE_RGBA = (0.22, 0.22, 0.23, 1.0)
BEAD_RGBA = (0.33, 0.30, 0.29, 1.0)

# Kinds in GeomLabel.kind
BAR = "bar"
TIE_WIRE = "tie_wire"
WELD_BEAD = "weld_bead"
STAND = "stand"  # stand + sawhorses (URDF link `stand`)
FLOOR = "floor"  # visual floor plane
ROBOT = "robot"  # robot links, weld head, camera (anything moving + the base)


@dataclass(frozen=True)
class GeomLabel:
    """What a MuJoCo geom represents (contact reports, segmentation)."""

    kind: str  # BAR | TIE_WIRE | WELD_BEAD | STAND | FLOOR | ROBOT
    element_id: int  # bar id (BAR), crossing id (TIE_WIRE, WELD_BEAD), else -1
    body: str  # MuJoCo body name
    geom: str  # MuJoCo geom name
    colliding: bool  # contype or conaffinity != 0

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "id": self.element_id,
            "body": self.body,
            "geom": self.geom,
        }


@dataclass
class SimScene:
    """Result of :func:`build_cell_scene`."""

    model: mujoco.MjModel
    spec: mujoco.MjSpec
    robot: RobotModel  # joint/actuator names and addresses (model is the bare robot)
    robot_cfg: RobotConfig
    camera_cfg: CameraConfig
    cell_cfg: CellConfig
    cage: Cage | None
    geom_labels: dict[int, GeomLabel] = field(default_factory=dict)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self.robot.joint_names

    def geoms_of(self, *kinds: str, colliding: bool | None = None) -> list[int]:
        """Geom ids of the given kinds (optionally only (non-)colliding ones)."""
        return [
            g
            for g, lab in self.geom_labels.items()
            if lab.kind in kinds and (colliding is None or lab.colliding == colliding)
        ]

    def label(self, geom_id: int) -> GeomLabel | None:
        return self.geom_labels.get(int(geom_id))

    def home_data(self) -> mujoco.MjData:
        """New ``MjData`` at the home keyframe, after ``mj_forward``."""
        data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(
            self.model, data, self.model.key(self.robot.home_key).id
        )
        mujoco.mj_forward(self.model, data)
        return data


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def quat_from_matrix(R: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(9))
    return q


def z_to_dir_quat(direction: NDArray[np.float64]) -> NDArray[np.float64]:
    """Quaternion (w, x, y, z) that rotates +z onto ``direction``."""
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    q = np.zeros(4)
    mujoco.mju_quatZ2Vec(q, d)
    return q


def decimate_polyline(
    points: NDArray[np.float64], tolerance: float, max_segment: float
) -> NDArray[np.float64]:
    """Greedy polyline simplification for capsule chains.

    Keeps the first and last point; each kept segment is at most
    ``max_segment`` long [m] and every dropped point lies within ``tolerance``
    [m] of its chord.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) <= 2:
        return pts.copy()
    keep = [0]
    i = 0
    n = len(pts)
    while i < n - 1:
        j = i + 1
        while j + 1 < n:
            cand = j + 1
            a, b = pts[i], pts[cand]
            chord = b - a
            length = float(np.linalg.norm(chord))
            if length > max_segment:
                break
            mid = pts[i + 1 : cand]
            if length < 1e-12:
                dev = np.linalg.norm(mid - a, axis=1)
            else:
                t = np.clip((mid - a) @ chord / length**2, 0.0, 1.0)
                dev = np.linalg.norm(mid - (a + t[:, None] * chord), axis=1)
            if dev.max() > tolerance:
                break
            j = cand
        keep.append(j)
        i = j
    return pts[keep]


def _add_capsule_chain(
    body: mujoco.MjsBody,
    points: NDArray[np.float64],
    radius: float,
    name: str,
    material: str,
) -> list[str]:
    names = []
    for k, (a, b) in enumerate(itertools.pairwise(points)):
        seg = b - a
        length = float(np.linalg.norm(seg))
        if length < 1e-7:
            continue
        geom = body.add_geom(
            name=f"{name}_{k}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[radius, length / 2.0, 0.0],
            pos=((a + b) / 2.0).tolist(),
            quat=z_to_dir_quat(seg).tolist(),
            material=material,
        )
        _cage_collision(geom)
        names.append(geom.name)
    return names


def _cage_collision(geom: mujoco.MjsGeom) -> None:
    geom.group = CAGE_GROUP
    geom.contype = CAGE_CONTYPE
    geom.conaffinity = CAGE_CONAFFINITY
    geom.condim = 3


# --------------------------------------------------------------------------- #
# Scene
# --------------------------------------------------------------------------- #
def _add_lights_and_materials(spec: mujoco.MjSpec, cell: CellConfig) -> None:
    head = spec.visual.headlight
    head.ambient = [0.25, 0.25, 0.25]  # ambient term
    head.diffuse = [0.25, 0.25, 0.25]  # light from the viewer (wrist camera)
    head.specular = [0.05, 0.05, 0.05]
    spec.visual.quality.shadowsize = 2048

    world = spec.worldbody
    cx, cy, floor_z = cell.stand_xyz
    # Key: high, in front and to the side of the robot, casts shadows.
    world.add_light(
        name="key_light",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[cx + 0.6, cy - 0.8, 2.0],
        dir=[-0.3, 0.4, -1.0],
        diffuse=[0.65, 0.63, 0.6],
        specular=[0.25, 0.25, 0.25],
        ambient=[0.0, 0.0, 0.0],
        castshadow=True,
    )
    # Fill: opposite side, softer, no shadows.
    world.add_light(
        name="fill_light",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[cx - 0.6, cy + 0.8, 1.5],
        dir=[0.4, -0.5, -1.0],
        diffuse=[0.3, 0.32, 0.35],
        specular=[0.0, 0.0, 0.0],
        ambient=[0.0, 0.0, 0.0],
        castshadow=False,
    )

    spec.add_texture(
        name="floor_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.58, 0.32, 0.23],  # terracotta tiles (lab photo)
        rgb2=[0.52, 0.28, 0.20],
        width=512,
        height=512,
    )
    floor_mat = spec.add_material(name="floor_mat", texrepeat=[8, 8], reflectance=0.05)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    spec.add_material(name="bar_mat", rgba=list(BAR_RGBA), specular=0.15, shininess=0.1)
    spec.add_material(name="tie_mat", rgba=list(TIE_RGBA), specular=0.5, shininess=0.5)
    spec.add_material(
        name="bead_mat", rgba=list(BEAD_RGBA), specular=0.4, shininess=0.4
    )

    # Visual-only floor plane at the stand origin (no collision; the URDF has no
    # floor geometry). Stand and sawhorses keep their URDF colours (ctrl_weld.cell).
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3.0, 3.0, 0.05],
        pos=[cx, cy, floor_z],
        material="floor_mat",
        contype=0,
        conaffinity=0,
        group=VISUAL_GROUP,
    )


def _set_wrist_camera_intrinsics(
    spec: mujoco.MjSpec, rm: RobotModel, cam: CameraConfig
) -> None:
    """Render with the exact config K (ROS convention: pixel centres at integers).

    MuJoCo maps a camera point to continuous image coordinates
    ``u_c = fx x / z + W/2 - p_x`` (``p`` = principal offset, sensor units = px);
    the ROS pixel index is ``u = u_c - 0.5``, hence ``p_x = W/2 - 0.5 - cx``.
    """
    c = cam.color
    mj_cam = None
    for candidate in spec.cameras:
        if candidate.name == rm.camera_name:
            mj_cam = candidate
    if mj_cam is None:
        raise ValueError(f"no MuJoCo camera {rm.camera_name!r}")
    mj_cam.sensor_size = [float(c.width), float(c.height)]
    mj_cam.focal_length = [c.fx, c.fy]
    mj_cam.principal_length = [c.width / 2.0 - 0.5 - c.cx, c.height / 2.0 - 0.5 - c.cy]
    mj_cam.resolution = [c.width, c.height]


def _add_cage(
    spec: mujoco.MjSpec,
    cage: Cage,
    tie_tolerance: float,
    tie_max_segment: float,
) -> dict[str, tuple[str, int]]:
    """Add the cage body and geoms; return geom name -> (kind, element id)."""
    T = np.asarray(cage.T_world_cage, dtype=np.float64)
    body = spec.worldbody.add_body(
        name=CAGE_BODY, pos=T[:3, 3].tolist(), quat=quat_from_matrix(T[:3, :3]).tolist()
    )
    labels: dict[str, tuple[str, int]] = {}
    for bar in cage.bars:
        for name in _add_capsule_chain(
            body, bar.points, bar.radius, f"bar_{bar.id}", "bar_mat"
        ):
            labels[name] = (BAR, bar.id)
    for tie in cage.tie_wires:
        pts = decimate_polyline(tie.points, tie_tolerance, tie_max_segment)
        for name in _add_capsule_chain(
            body, pts, tie.radius, f"tie_{tie.crossing_id}", "tie_mat"
        ):
            labels[name] = (TIE_WIRE, tie.crossing_id)
    for bead in cage.weld_beads:
        axes = np.array(bead.axes, dtype=np.float64)
        if np.linalg.det(axes) < 0:  # keep a proper rotation (ellipsoid is symmetric)
            axes[:, 2] *= -1.0
        geom = body.add_geom(
            name=f"bead_{bead.crossing_id}",
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            size=bead.radii.tolist(),
            pos=bead.center.tolist(),
            quat=quat_from_matrix(axes).tolist(),
            material="bead_mat",
        )
        _cage_collision(geom)
        labels[geom.name] = (WELD_BEAD, bead.crossing_id)
    return labels


def build_cell_scene(
    robot: RobotArg = "gofa_crb15000_12_127",
    camera: CameraArg = "d405",
    weld_head: WeldHeadArg = "dummy_torch",
    cell: CellArg = "default",
    cage: Cage | None = None,
    *,
    place: bool = True,
    tie_tolerance: float = 0.0003,
    tie_max_segment: float = 0.003,
    znear: float = 0.01,
    zfar: float = 10.0,
    no_cage_contact_bodies: tuple[str, ...] = (),
) -> SimScene:
    """Build the full cell scene.

    With ``place`` (default) a cell with a ``cage_support`` puts the cage on
    its sawhorses (:func:`ctrl_weld.cell.place_cage`); ``place=False`` keeps
    ``cage.T_world_cage`` (an as-built ground truth already placed and moved).
    ``tie_tolerance`` / ``tie_max_segment`` [m] control the tie-wire capsule
    decimation. ``znear`` / ``zfar`` [m] are the render clip planes (must be
    below the camera's min range / above its max range).
    """
    robot_cfg = robot if isinstance(robot, RobotConfig) else load_robot_config(robot)
    cam_cfg = camera if isinstance(camera, CameraConfig) else load_camera_config(camera)
    cell_cfg = cell if isinstance(cell, CellConfig) else load_cell_config(cell)
    if place:
        cage = place_cage(cage, cell_cfg)
    rm = build_robot_spec(robot_cfg, cam_cfg, weld_head, cell_cfg)
    spec = rm.spec

    _add_lights_and_materials(spec, cell_cfg)
    _set_wrist_camera_intrinsics(spec, rm, cam_cfg)
    cage_labels = _add_cage(spec, cage, tie_tolerance, tie_max_segment) if cage else {}
    model = spec.compile()
    # Bodies (e.g. the weld nozzle, which touches the crossing it welds) that
    # do not collide with the cage: contype 0 -> no contact with cage geoms
    # (contype 2, conaffinity 1); still with the stand and the robot.
    for g in range(model.ngeom):
        body = model.body(int(model.geom_bodyid[g])).name
        if body in no_cage_contact_bodies and model.geom_contype[g]:
            model.geom_contype[g] = 0

    # Metric clip planes (MuJoCo stores them relative to the model extent).
    extent = float(model.stat.extent)
    model.vis.map.znear = znear / extent
    model.vis.map.zfar = zfar / extent

    labels: dict[int, GeomLabel] = {}
    for g in range(model.ngeom):
        name = model.geom(g).name
        body_id = int(model.geom_bodyid[g])
        body = model.body(body_id).name
        colliding = bool(model.geom_contype[g] or model.geom_conaffinity[g])
        if name in cage_labels:
            kind, element = cage_labels[name]
        elif name == "floor":
            kind, element = FLOOR, -1
        elif body == "stand":
            kind, element = STAND, -1
        elif body == "world":
            kind, element = FLOOR, -1
        else:
            kind, element = ROBOT, -1
        labels[g] = GeomLabel(kind, element, body, name, colliding)

    return SimScene(
        model=model,
        spec=spec,
        robot=rm,
        robot_cfg=robot_cfg,
        camera_cfg=cam_cfg,
        cell_cfg=cell_cfg,
        cage=cage,
        geom_labels=labels,
    )


def load_cage(cage: str | None, seed: int = 0) -> Cage | None:
    """``"none"``/``""``/None -> no cage; ``*.json`` -> load; else generator config."""
    if cage is None or cage.strip().lower() in {"", "none"}:
        return None
    from pathlib import Path

    if cage.endswith(".json"):
        path = Path(cage)
        if not path.exists():
            raise FileNotFoundError(f"cage JSON {cage!r} not found")
        return Cage.load(path)
    from ctrl_weld.cage.generator import generate_from_config

    return generate_from_config(cage, seed)


def scene_summary(scene: SimScene) -> dict[str, int | float]:
    """Counts for logs: geoms per kind."""
    out: dict[str, int | float] = {"ngeom": scene.model.ngeom}
    for kind in (BAR, TIE_WIRE, WELD_BEAD, ROBOT, STAND):
        out[kind] = len(scene.geoms_of(kind))
    out["timestep"] = float(scene.model.opt.timestep)
    return out


__all__ = [
    "BAR",
    "CAGE_BODY",
    "CAGE_CONAFFINITY",
    "CAGE_CONTYPE",
    "CAGE_GROUP",
    "COLLISION_GROUP",
    "FLOOR",
    "ROBOT",
    "ROBOT_CONTYPE",
    "STAND",
    "TIE_WIRE",
    "VISUAL_GROUP",
    "WELD_BEAD",
    "GeomLabel",
    "SimScene",
    "build_cell_scene",
    "decimate_polyline",
    "load_cage",
    "quat_from_matrix",
    "scene_summary",
    "z_to_dir_quat",
]
