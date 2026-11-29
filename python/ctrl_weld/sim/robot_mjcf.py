"""Cell URDF -> MuJoCo: robot, weld head, wrist camera and stand as an ``MjSpec``.

Steps (see ADR-005):

1. Build the cell URDF (:func:`ctrl_weld.description.build_cell_urdf`) or take one.
2. Resolve ``package://`` mesh URIs to absolute paths.
3. Inject ``<mujoco><compiler .../></mujoco>``: keep visual geoms, do not fuse
   static bodies (tool / camera frames survive as bodies), keep mesh paths.
4. ``MjSpec.from_string`` then add, from the robot/camera YAML:
   joint damping + armature, gravity compensation, one position servo per arm
   joint (``kp``/``kv``), sites ``weld_tcp`` and ``camera_color_optical_frame``,
   the MuJoCo camera ``wrist_camera`` and a ``home`` keyframe.

Geom groups: visual geoms are group 1 (non-colliding, rendered), collision geoms
are moved to group 3 (colliding, hidden in default renders). The MuJoCo camera
looks along its -z with +y up, i.e. it is the optical frame rotated 180 deg about x.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from ctrl_weld.description import (
    CameraArg,
    CellArg,
    RobotArg,
    WeldHeadArg,
    package_share_dir,
)
from ctrl_weld.hardware import (
    CameraConfig,
    RobotConfig,
    load_camera_config,
    load_robot_config,
)

TCP_SITE = "weld_tcp"
OPTICAL_FRAME = "camera_color_optical_frame"
CAMERA_NAME = "wrist_camera"
HOME_KEY = "home"
VISUAL_GROUP = 1
COLLISION_GROUP = 3
# Optical frame (z fwd, y down) -> MuJoCo camera (-z fwd, y up): 180 deg about x.
OPTICAL_TO_MJ_CAMERA_QUAT = (0.0, 1.0, 0.0, 0.0)  # w, x, y, z

_PACKAGE_URI = re.compile(r"^package://([^/]+)/(.*)$")

COMPILER_ATTRS = {
    "discardvisual": "false",  # keep visual meshes for rendering
    "fusestatic": "false",  # keep flange/tool0/weld_tcp/camera frames as bodies
    "strippath": "false",  # keep the absolute mesh paths we resolved
    "balanceinertia": "true",  # tolerate rounded inertia estimates
    # Mass only from URDF <inertial>: the massless tool / camera / stand links
    # must not get a density-based mass from their geoms (tooldata load only).
    "inertiafromgeom": "false",
    "angle": "radian",
}


@dataclass
class RobotModel:
    """Result of :func:`build_robot_spec`."""

    spec: mujoco.MjSpec
    model: mujoco.MjModel
    urdf: str  # cell URDF that was converted (package:// URIs, before resolution)
    joint_names: tuple[str, ...]  # arm joints in controller order
    actuator_names: dict[str, str]  # joint name -> actuator name
    qpos_adr: dict[str, int] = field(default_factory=dict)  # joint name -> qpos index
    dof_adr: dict[str, int] = field(default_factory=dict)  # joint name -> qvel index
    tcp_site: str = TCP_SITE
    optical_site: str = OPTICAL_FRAME
    camera_name: str = CAMERA_NAME
    home_key: str = HOME_KEY

    def set_joint_positions(
        self, data: mujoco.MjData, positions: dict[str, float]
    ) -> None:
        """Write joint positions [rad] into ``data.qpos`` (and the servo targets)."""
        for name, value in positions.items():
            data.qpos[self.qpos_adr[name]] = value
            data.ctrl[self.model.actuator(self.actuator_names[name]).id] = value


def resolve_package_uris(urdf_xml: str) -> str:
    """Replace ``package://pkg/path`` (and ``file://``) mesh URIs by absolute paths."""
    root = ET.fromstring(urdf_xml)
    for mesh in root.iter("mesh"):
        uri = mesh.get("filename", "")
        match = _PACKAGE_URI.match(uri)
        if match:
            path = package_share_dir(match.group(1)) / match.group(2)
        elif uri.startswith("file://"):
            path = Path(uri[len("file://") :])
        else:
            path = Path(uri)
        if not path.is_absolute() or not path.exists():
            raise FileNotFoundError(f"mesh {uri!r} -> {path} not found")
        mesh.set("filename", str(path))
    return ET.tostring(root, encoding="unicode")


def inject_mujoco_compiler(urdf_xml: str, **overrides: str) -> str:
    """Add (or replace) the ``<mujoco><compiler/></mujoco>`` URDF extension."""
    root = ET.fromstring(urdf_xml)
    for old in root.findall("mujoco"):
        root.remove(old)
    ext = ET.SubElement(root, "mujoco")
    ET.SubElement(ext, "compiler", {**COMPILER_ATTRS, **overrides})
    return ET.tostring(root, encoding="unicode")


def _movable_bodies(spec: mujoco.MjSpec) -> set[str]:
    """Bodies that have a joint themselves or below an ancestor with one."""
    out: set[str] = set()

    def visit(body: mujoco.MjsBody, moving: bool) -> None:
        moving = moving or len(body.joints) > 0
        if moving:
            out.add(body.name)
        for child in body.bodies:
            visit(child, moving)

    for child in spec.worldbody.bodies:
        visit(child, False)
    return out


def build_robot_spec(
    robot: RobotArg = "gofa_crb15000_12_127",
    camera: CameraArg = "d405",
    weld_head: WeldHeadArg = "dummy_torch",
    cell: CellArg = "default",
    urdf: str | None = None,
) -> RobotModel:
    """Convert the cell to MuJoCo and add servos, sites, camera and keyframe.

    ``urdf`` overrides the generated cell URDF (it must contain the robot
    joints, ``weld_tcp`` and ``camera_color_optical_frame``).
    """
    robot_cfg: RobotConfig = (
        robot if isinstance(robot, RobotConfig) else load_robot_config(robot)
    )
    cam_cfg: CameraConfig = (
        camera if isinstance(camera, CameraConfig) else load_camera_config(camera)
    )
    if urdf is None:
        from ctrl_weld.description import build_cell_urdf

        urdf = build_cell_urdf(robot_cfg, cam_cfg, weld_head, cell, sawhorses=True)

    xml = inject_mujoco_compiler(resolve_package_uris(urdf))
    spec = mujoco.MjSpec.from_string(xml)
    sim = robot_cfg.sim

    spec.option.timestep = sim.timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = max(640, cam_cfg.color.width)
    spec.visual.global_.offheight = max(480, cam_cfg.color.height)

    # Geom groups + names (the URDF importer leaves geoms unnamed).
    counters: dict[str, int] = {}
    for geom in spec.geoms:
        body = geom.parent.name
        colliding = geom.contype != 0 or geom.conaffinity != 0
        kind = "collision" if colliding else "visual"
        idx = counters.get(f"{body}/{kind}", 0)
        counters[f"{body}/{kind}"] = idx + 1
        if not geom.name:
            geom.name = f"{body}_{kind}_{idx}"
        geom.group = COLLISION_GROUP if colliding else VISUAL_GROUP

    # Joints: damping, armature; servos.
    joints = {j.name: j for j in spec.joints}
    missing = [j for j in robot_cfg.joint_names if j not in joints]
    if missing:
        raise ValueError(f"robot joints {missing} not in the MuJoCo model")
    actuator_names: dict[str, str] = {}
    for name in robot_cfg.joint_names:
        joint = joints[name]
        joint.damping = [sim.damping[name], 0.0, 0.0]  # MuJoCo 4: [linear, poly coeffs]
        joint.armature = sim.armature[name]
        act = spec.add_actuator(name=f"{name}_servo", target=name)
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.set_to_position(kp=sim.kp[name], kv=sim.kv[name])
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.ctrlrange = joint.range
        actuator_names[name] = act.name

    if sim.gravity_compensation:
        for name in _movable_bodies(spec):
            spec.body(name).gravcomp = 1.0

    # Sites and the wrist camera.
    for body_name in (TCP_SITE, OPTICAL_FRAME):
        if spec.body(body_name) is None:
            raise ValueError(f"URDF has no link {body_name!r}")
    spec.body(TCP_SITE).add_site(
        name=TCP_SITE, size=[0.003, 0.003, 0.003], rgba=[1, 0, 0, 1]
    )
    optical = spec.body(OPTICAL_FRAME)
    optical.add_site(name=OPTICAL_FRAME, size=[0.003, 0.003, 0.003], rgba=[0, 0, 1, 1])
    cam = optical.add_camera(name=CAMERA_NAME)
    cam.quat = list(OPTICAL_TO_MJ_CAMERA_QUAT)
    cam.fovy = cam_cfg.fovy_deg  # deg (compiler angle only affects joints/euler)
    cam.resolution = [cam_cfg.color.width, cam_cfg.color.height]

    model = spec.compile()
    qpos_adr = {j: int(model.joint(j).qposadr[0]) for j in robot_cfg.joint_names}
    dof_adr = {j: int(model.joint(j).dofadr[0]) for j in robot_cfg.joint_names}

    # Home keyframe (qpos + servo targets).
    qpos = np.array(model.qpos0)
    ctrl = np.zeros(model.nu)
    for name in robot_cfg.joint_names:
        qpos[qpos_adr[name]] = robot_cfg.home[name]
        ctrl[model.actuator(actuator_names[name]).id] = robot_cfg.home[name]
    spec.add_key(name=HOME_KEY, qpos=qpos.tolist(), ctrl=ctrl.tolist())
    model = spec.compile()

    return RobotModel(
        spec=spec,
        model=model,
        urdf=urdf,
        joint_names=robot_cfg.joint_names,
        actuator_names=actuator_names,
        qpos_adr=qpos_adr,
        dof_adr=dof_adr,
    )


def site_pose(model: mujoco.MjModel, data: mujoco.MjData, site: str) -> np.ndarray:
    """World pose (4x4) of a site after ``mj_kinematics`` / ``mj_forward``."""
    sid = model.site(site).id
    out = np.eye(4)
    out[:3, :3] = data.site_xmat[sid].reshape(3, 3)
    out[:3, 3] = data.site_xpos[sid]
    return out


__all__ = [
    "CAMERA_NAME",
    "COLLISION_GROUP",
    "HOME_KEY",
    "OPTICAL_FRAME",
    "OPTICAL_TO_MJ_CAMERA_QUAT",
    "TCP_SITE",
    "VISUAL_GROUP",
    "RobotModel",
    "build_robot_spec",
    "inject_mujoco_compiler",
    "resolve_package_uris",
    "site_pose",
]
