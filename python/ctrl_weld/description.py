"""Cell URDF generation: hardware YAML -> xacro args -> URDF (+ inertials).

``build_cell_urdf()`` runs ``ctrl_weld_description/urdf/cell.urdf.xacro`` with
args derived from the robot, camera, weld-head and cell configs, then adds the
stand and sawhorse geometry (:mod:`ctrl_weld.cell`), the robot link inertial
estimates from the robot YAML (the ABB description has none; MuJoCo needs them)
and the weld-head payload: the tooldata ``load`` (whole head incl. camera) as
the one inertial of ``weld_adapter`` (frame = tool0); the other tool links are
massless.

CLI::

    python -m ctrl_weld.description --out data/urdf/cell.urdf \
        --robot gofa_crb15000_12_127 --camera d405 --weld-head dummy_torch

Needs ``xacro`` (Python module or CLI) and the robot description package on
the ament index, i.e. run it inside the Docker image.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path

from ctrl_weld.config import REPO_ROOT
from ctrl_weld.hardware import (
    CameraConfig,
    CellConfig,
    Inertial,
    RobotConfig,
    WeldHeadConfig,
    load_camera_config,
    load_cell_config,
    load_robot_config,
    load_weld_head_config,
)
from ctrl_weld.urdf import UrdfModel

PAYLOAD_LINK = "weld_adapter"  # carries the tooldata load; its frame is tool0

PACKAGE = "ctrl_weld_description"
SOURCE_URDF_DIR = REPO_ROOT / "ros2_ws" / "src" / PACKAGE / "urdf"
CELL_XACRO = "cell.urdf.xacro"

RobotArg = str | Path | RobotConfig
CameraArg = str | Path | CameraConfig
WeldHeadArg = str | Path | WeldHeadConfig
CellArg = str | Path | CellConfig


FALLBACK_PREFIXES = (Path("/opt/abb_ws/install"), Path("/opt/ros/jazzy"))


def package_share_dir(package: str) -> Path:
    """Share directory of an ament package.

    Uses ``ament_index_python`` when importable, else searches
    ``AMENT_PREFIX_PATH`` (merged or isolated install layouts) and finally the
    image's ``/opt/abb_ws`` underlay.
    """
    try:
        from ament_index_python.packages import (
            PackageNotFoundError,
            get_package_share_directory,
        )
    except ImportError:
        pass
    else:
        try:
            return Path(get_package_share_directory(package))
        except PackageNotFoundError:
            pass
    prefixes = [
        Path(p) for p in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep) if p
    ]
    for prefix in [*prefixes, *FALLBACK_PREFIXES]:
        for candidate in (
            prefix / "share" / package,
            prefix / package / "share" / package,
        ):
            if (candidate / "package.xml").exists():
                return candidate
    raise FileNotFoundError(
        f"ament package {package!r} not found (AMENT_PREFIX_PATH, /opt/abb_ws)"
    )


def _num(value: float) -> str:
    return repr(float(value))


def _vec(values: Sequence[float]) -> str:
    return " ".join(_num(v) for v in values)


def _robot(robot: RobotArg) -> RobotConfig:
    return robot if isinstance(robot, RobotConfig) else load_robot_config(robot)


def _camera(camera: CameraArg) -> CameraConfig:
    return camera if isinstance(camera, CameraConfig) else load_camera_config(camera)


def _weld_head(weld_head: WeldHeadArg) -> WeldHeadConfig:
    if isinstance(weld_head, WeldHeadConfig):
        return weld_head
    return load_weld_head_config(weld_head)


def _cell(cell: CellArg) -> CellConfig:
    return cell if isinstance(cell, CellConfig) else load_cell_config(cell)


def cell_xacro_args(
    robot: RobotArg = "gofa_crb15000_12_127",
    camera: CameraArg = "d405",
    weld_head: WeldHeadArg = "dummy_torch",
    cell: CellArg = "default",
) -> dict[str, str]:
    """Xacro args for ``cell.urdf.xacro`` (all strings; m, rad, kg)."""
    r, c, w, e = _robot(robot), _camera(camera), _weld_head(weld_head), _cell(cell)
    return {
        # Robot
        "robot_package": r.description_package,
        "robot_xacro": str(package_share_dir(r.description_package) / r.xacro_file),
        "robot_macro": r.macro,
        "robot_prefix": r.prefix,
        "robot_base": r.base_frame,
        "tool_mount": r.tool_mount_frame,
        "robot_xyz": _vec(r.mount.xyz),
        "robot_rpy": _vec(r.mount.rpy),
        # Stand
        "stand_height": _num(e.stand.height),
        # Weld head
        "wh_adapter_diameter": _num(w.adapter.diameter),
        "wh_adapter_thickness": _num(w.adapter.thickness),
        "wh_adapter_ring_diameter": _num(w.adapter.ring_diameter),
        "wh_adapter_ring_thickness": _num(w.adapter.ring_thickness),
        "wh_body_diameter": _num(w.body.diameter),
        "wh_body_length": _num(w.body.length),
        "wh_body_xy": _vec(w.body_xy),
        "wh_body_rear_diameter": _num(w.body.rear_diameter),
        "wh_body_connector_length": _num(w.body.connector_length),
        "wh_body_front_diameter": _num(w.body.front_diameter),
        "wh_body_front_length": _num(w.body.front_length),
        "wh_neck_rpy": _vec(w.neck_rpy),
        "wh_neck_angle": _num(w.neck_angle),
        "wh_neck_lead_length": _num(w.neck.lead_length),
        "wh_neck_bend_radius": _num(w.neck.bend_radius),
        "wh_neck_bend_segments": str(w.neck.bend_segments),
        "wh_neck_length": _num(w.neck.straight_length),
        "wh_neck_diameter": _num(w.neck.diameter),
        "wh_nozzle_length": _num(w.nozzle.length),
        "wh_nozzle_diameter": _num(w.nozzle.diameter),
        "wh_wire_stickout": _num(w.wire_stickout),
        "wh_tcp_rpy": _vec(w.tcp_rpy),
        "wh_cable_box_size": _vec(w.cable_box.size),
        "wh_cable_box_xyz": _vec(w.cable_box.xyz),
        "wh_tb_base_size": _vec(w.torch_bracket.base.size),
        "wh_tb_base_xyz": _vec(w.torch_bracket.base.xyz),
        "wh_tb_arm_size": _vec(w.torch_bracket.arm.size),
        "wh_tb_arm_xyz": _vec(w.torch_bracket.arm.xyz),
        "wh_tb_clamp_size": _vec(w.torch_bracket.clamp.size),
        "wh_tb_clamp_xyz": _vec(w.torch_bracket.clamp.xyz),
        "wh_bracket_size": _vec(w.camera_bracket.size),
        "wh_bracket_xyz": _vec(w.camera_bracket.xyz),
        "wh_margin": _num(w.collision_margin),
        "wh_nozzle_tip_margin": _num(w.nozzle_tip_margin),
        # Camera
        "cam_parent": c.mount_parent,
        "cam_xyz": _vec(c.mount.xyz),
        "cam_rpy": _vec(c.mount.rpy),
        "cam_body_sx": _num(c.body_size[0]),
        "cam_body_sy": _num(c.body_size[1]),
        "cam_body_sz": _num(c.body_size[2]),
        "cam_body_center": _vec(c.body_center),
        "cam_color_xyz": _vec(c.color_offset),
        "cam_margin": _num(w.collision_margin),
    }


def cell_xacro_path() -> Path:
    """``cell.urdf.xacro`` from this checkout, else from the installed package."""
    source = SOURCE_URDF_DIR / CELL_XACRO
    if source.exists():
        return source
    try:
        from ament_index_python.packages import get_package_share_directory
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise FileNotFoundError(
            f"{source} not found and ament_index_python missing"
        ) from exc
    return Path(get_package_share_directory(PACKAGE)) / "urdf" / CELL_XACRO


def xacro_available() -> bool:
    try:
        import xacro  # noqa: F401
    except ImportError:
        return shutil.which("xacro") is not None
    return True


def run_xacro(path: str | Path, args: Mapping[str, str] | None = None) -> str:
    """Process a xacro file with ``name:=value`` args and return the URDF XML."""
    args = dict(args or {})
    try:
        import xacro
    except ImportError:
        exe = shutil.which("xacro")
        if exe is None:
            raise RuntimeError(
                "xacro is not available (run inside the Docker image)"
            ) from None
        cmd = [exe, str(path), *(f"{k}:={v}" for k, v in args.items())]
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    doc = xacro.process_file(str(path), mappings=args)
    return doc.toprettyxml(indent="  ")


def add_inertials(urdf_xml: str, inertials: Mapping[str, Inertial]) -> str:
    """Insert ``<inertial>`` into the named links (which must have none yet)."""
    root = ET.fromstring(urdf_xml)
    links = {link.get("name"): link for link in root.findall("link")}
    for name, inertial in inertials.items():
        link = links.get(name)
        if link is None:
            raise KeyError(
                f"inertial for unknown link {name!r}; links: {sorted(links)}"
            )
        if link.find("inertial") is not None:
            raise ValueError(f"link {name!r} already has an <inertial>")
        elem = ET.Element("inertial")
        ET.SubElement(elem, "origin", xyz=_vec(inertial.com), rpy="0 0 0")
        ET.SubElement(elem, "mass", value=_num(inertial.mass))
        ixx, iyy, izz, ixy, ixz, iyz = inertial.inertia
        ET.SubElement(
            elem,
            "inertia",
            ixx=_num(ixx),
            ixy=_num(ixy),
            ixz=_num(ixz),
            iyy=_num(iyy),
            iyz=_num(iyz),
            izz=_num(izz),
        )
        link.insert(0, elem)
    ET.indent(root, space="  ")
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def _fixed_to_mass(model: UrdfModel, name: str) -> bool:
    """``name`` or an ancestor reached through fixed joints only has an inertial."""
    link = name
    while True:
        if model.links[link].find("inertial") is not None:
            return True
        joint = model.parent_joint.get(link)
        if joint is None or joint.movable:
            return False
        link = joint.parent


def missing_inertials(urdf_xml: str) -> list[str]:
    """Links that move with a joint and have geometry but no mass: no
    ``<inertial>`` on the link nor on an ancestor it is fixed to (massless tool
    parts hang rigidly off ``weld_adapter`` / the last arm link)."""
    model = UrdfModel(urdf_xml)
    out = []
    for name, link in model.links.items():
        has_geometry = (
            link.find("collision") is not None or link.find("visual") is not None
        )
        if (
            has_geometry
            and model.has_movable_ancestor(name)
            and not _fixed_to_mass(model, name)
        ):
            out.append(name)
    return sorted(out)


def build_cell_urdf(
    robot: RobotArg = "gofa_crb15000_12_127",
    camera: CameraArg = "d405",
    weld_head: WeldHeadArg = "dummy_torch",
    cell: CellArg = "default",
    sawhorses: bool = False,
) -> str:
    """Full cell URDF (world, stand, robot, weld head, camera).

    ``sawhorses`` adds the cage sawhorses as visuals only (MuJoCo, twin);
    robot_description, RViz and MoveIt leave them out.

    ``cell.urdf.xacro`` gives the frames (``stand`` on the floor under the
    robot base); the stand geometry and the cage sawhorses
    (:mod:`ctrl_weld.cell`) are added to the link ``stand``. Robot link
    inertials come from the robot config; the weld head's tooldata ``load`` is
    the one inertial of ``weld_adapter`` (frame = ``tool0``).

    Mesh URIs stay ``package://`` (RViz, robot_state_publisher); see
    :mod:`ctrl_weld.sim.robot_mjcf` for the MuJoCo conversion.
    """
    from ctrl_weld.cell import add_cell_parts

    robot_cfg, head_cfg, cell_cfg = _robot(robot), _weld_head(weld_head), _cell(cell)
    urdf = run_xacro(
        cell_xacro_path(), cell_xacro_args(robot_cfg, camera, head_cfg, cell_cfg)
    )
    groups = ("stand", "cage_support") if sawhorses else ("stand",)
    urdf = add_cell_parts(urdf, cell_cfg, groups=groups)
    urdf = add_inertials(urdf, {**robot_cfg.sim.inertials, PAYLOAD_LINK: head_cfg.load})
    model = UrdfModel(urdf)
    missing_joints = [j for j in robot_cfg.joint_names if j not in model.joints]
    if missing_joints:
        raise ValueError(
            f"robot config {robot_cfg.name!r}: joints {missing_joints} not in URDF"
        )
    missing = missing_inertials(urdf)
    if missing:
        raise ValueError(f"links without <inertial>: {missing}")
    return urdf


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ctrl_weld.description", description=__doc__
    )
    parser.add_argument(
        "--robot", default="gofa_crb15000_12_127", help="configs/robot name or path"
    )
    parser.add_argument("--camera", default="d405", help="configs/camera name or path")
    parser.add_argument(
        "--weld-head", default="dummy_torch", help="configs/weld_head name or path"
    )
    parser.add_argument("--cell", default="default", help="configs/cell name or path")
    parser.add_argument("--out", type=Path, help="output URDF path (default: stdout)")
    parser.add_argument(
        "--print-args",
        action="store_true",
        help="print the xacro args instead of the URDF",
    )
    ns = parser.parse_args(argv)
    if ns.print_args:
        args = cell_xacro_args(ns.robot, ns.camera, ns.weld_head, ns.cell)
        print("\n".join(f"{k}:={v}" for k, v in args.items()))
        return 0
    urdf = build_cell_urdf(ns.robot, ns.camera, ns.weld_head, ns.cell)
    if ns.out is None:
        sys.stdout.write(urdf)
    else:
        ns.out.parent.mkdir(parents=True, exist_ok=True)
        ns.out.write_text(urdf)
        print(f"wrote {ns.out} ({len(UrdfModel(urdf).links)} links)", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "PAYLOAD_LINK",
    "add_inertials",
    "build_cell_urdf",
    "cell_xacro_args",
    "cell_xacro_path",
    "main",
    "missing_inertials",
    "package_share_dir",
    "run_xacro",
    "xacro_available",
]
