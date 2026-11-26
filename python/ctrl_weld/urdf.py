"""URDF parser, kinematic tree and forward kinematics (no ROS imports).

The single URDF module of the repo (numpy + stdlib only), used by the cell
description checks, the sim (velocity limits, MJCF tests) and the Rerun twin
(ADR-002: Rerun 0.22 has no URDF loader).

Supported:

- links with visual geometry: ``mesh`` (with ``scale``), ``box``, ``cylinder``,
  ``sphere``; ``origin`` xyz/rpy; material colour (inline or named top-level).
  The raw ``<link>`` element stays available as ``Link.element``.
- joints: ``revolute``, ``continuous``, ``prismatic``, ``fixed``; ``origin``,
  ``axis``, ``limit`` (lower, upper, velocity); simple ``mimic``
  (multiplier/offset). ``floating`` and ``planar`` joints are treated as fixed.
- ``package://`` and ``file://`` URIs (:func:`resolve_uri`) and xacro expansion.

Units: metres, radians. Poses are 4x4 homogeneous matrices. Two FK entry
points: :meth:`UrdfModel.fk` (one link, optional base frame) and
:meth:`UrdfModel.fk_all` (``T_root_link`` of every link, used by the twin).
This replaces the former ``ctrl_weld.viz.urdf`` (no shim kept: no outside users).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Mat4 = NDArray[np.float64]

MOVABLE_TYPES = ("revolute", "continuous", "prismatic")
FIXED_LIKE_TYPES = ("fixed", "floating", "planar")


# --------------------------------------------------------------------------- math


def rpy_to_matrix(rpy: Iterable[float]) -> NDArray[np.float64]:
    """URDF roll-pitch-yaw (fixed axes X, Y, Z) to a 3x3 rotation: Rz @ Ry @ Rx."""
    r, p, y = (float(v) for v in rpy)
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def matrix_to_rpy(rot: NDArray[np.float64]) -> tuple[float, float, float]:
    """Inverse of :func:`rpy_to_matrix` (pitch in [-pi/2, pi/2])."""
    rot = np.asarray(rot, dtype=float)
    pitch = float(np.arcsin(np.clip(-rot[2, 0], -1.0, 1.0)))
    if abs(np.cos(pitch)) > 1e-9:
        roll = float(np.arctan2(rot[2, 1], rot[2, 2]))
        yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    else:  # gimbal lock: put everything into yaw
        roll = 0.0
        yaw = float(np.arctan2(-rot[0, 1], rot[1, 1]))
    return roll, pitch, yaw


def make_transform(
    xyz: Iterable[float] = (0.0, 0.0, 0.0), rpy: Iterable[float] = (0.0, 0.0, 0.0)
) -> Mat4:
    """4x4 homogeneous transform from a URDF ``origin`` (xyz [m], rpy [rad])."""
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(rpy)
    T[:3, 3] = np.asarray(list(xyz), dtype=np.float64)
    return T


transform = make_transform  # name used by ctrl_weld.hardware / description


def axis_angle_matrix(axis: NDArray[np.float64], angle: float) -> NDArray[np.float64]:
    """3x3 rotation about ``axis`` (normalised here) by ``angle`` [rad] (Rodrigues)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    k = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


# ---------------------------------------------------------------------- data model


@dataclass
class Geometry:
    """One URDF visual geometry. Sizes in metres, in the visual frame."""

    kind: str  # "mesh" | "box" | "cylinder" | "sphere"
    filename: str | None = None  # mesh URI as written in the URDF
    scale: NDArray[np.float64] = field(default_factory=lambda: np.ones(3))  # mesh
    size: NDArray[np.float64] | None = None  # box full extents (x, y, z)
    radius: float = 0.0  # cylinder, sphere
    length: float = 0.0  # cylinder, along the visual z axis, centred


@dataclass
class Visual:
    geometry: Geometry
    origin: Mat4 = field(default_factory=lambda: np.eye(4))  # T_link_visual
    color: tuple[float, float, float, float] | None = None  # RGBA in [0, 1]
    name: str | None = None


@dataclass
class Link:
    name: str
    visuals: list[Visual] = field(default_factory=list)
    element: ET.Element | None = None  # raw <link> (inertial, collision, ...)

    def find(self, path: str) -> ET.Element | None:
        """``ElementTree.find`` on the raw ``<link>`` element."""
        return None if self.element is None else self.element.find(path)


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: Mat4 = field(default_factory=lambda: np.eye(4))  # T_parent_jointframe
    axis: NDArray[np.float64] = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    lower: float | None = None  # [rad] or [m]
    upper: float | None = None
    velocity: float | None = None  # [rad/s] or [m/s]
    mimic: tuple[str, float, float] | None = None  # (joint, multiplier, offset)

    @property
    def movable(self) -> bool:
        return self.type in MOVABLE_TYPES

    def motion(self, q: float) -> Mat4:
        """Transform of the joint motion for position ``q`` (child in joint frame)."""
        T = np.eye(4)
        if self.type in ("revolute", "continuous"):
            T[:3, :3] = axis_angle_matrix(self.axis, q)
        elif self.type == "prismatic":
            T[:3, 3] = self.axis * q
        return T

    def transform(self, q: float = 0.0) -> Mat4:
        """``T_parent_child`` for joint position ``q``."""
        if not self.movable:
            return self.origin.copy()
        return self.origin @ self.motion(q)

    local_transform = transform  # alias for the former minimal parser


UrdfJoint = Joint  # alias for the former minimal parser


# ------------------------------------------------------------------------- parsing


def _floats(text: str | None, n: int, default: float = 0.0) -> NDArray[np.float64]:
    if text is None or not text.strip():
        return np.full(n, default)
    vals = [float(v) for v in text.split()]
    if len(vals) == 1 and n > 1:  # e.g. mesh scale="0.001"
        vals = vals * n
    if len(vals) != n:
        raise ValueError(f"expected {n} numbers, got {text!r}")
    return np.asarray(vals, dtype=np.float64)


def _origin(elem: ET.Element | None) -> Mat4:
    if elem is None:
        return np.eye(4)
    return make_transform(_floats(elem.get("xyz"), 3), _floats(elem.get("rpy"), 3))


def _rgba(elem: ET.Element | None) -> tuple[float, float, float, float] | None:
    if elem is None:
        return None
    color = elem.find("color")
    if color is None or color.get("rgba") is None:
        return None
    r, g, b, a = _floats(color.get("rgba"), 4)
    return (float(r), float(g), float(b), float(a))


def _geometry(elem: ET.Element) -> Geometry | None:
    for child in elem:
        if child.tag == "mesh":
            return Geometry(
                kind="mesh",
                filename=child.get("filename"),
                scale=_floats(child.get("scale"), 3, default=1.0),
            )
        if child.tag == "box":
            return Geometry(kind="box", size=_floats(child.get("size"), 3))
        if child.tag == "cylinder":
            return Geometry(
                kind="cylinder",
                radius=float(child.get("radius", 0.0)),
                length=float(child.get("length", 0.0)),
            )
        if child.tag == "sphere":
            return Geometry(kind="sphere", radius=float(child.get("radius", 0.0)))
    return None


def _parse(
    xml: str,
) -> tuple[ET.Element, dict[str, Link], dict[str, Joint]]:
    robot = ET.fromstring(xml)
    if robot.tag != "robot":
        raise ValueError(f"root element is <{robot.tag}>, expected <robot>")
    materials = {
        m.get("name", ""): rgba
        for m in robot.findall("material")
        if (rgba := _rgba(m)) is not None
    }
    links: dict[str, Link] = {}
    for le in robot.findall("link"):
        link = Link(name=le.get("name", ""), element=le)
        for ve in le.findall("visual"):
            ge = ve.find("geometry")
            geom = _geometry(ge) if ge is not None else None
            if geom is None:
                continue
            me = ve.find("material")
            color = _rgba(me)
            if color is None and me is not None:
                color = materials.get(me.get("name", ""))
            link.visuals.append(
                Visual(
                    geometry=geom,
                    origin=_origin(ve.find("origin")),
                    color=color,
                    name=ve.get("name"),
                )
            )
        links[link.name] = link
    joints: dict[str, Joint] = {}
    for je in robot.findall("joint"):
        jtype = je.get("type", "fixed")
        axis = _floats(
            je.find("axis").get("xyz") if je.find("axis") is not None else None,
            3,
        )
        if not np.any(axis):
            axis = np.array([1.0, 0.0, 0.0])  # URDF default
        axis = axis / np.linalg.norm(axis)
        limit = je.find("limit")
        mimic_e = je.find("mimic")
        mimic = None
        if mimic_e is not None:
            mimic = (
                mimic_e.get("joint", ""),
                float(mimic_e.get("multiplier", 1.0)),
                float(mimic_e.get("offset", 0.0)),
            )
        parent_e, child_e = je.find("parent"), je.find("child")
        if parent_e is None or child_e is None:
            raise ValueError(f"joint {je.get('name')!r} needs parent and child")
        joints[je.get("name", "")] = Joint(
            name=je.get("name", ""),
            type=jtype if jtype in MOVABLE_TYPES else "fixed",
            parent=parent_e.get("link", ""),
            child=child_e.get("link", ""),
            origin=_origin(je.find("origin")),
            axis=axis,
            lower=float(limit.get("lower"))
            if limit is not None and limit.get("lower") is not None
            else None,
            upper=float(limit.get("upper"))
            if limit is not None and limit.get("upper") is not None
            else None,
            velocity=float(limit.get("velocity"))
            if limit is not None and limit.get("velocity") is not None
            else None,
            mimic=mimic,
        )
    return robot, links, joints


class UrdfModel:
    """Parsed URDF: links, joints, tree and forward kinematics."""

    def __init__(self, urdf_xml: str, base_dir: str | Path | None = None) -> None:
        self.root_element, links, joints = _parse(urdf_xml)
        self.name = self.root_element.get("name", "robot")
        self.links: dict[str, Link] = links
        self.joints: dict[str, Joint] = joints
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.parent_joint: dict[str, Joint] = {}
        self.child_joints: dict[str, list[Joint]] = {n: [] for n in self.links}
        for j in self.joints.values():
            for link in (j.parent, j.child):
                if link not in self.links:
                    raise ValueError(f"joint {j.name!r} references unknown {link!r}")
            if j.child in self.parent_joint:
                raise ValueError(f"link {j.child!r} has more than one parent joint")
            self.parent_joint[j.child] = j
            self.child_joints[j.parent].append(j)
        roots = [n for n in self.links if n not in self.parent_joint]
        if len(roots) != 1:
            raise ValueError(f"URDF must have exactly one root link, found {roots}")
        self.root: str = roots[0]
        self.order: list[str] = self._topological_order()

    # --- construction

    @classmethod
    def from_string(cls, xml: str, base_dir: str | Path | None = None) -> UrdfModel:
        return cls(xml, base_dir)

    @classmethod
    def from_file(cls, path: str | Path) -> UrdfModel:
        path = Path(path)
        return cls.from_string(path.read_text(), base_dir=path.parent)

    @classmethod
    def from_xacro(
        cls, path: str | Path, args: Mapping[str, str] | None = None
    ) -> UrdfModel:
        """Run the ``xacro`` CLI on ``path`` (``key:=value`` args) and parse it."""
        return cls.from_string(
            run_xacro(path, args), base_dir=Path(path).resolve().parent
        )

    # --- tree

    def _topological_order(self) -> list[str]:
        order: list[str] = []
        stack = [self.root]
        while stack:
            name = stack.pop()
            order.append(name)
            stack.extend(j.child for j in reversed(self.child_joints[name]))
        if len(order) != len(self.links):
            raise ValueError("URDF kinematic tree has a cycle or detached links")
        return order

    @property
    def movable_joints(self) -> list[Joint]:
        """Actuated joints (movable, no mimic) in tree order."""
        return [
            self.parent_joint[link]
            for link in self.order
            if link in self.parent_joint
            and self.parent_joint[link].movable
            and self.parent_joint[link].mimic is None
        ]

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.movable_joints]

    def link_chain(self, link: str) -> list[str]:
        """Link names from the root to ``link`` (inclusive)."""
        names = [link]
        while names[-1] in self.parent_joint:
            names.append(self.parent_joint[names[-1]].parent)
        return names[::-1]

    def chain(self, tip: str, base: str | None = None) -> list[Joint]:
        """Joints from ``base`` (default: root) down to link ``tip``."""
        base = self.root if base is None else base
        if tip not in self.links:
            raise KeyError(f"unknown link {tip!r}")
        joints: list[Joint] = []
        link = tip
        while link != base:
            if link not in self.parent_joint:
                raise ValueError(f"link {tip!r} is not below {base!r}")
            joint = self.parent_joint[link]
            joints.append(joint)
            link = joint.parent
        return joints[::-1]

    def is_descendant(self, link: str, ancestor: str) -> bool:
        try:
            self.chain(link, ancestor)
        except ValueError:
            return False
        return True

    def has_movable_ancestor(self, link: str) -> bool:
        return any(j.movable for j in self.chain(link))

    def joint_position(self, joint: Joint, q: Mapping[str, float]) -> float:
        if joint.mimic is not None:
            src, mult, offset = joint.mimic
            return mult * float(q.get(src, 0.0)) + offset
        return float(q.get(joint.name, 0.0))

    def local_transforms(self, q: Mapping[str, float]) -> dict[str, Mat4]:
        """``T_parent_link`` for every non-root link (missing joints -> 0)."""
        return {
            child: j.transform(self.joint_position(j, q))
            for child, j in self.parent_joint.items()
        }

    def fk(
        self,
        tip: str,
        positions: Mapping[str, float] | None = None,
        base: str | None = None,
    ) -> Mat4:
        """Pose of link ``tip`` in ``base`` (default: root) as a 4x4 matrix.

        Joints missing from ``positions`` are at 0 (mimic joints follow their
        source joint).
        """
        positions = {} if positions is None else positions
        pose = np.eye(4)
        for joint in self.chain(tip, base):
            pose = pose @ joint.transform(self.joint_position(joint, positions))
        return pose

    def fk_all(self, q: Mapping[str, float] | None = None) -> dict[str, Mat4]:
        """Forward kinematics: ``T_root_link`` for every link."""
        q = q or {}
        local = self.local_transforms(q)
        out: dict[str, Mat4] = {self.root: np.eye(4)}
        for name in self.order[1:]:
            out[name] = out[self.parent_joint[name].parent] @ local[name]
        return out


# ---------------------------------------------------------------- URI resolution


def _ament_share_dirs() -> list[Path]:
    dirs: list[Path] = []
    for prefix in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
        if prefix:
            dirs.append(Path(prefix) / "share")
    for p in os.environ.get("ROS_PACKAGE_PATH", "").split(os.pathsep):
        if p:
            dirs.append(Path(p))
    return dirs


def find_package_share(package: str) -> Path | None:
    """Share directory of a ROS package: ament index if importable, else env paths."""
    try:
        from ament_index_python.packages import (  # type: ignore[import-not-found]
            PackageNotFoundError,
            get_package_share_directory,
        )

        try:
            return Path(get_package_share_directory(package))
        except PackageNotFoundError:
            pass
    except ImportError:
        pass
    for share in _ament_share_dirs():
        candidate = share / package
        if candidate.is_dir():
            return candidate
    return None


def resolve_uri(
    uri: str,
    base_dir: str | Path | None = None,
    package_dirs: Mapping[str, str | Path] | None = None,
) -> Path:
    """Resolve a URDF mesh URI to a local path.

    ``package://pkg/rel`` uses ``package_dirs[pkg]`` if given, else the ament
    index / ``AMENT_PREFIX_PATH``. ``file://`` and absolute paths are taken as
    is; relative paths are resolved against ``base_dir``.
    Raises ``FileNotFoundError`` if the package cannot be found.
    """
    if uri.startswith("package://"):
        pkg, _, rel = uri[len("package://") :].partition("/")
        if package_dirs and pkg in package_dirs:
            return Path(package_dirs[pkg]) / rel
        share = find_package_share(pkg)
        if share is None:
            raise FileNotFoundError(f"ROS package {pkg!r} not found for {uri!r}")
        return share / rel
    if uri.startswith("file://"):
        return Path(uri[len("file://") :])
    path = Path(uri)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path


def run_xacro(path: str | Path, args: Mapping[str, str] | None = None) -> str:
    """Expand a xacro file with the ``xacro`` CLI (available in the container)."""
    exe = shutil.which("xacro")
    if exe is None:
        raise FileNotFoundError("xacro not found on PATH (run inside the container)")
    cmd = [exe, str(path)] + [f"{k}:={v}" for k, v in (args or {}).items()]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"xacro failed for {path}:\n{proc.stderr.strip()}")
    return proc.stdout
