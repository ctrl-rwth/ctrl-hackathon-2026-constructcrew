"""Minimal URDF kinematic tree: parsing and forward kinematics (numpy only).

Enough for tests, frame lookups and sanity checks without ROS or KDL:
revolute, continuous, prismatic and fixed joints with ``<origin>`` and
``<axis>``. Poses are 4x4 homogeneous matrices; lengths in m, angles in rad.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


def rpy_to_matrix(rpy: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw to a 3x3 rotation (R = Rz(y) Ry(p) Rx(r))."""
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = (
        np.cos(r),
        np.sin(r),
        np.cos(p),
        np.sin(p),
        np.cos(y),
        np.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def matrix_to_rpy(rot: np.ndarray) -> tuple[float, float, float]:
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


def transform(
    xyz: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    rpy: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """4x4 homogeneous transform from translation [m] and URDF rpy [rad]."""
    out = np.eye(4)
    out[:3, :3] = rpy_to_matrix(rpy)
    out[:3, 3] = np.asarray(xyz, dtype=float)
    return out


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """3x3 rotation about a unit ``axis`` by ``angle`` [rad] (Rodrigues)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    k = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def _floats(text: str | None, default: tuple[float, ...]) -> np.ndarray:
    if text is None:
        return np.array(default, dtype=float)
    return np.array([float(v) for v in text.split()], dtype=float)


@dataclass(frozen=True)
class UrdfJoint:
    name: str
    type: str  # revolute | continuous | prismatic | fixed | ...
    parent: str
    child: str
    origin: np.ndarray  # 4x4, parent link -> joint frame at q = 0
    axis: np.ndarray  # unit vector in the joint frame
    lower: float | None = None  # rad or m
    upper: float | None = None
    velocity: float | None = None  # rad/s or m/s

    @property
    def movable(self) -> bool:
        return self.type in {"revolute", "continuous", "prismatic"}

    def local_transform(self, q: float) -> np.ndarray:
        """Parent link -> child link at joint position ``q``."""
        motion = np.eye(4)
        if self.type in {"revolute", "continuous"}:
            motion[:3, :3] = axis_angle_matrix(self.axis, q)
        elif self.type == "prismatic":
            motion[:3, 3] = self.axis * q
        return self.origin @ motion


class UrdfModel:
    """Kinematic tree of a URDF string (links, joints, forward kinematics)."""

    def __init__(self, urdf_xml: str) -> None:
        self.root_element = ET.fromstring(urdf_xml)
        self.name = self.root_element.get("name", "")
        self.links: dict[str, ET.Element] = {
            link.get("name", ""): link for link in self.root_element.findall("link")
        }
        self.joints: dict[str, UrdfJoint] = {}
        for elem in self.root_element.findall("joint"):
            origin = elem.find("origin")
            axis = elem.find("axis")
            limit = elem.find("limit")

            def _limit(key: str, limit: ET.Element | None = limit) -> float | None:
                if limit is None or limit.get(key) is None:
                    return None
                return float(limit.get(key, "0"))

            axis_vec = _floats(
                None if axis is None else axis.get("xyz"), (1.0, 0.0, 0.0)
            )
            joint = UrdfJoint(
                name=elem.get("name", ""),
                type=elem.get("type", ""),
                parent=elem.find("parent").get("link", ""),  # type: ignore[union-attr]
                child=elem.find("child").get("link", ""),  # type: ignore[union-attr]
                origin=transform(
                    _floats(
                        None if origin is None else origin.get("xyz"), (0.0, 0.0, 0.0)
                    ),
                    _floats(
                        None if origin is None else origin.get("rpy"), (0.0, 0.0, 0.0)
                    ),
                ),
                axis=axis_vec / np.linalg.norm(axis_vec),
                lower=_limit("lower"),
                upper=_limit("upper"),
                velocity=_limit("velocity"),
            )
            self.joints[joint.name] = joint
        self.parent_joint: dict[str, UrdfJoint] = {
            j.child: j for j in self.joints.values()
        }
        roots = [name for name in self.links if name not in self.parent_joint]
        if len(roots) != 1:
            raise ValueError(f"URDF must have exactly one root link, found {roots}")
        self.root = roots[0]

    @property
    def movable_joints(self) -> list[UrdfJoint]:
        return [j for j in self.joints.values() if j.movable]

    def chain(self, tip: str, base: str | None = None) -> list[UrdfJoint]:
        """Joints from ``base`` (default: root) down to link ``tip``."""
        base = self.root if base is None else base
        if tip not in self.links:
            raise KeyError(f"unknown link {tip!r}")
        joints: list[UrdfJoint] = []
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

    def fk(
        self,
        tip: str,
        positions: Mapping[str, float] | None = None,
        base: str | None = None,
    ) -> np.ndarray:
        """Pose of link ``tip`` in ``base`` (default: root) as a 4x4 matrix.

        Joints missing from ``positions`` are at 0.
        """
        positions = {} if positions is None else positions
        pose = np.eye(4)
        for joint in self.chain(tip, base):
            pose = pose @ joint.local_transform(float(positions.get(joint.name, 0.0)))
        return pose
