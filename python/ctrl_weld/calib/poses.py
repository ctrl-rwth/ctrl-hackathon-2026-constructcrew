"""Robot flange poses for hand-eye calibration, as read off the FlexPendant.

Two inputs per capture, either or both:

- ``p x y z q1 q2 q3 q4``: tool0 in the robot base frame as ABB shows it with
  tool0 / wobj0 selected (Jogging window, "Base" coordinates or ``CRobT(\\Tool:=tool0
  \\WObj:=wobj0)``): x y z in mm, quaternion q1..q4 = w x y z.
- ``j j1 j2 j3 j4 j5 j6``: joint angles in degrees (``CJointT``); converted with FK
  of the robot description.

If both are given they are cross-checked: that checks our URDF against the real
robot (zero offsets, joint directions). ABB's base / tool0 frames equal the
ROS-Industrial ``base_link`` / ``tool0`` frames (REP-199). Units here: m, rad.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    q = np.array([w, x, y, z])
    return q if w >= 0 else -q


def robtarget_to_T(xyz_mm: np.ndarray, q_wxyz: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_wxyz_to_matrix(q_wxyz)
    T[:3, 3] = np.asarray(xyz_mm, dtype=float) / 1000.0
    return T


@dataclass
class FlangePose:
    """One robot pose: T_base_tool0 plus where it came from."""

    T_base_tool0: np.ndarray
    joints_deg: list[float] | None = None
    robtarget: list[float] | None = None  # x y z [mm] q1..q4
    fk_mismatch_mm: float | None = None  # |robtarget - FK(joints)| if both given
    fk_mismatch_deg: float | None = None

    def to_dict(self) -> dict:
        return {
            "T_base_tool0": np.asarray(self.T_base_tool0).tolist(),
            "joints_deg": self.joints_deg,
            "robtarget": self.robtarget,
            "fk_mismatch_mm": self.fk_mismatch_mm,
            "fk_mismatch_deg": self.fk_mismatch_deg,
        }

    @classmethod
    def from_dict(cls, d: dict) -> FlangePose:
        return cls(
            np.asarray(d["T_base_tool0"], dtype=float),
            d.get("joints_deg"),
            d.get("robtarget"),
            d.get("fk_mismatch_mm"),
            d.get("fk_mismatch_deg"),
        )


def rotation_angle_deg(R: np.ndarray) -> float:
    c = (np.trace(R) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


class FlangeFK:
    """tool0 FK of the robot description (lazy: needs xacro, i.e. the container)."""

    def __init__(self, robot: str = "gofa_crb15000_12_127") -> None:
        from ctrl_weld.description import package_share_dir
        from ctrl_weld.hardware import load_robot_config
        from ctrl_weld.urdf import UrdfModel, run_xacro

        cfg = load_robot_config(robot)
        path = package_share_dir(cfg.description_package) / cfg.xacro_file.replace(
            "_macro.xacro", ".xacro"
        )
        self.model = UrdfModel(run_xacro(path))
        self.joints = cfg.joint_names
        self.base = cfg.base_frame
        self.tool = cfg.tool_mount_frame

    def __call__(self, joints_deg: list[float]) -> np.ndarray:
        q = {j: math.radians(v) for j, v in zip(self.joints, joints_deg, strict=True)}
        return self.model.fk(self.tool, q, base=self.base)


def parse_pose(text: str, fk: FlangeFK | None = None) -> FlangePose:
    """Parse ``p x y z q1 q2 q3 q4`` and/or ``j j1..j6`` (separated by ``;``)."""
    robtarget = joints = None
    for part in text.replace(",", " ").split(";"):
        tok = part.split()
        if not tok:
            continue
        kind, vals = tok[0].lower(), [float(v) for v in tok[1:]]
        if kind == "p":
            if len(vals) != 7:
                raise ValueError("p needs x y z [mm] q1 q2 q3 q4")
            robtarget = vals
        elif kind == "j":
            if len(vals) != 6:
                raise ValueError("j needs 6 joint angles [deg]")
            joints = vals
        else:
            raise ValueError(f"unknown pose kind {kind!r} (use p or j)")
    if robtarget is None and joints is None:
        raise ValueError("no pose given")
    T_fk = None
    if joints is not None:
        if fk is None:
            fk = FlangeFK()
        T_fk = fk(joints)
    if robtarget is not None:
        T = robtarget_to_T(robtarget[:3], robtarget[3:])
        pose = FlangePose(T, joints, robtarget)
        if T_fk is not None:
            pose.fk_mismatch_mm = float(np.linalg.norm(T[:3, 3] - T_fk[:3, 3]) * 1000)
            pose.fk_mismatch_deg = rotation_angle_deg(T[:3, :3].T @ T_fk[:3, :3])
        return pose
    assert T_fk is not None
    return FlangePose(T_fk, joints, None)
