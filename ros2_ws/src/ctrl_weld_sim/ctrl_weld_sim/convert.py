"""numpy / ctrl_weld.sim <-> ROS message conversions (no cv_bridge)."""

from __future__ import annotations

import array
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from builtin_interfaces.msg import Duration, Time
from ctrl_weld.config import CONFIG_ROOT
from ctrl_weld.sim.runner import ContactInfo, ContactStats, JointStateReading
from ctrl_weld.sim.trajectory import Sample, TrajectoryPoint
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image, JointState
from trajectory_msgs.msg import JointTrajectoryPoint


def load_topics(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    """``configs/topics.yaml`` (or ``path``) as nested dict."""
    return yaml.safe_load(Path(path or CONFIG_ROOT / "topics.yaml").read_text())


def time_msg(seconds: float) -> Time:
    sec = int(np.floor(seconds))
    return Time(sec=sec, nanosec=min(round((seconds - sec) * 1e9), 999_999_999))


def time_to_sec(stamp: Time | Duration) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def duration_msg(seconds: float) -> Duration:
    t = time_msg(seconds)
    return Duration(sec=t.sec, nanosec=t.nanosec)


def joint_state_msg(js: JointStateReading, stamp: Time) -> JointState:
    msg = JointState()
    msg.header.stamp = stamp
    msg.name = list(js.names)
    msg.position = js.positions.tolist()
    msg.velocity = js.velocities.tolist()
    msg.effort = js.efforts.tolist()
    return msg


def image_msg(img: np.ndarray, encoding: str, frame_id: str, stamp: Time) -> Image:
    """rgb8 (H, W, 3) uint8 or 16UC1 (H, W) uint16 (little endian)."""
    img = np.ascontiguousarray(img)
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = int(img.shape[0]), int(img.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = int(img.strides[0])
    if img.dtype.byteorder == ">":
        img = img.astype(img.dtype.newbyteorder("<"))
    msg.data = array.array("B", img.tobytes())
    return msg


def image_to_numpy(msg: Image) -> np.ndarray:
    """Inverse of :func:`image_msg` for rgb8 / 16UC1."""
    if msg.encoding == "rgb8":
        return np.frombuffer(bytes(msg.data), np.uint8).reshape(
            msg.height, msg.width, 3
        )
    if msg.encoding == "16UC1":
        return np.frombuffer(bytes(msg.data), "<u2").reshape(msg.height, msg.width)
    raise ValueError(f"unsupported encoding {msg.encoding}")


def camera_info_msg(
    K: np.ndarray, width: int, height: int, frame_id: str, stamp: Time
) -> CameraInfo:
    """Pinhole, no distortion (plumb_bob D = 0), R = I, P = [K | 0]."""
    msg = CameraInfo()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.width, msg.height = int(width), int(height)
    msg.distortion_model = "plumb_bob"
    msg.d = [0.0] * 5
    msg.k = [float(x) for x in np.asarray(K, dtype=float).reshape(9)]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    P = np.zeros((3, 4))
    P[:, :3] = K
    msg.p = [float(x) for x in P.reshape(12)]
    return msg


def transform_msg(
    T: np.ndarray, parent: str, child: str, stamp: Time
) -> TransformStamped:
    from ctrl_weld.sim.scene import quat_from_matrix

    msg = TransformStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.translation.x = float(T[0, 3])
    msg.transform.translation.y = float(T[1, 3])
    msg.transform.translation.z = float(T[2, 3])
    w, x, y, z = quat_from_matrix(np.asarray(T, dtype=float)[:3, :3])
    msg.transform.rotation.w = float(w)
    msg.transform.rotation.x = float(x)
    msg.transform.rotation.y = float(y)
    msg.transform.rotation.z = float(z)
    return msg


def trajectory_points(points: list[JointTrajectoryPoint]) -> list[TrajectoryPoint]:
    return [
        TrajectoryPoint(
            time_from_start=time_to_sec(p.time_from_start),
            positions=list(p.positions),
            velocities=list(p.velocities) or None,
            accelerations=list(p.accelerations) or None,
        )
        for p in points
    ]


def point_msg(
    sample: Sample | None, positions: np.ndarray | None = None
) -> JointTrajectoryPoint:
    msg = JointTrajectoryPoint()
    if sample is not None:
        msg.positions = sample.positions.tolist()
        msg.velocities = sample.velocities.tolist()
        msg.accelerations = sample.accelerations.tolist()
    elif positions is not None:
        msg.positions = np.asarray(positions, dtype=float).tolist()
    return msg


def contacts_json(
    sim_time: float, contacts: list[ContactInfo], stats: ContactStats
) -> str:
    """``/sim/gt/contacts`` payload.

    ``{"sim_time": s, "contacts": [{kind, geom1, geom2, body1, body2,
    element: {kind, id} | null, penetration [m], dist [m] (= -penetration),
    position = pos [m, world], first_time, last_time, steps}], "stats":
    {contact_steps, max_penetration, pairs}}``. ``contacts`` lists every
    robot contact pair since the previous message (worst sample per pair),
    so transient contacts are never missed; ``stats`` is cumulative since start.
    """
    items: list[dict[str, Any]] = []
    for c in contacts:
        d = c.to_dict()
        d["dist"] = -c.penetration
        d["pos"] = d["position"]  # twin parser key
        items.append(d)
    return json.dumps(
        {"sim_time": sim_time, "contacts": items, "stats": stats.to_dict()}
    )


__all__ = [
    "camera_info_msg",
    "contacts_json",
    "duration_msg",
    "image_msg",
    "image_to_numpy",
    "joint_state_msg",
    "load_topics",
    "point_msg",
    "time_msg",
    "time_to_sec",
    "trajectory_points",
    "transform_msg",
]
