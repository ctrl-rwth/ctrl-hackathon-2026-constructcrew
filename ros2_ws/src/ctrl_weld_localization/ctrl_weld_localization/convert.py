"""ctrl_weld.localization results <-> ROS messages (no cv_bridge).

Decoding reuses ``ctrl_weld.viz.ros_convert``. Units: m; frames as in the
header (``world`` = robot base).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ctrl_weld.localization.refine import OK, REVIEW, SKIP, RefinedCrossing
from ctrl_weld.perception.synthetic import Frame
from ctrl_weld.viz.ros_convert import (
    camera_info_to_K,
    depth_meter,
    image_to_numpy,
    matrix_to_quat_xyzw,
    transform_to_matrix,
)
from ctrl_weld_interfaces.msg import Crossing as CrossingMsg
from ctrl_weld_interfaces.msg import CrossingArray
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion, Vector3
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

QUALITY = {
    OK: CrossingMsg.QUALITY_OK,
    REVIEW: CrossingMsg.QUALITY_REVIEW,
    SKIP: CrossingMsg.QUALITY_SKIP,
}


def stamp_to_sec(stamp: Any) -> float:
    return float(stamp.sec) + 1e-9 * float(stamp.nanosec)


def _point(p: Sequence[float]) -> Point:
    return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))


def _vec(v: Sequence[float]) -> Vector3:
    return Vector3(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def pose_msg(T: np.ndarray) -> Pose:
    x, y, z, w = matrix_to_quat_xyzw(np.asarray(T)[:3, :3])
    return Pose(
        position=_point(np.asarray(T)[:3, 3]),
        orientation=Quaternion(x=float(x), y=float(y), z=float(z), w=float(w)),
    )


def pose_stamped(T: np.ndarray, header: Header) -> PoseStamped:
    return PoseStamped(header=header, pose=pose_msg(T))


def frame_from_msgs(depth: Any, info: Any, T_world_cam: np.ndarray) -> Frame:
    """Aligned depth ``Image`` (16UC1 mm or 32FC1 m) + ``CameraInfo`` + pose ->
    :class:`Frame` (z-depth [m], 0 = invalid)."""
    raw = image_to_numpy(depth)
    z = raw.astype(np.float32) / np.float32(depth_meter(str(depth.encoding)))
    z[~np.isfinite(z) | (z < 0)] = 0.0
    K, w, h = camera_info_to_K(info)
    if K is None:
        raise ValueError("camera_info has no calibration (K = 0)")
    if (w, h) != (z.shape[1], z.shape[0]):
        raise ValueError(f"camera_info {w}x{h} does not match depth {z.shape[::-1]}")
    return Frame(z, K, np.asarray(T_world_cam, dtype=np.float64))


def transform_matrix(msg: Any) -> np.ndarray:
    """``geometry_msgs/TransformStamped`` -> 4x4."""
    return transform_to_matrix(msg.transform)


def crossing_msg(r: RefinedCrossing, prior_normal: Sequence[float]) -> CrossingMsg:
    """A refined crossing; unmeasured ones carry the prior point and QUALITY_SKIP."""
    measured = r.point is not None
    p = r.point if measured else r.prior_point
    n = r.normal if measured else prior_normal
    da = r.dir_a if measured else np.array([1.0, 0.0, 0.0])
    db = r.dir_b if measured else np.array([0.0, 1.0, 0.0])
    return CrossingMsg(
        id=int(r.model_id),
        bar_ids=[int(r.bar_ids[0]), int(r.bar_ids[1])],
        point=_point(p),
        dir_a=_vec(da),
        dir_b=_vec(db),
        normal=_vec(n),
        state=CrossingMsg.STATE_OPEN,
        confidence=1.0 if r.status == OK else 0.0,
        quality=QUALITY[r.status],
        gap=float(r.gap),
        shift=float(r.shift),
    )


def crossing_array_msg(
    crossings: Sequence[RefinedCrossing],
    normals: dict[int, Sequence[float]],
    header: Header,
) -> CrossingArray:
    return CrossingArray(
        header=header,
        crossings=[crossing_msg(r, normals[r.model_id]) for r in crossings],
    )


def cloud_msg(points: np.ndarray, header: Header) -> PointCloud2:
    """(N, 3) points [m] -> PointCloud2 with float32 x, y, z."""
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float32).reshape(-1, 3))
    msg = PointCloud2(header=header)
    msg.height, msg.width = 1, len(pts)
    msg.fields = [
        PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
        for i, n in enumerate("xyz")
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg
