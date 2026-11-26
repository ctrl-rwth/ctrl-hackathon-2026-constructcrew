"""ROS message -> numpy / ``ctrl_weld`` model converters for the twin (no rclpy).

Every function takes a *message-like* object: anything with the ROS message's
field names (a real ``sensor_msgs.msg.Image``, or a ``SimpleNamespace`` in
tests). Nothing here imports rclpy or message packages at module level.

Units: metres, radians, seconds. Frames: as in the message header unless a
``T_world_*`` transform is applied.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.model import Bar, Cage, Crossing, CrossingState

Mat4 = NDArray[np.float64]

# ctrl_weld_interfaces/Crossing STATE_* constants.
MSG_STATE_OPEN = 0
MSG_STATE_TIED = 1
MSG_STATE_WELDED = 2
MSG_STATE_UNKNOWN = 3
STATE_FROM_MSG: dict[int, CrossingState] = {
    MSG_STATE_OPEN: CrossingState.OPEN,
    MSG_STATE_TIED: CrossingState.TIED,
    MSG_STATE_WELDED: CrossingState.WELDED,
}
STATE_TO_MSG: dict[CrossingState, int] = {v: k for k, v in STATE_FROM_MSG.items()}


# ------------------------------------------------------------------- basics


def stamp_to_sec(stamp: Any) -> float:
    """``builtin_interfaces/Time`` (or ``Duration``) -> seconds."""
    return float(stamp.sec) + 1e-9 * float(stamp.nanosec)


def sec_to_stamp_fields(t: float) -> tuple[int, int]:
    """Seconds -> ``(sec, nanosec)`` for a ``builtin_interfaces/Time``."""
    sec = math.floor(t)
    nanosec = min(round((t - sec) * 1e9), 999_999_999)
    return sec, nanosec


def quat_xyzw_to_matrix(q: Sequence[float]) -> NDArray[np.float64]:
    """Unit quaternion (x, y, z, w) -> 3x3 rotation (normalised first)."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat_xyzw(R: NDArray[np.floating]) -> tuple[float, float, float, float]:
    """3x3 rotation -> unit quaternion (x, y, z, w), ``w >= 0``."""
    m = np.asarray(R, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w, x = 0.25 * s, (m[2, 1] - m[1, 2]) / s
        y, z = (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w, x = (m[2, 1] - m[1, 2]) / s, 0.25 * s
        y, z = (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w, x = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s
        y, z = 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w, x = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s
        y, z = (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def transform_to_matrix(transform: Any) -> Mat4:
    """``geometry_msgs/Transform`` (translation + rotation) -> 4x4."""
    t, r = transform.translation, transform.rotation
    T = np.eye(4)
    T[:3, :3] = quat_xyzw_to_matrix((r.x, r.y, r.z, r.w))
    T[:3, 3] = (t.x, t.y, t.z)
    return T


def pose_to_matrix(pose: Any) -> Mat4:
    """``geometry_msgs/Pose`` (position + orientation) -> 4x4."""
    p, r = pose.position, pose.orientation
    T = np.eye(4)
    T[:3, :3] = quat_xyzw_to_matrix((r.x, r.y, r.z, r.w))
    T[:3, 3] = (p.x, p.y, p.z)
    return T


def _xyz(v: Any) -> NDArray[np.float64]:
    return np.array([float(v.x), float(v.y), float(v.z)])


def _u8(data: Any) -> NDArray[np.uint8]:
    """Message ``uint8[]`` (bytes, array.array, list, ndarray) as a flat uint8 array."""
    try:
        return np.frombuffer(data, dtype=np.uint8)
    except TypeError:
        return np.asarray(data, dtype=np.uint8).reshape(-1)


# ------------------------------------------------------------------- images

# encoding -> (numpy dtype, channels)
IMAGE_ENCODINGS: dict[str, tuple[str, int]] = {
    "rgb8": ("u1", 3),
    "bgr8": ("u1", 3),
    "rgba8": ("u1", 4),
    "bgra8": ("u1", 4),
    "mono8": ("u1", 1),
    "8UC1": ("u1", 1),
    "8UC3": ("u1", 3),
    "mono16": ("u2", 1),
    "16UC1": ("u2", 1),
    "32FC1": ("f4", 1),
}
DEPTH_ENCODINGS = ("16UC1", "mono16", "32FC1")


def image_to_numpy(msg: Any) -> NDArray[Any]:
    """``sensor_msgs/Image`` -> array.

    Colour encodings come back as RGB ``(H, W, 3)`` uint8 (BGR is swapped,
    alpha dropped); single-channel ones as ``(H, W)`` of their own dtype
    (uint8, uint16, float32). Row padding (``step``) and ``is_bigendian`` are
    handled. Raises ``ValueError`` for unsupported encodings or short data.
    """
    enc = str(msg.encoding)
    if enc not in IMAGE_ENCODINGS:
        raise ValueError(
            f"unsupported image encoding {enc!r}; supported: {sorted(IMAGE_ENCODINGS)}"
        )
    kind, channels = IMAGE_ENCODINGS[enc]
    h, w = int(msg.height), int(msg.width)
    dtype = np.dtype(kind).newbyteorder(">" if msg.is_bigendian else "<")
    row_bytes = w * channels * dtype.itemsize
    step = int(msg.step) or row_bytes
    if step < row_bytes:
        raise ValueError(f"image step {step} < width * pixel size {row_bytes}")
    raw = _u8(msg.data)
    if raw.size < h * step:
        raise ValueError(f"image data has {raw.size} bytes, expected {h * step}")
    rows = raw[: h * step].reshape(h, step)[:, :row_bytes]
    arr = np.ascontiguousarray(rows).view(dtype).astype(dtype.newbyteorder("="))
    arr = arr.reshape(h, w, channels) if channels > 1 else arr.reshape(h, w)
    if enc in ("bgr8", "bgra8"):
        arr = arr[..., 2::-1]
    elif enc == "rgba8":
        arr = arr[..., :3]
    return np.ascontiguousarray(arr)


def depth_meter(encoding: str) -> float:
    """Depth units per metre: 1000 for 16UC1/mono16 [mm], 1 for 32FC1 [m]."""
    if encoding in ("16UC1", "mono16"):
        return 1000.0
    if encoding == "32FC1":
        return 1.0
    raise ValueError(f"not a depth encoding: {encoding!r}")


def depth_to_meters(depth: NDArray[Any], meter: float) -> NDArray[np.float32]:
    """Depth image in ``1/meter`` m units -> float32 metres; invalid (0, NaN) -> NaN."""
    z = np.asarray(depth, dtype=np.float32) / np.float32(meter)
    z[~np.isfinite(z) | (z <= 0)] = np.nan
    return z


def camera_info_to_K(msg: Any) -> tuple[NDArray[np.float64] | None, int, int]:
    """``sensor_msgs/CameraInfo`` -> ``(K 3x3 or None if uncalibrated, width, height)``."""
    k = np.asarray(list(msg.k), dtype=np.float64)
    K = k.reshape(3, 3) if k.size == 9 and k[0] > 0 and k[4] > 0 else None
    return K, int(msg.width), int(msg.height)


def subsample_indices(
    n: int, max_points: int | None, rng: np.random.Generator | None = None
) -> NDArray[np.intp]:
    """Indices of at most ``max_points`` of ``n`` items (random, sorted)."""
    if max_points is None or max_points <= 0 or n <= max_points:
        return np.arange(n)
    rng = rng if rng is not None else np.random.default_rng(0)
    return np.sort(rng.choice(n, size=max_points, replace=False))


def backproject_depth(
    depth: NDArray[Any],
    K: NDArray[np.floating],
    *,
    meter: float = 1000.0,
    stride: int = 1,
    z_min: float = 0.0,
    z_max: float = math.inf,
    T_world_cam: Mat4 | None = None,
    rgb: NDArray[np.uint8] | None = None,
    max_points: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.uint8] | None]:
    """Depth image -> point cloud ``(N, 3)`` [m] (+ colours ``(N, 3)``).

    ``K`` is the 3x3 intrinsics of ``depth`` (optical frame: x right, y down,
    z forward). Every ``stride``-th pixel in u and v is used; valid depths lie
    in ``(z_min, z_max)`` [m]. Points are in the camera optical frame, or in
    world if ``T_world_cam`` is given. ``rgb`` of the same size adds colours.
    """
    z_img = depth_to_meters(depth, meter)
    s = max(1, int(stride))
    z = z_img[::s, ::s]
    vv, uu = np.mgrid[0 : z_img.shape[0] : s, 0 : z_img.shape[1] : s]
    valid = np.isfinite(z) & (z > z_min) & (z < z_max)
    z, u, v = z[valid], uu[valid], vv[valid]
    idx = subsample_indices(z.size, max_points, rng)
    z, u, v = z[idx], u[idx], v[idx]
    K = np.asarray(K, dtype=np.float64)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pts = np.column_stack([x, y, z])
    if T_world_cam is not None:
        T = np.asarray(T_world_cam, dtype=np.float64)
        pts = pts @ T[:3, :3].T + T[:3, 3]
    colors = None
    if rgb is not None and rgb.shape[:2] == z_img.shape:
        colors = np.ascontiguousarray(rgb[v, u, :3], dtype=np.uint8)
    return pts.astype(np.float32), colors


# ------------------------------------------------------------- joint states


def joint_state_to_dict(msg: Any) -> dict[str, float]:
    """``sensor_msgs/JointState`` -> ``{name: position}`` [rad, m].

    Names without a position (short ``position`` array) are dropped.
    """
    return {str(n): float(p) for n, p in zip(msg.name, msg.position, strict=False)}


def joint_trajectory_to_waypoints(
    msg: Any, start: Mapping[str, float] | None = None, t0: float = 0.0
) -> tuple[list[dict[str, float]], list[float]]:
    """``trajectory_msgs/JointTrajectory`` -> (joint dicts, times [s]).

    Each waypoint dict starts from ``start`` (joints the trajectory does not
    command keep that value). Times are ``t0 + time_from_start``.
    """
    names = [str(n) for n in msg.joint_names]
    base = dict(start or {})
    waypoints: list[dict[str, float]] = []
    times: list[float] = []
    for pt in msg.points:
        q = dict(base)
        q.update({n: float(p) for n, p in zip(names, pt.positions, strict=False)})
        waypoints.append(q)
        times.append(t0 + stamp_to_sec(pt.time_from_start))
    return waypoints, times


def display_trajectory_to_waypoints(
    msg: Any,
) -> tuple[list[dict[str, float]], list[float]]:
    """``moveit_msgs/DisplayTrajectory`` -> (joint dicts, times [s]).

    Segments (``trajectory[i].joint_trajectory``) are concatenated in time,
    each starting where the previous one ended; waypoints are seeded with
    ``trajectory_start.joint_state`` and then with the previous waypoint.
    """
    start = joint_state_to_dict(msg.trajectory_start.joint_state)
    waypoints: list[dict[str, float]] = []
    times: list[float] = []
    for robot_traj in msg.trajectory:
        seed = waypoints[-1] if waypoints else start
        t0 = times[-1] if times else 0.0
        w, t = joint_trajectory_to_waypoints(robot_traj.joint_trajectory, seed, t0)
        waypoints += w
        times += t
    return waypoints, times


# -------------------------------------------------------------- cage, crossings


def _unit_or(v: NDArray[np.float64], fallback: Sequence[float]) -> NDArray[np.float64]:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 and np.all(np.isfinite(v)) else np.asarray(fallback, float)


def crossing_from_msg(msg: Any) -> tuple[Crossing, bool]:
    """``ctrl_weld_interfaces/Crossing`` -> (``Crossing``, state is UNKNOWN).

    ``STATE_UNKNOWN`` maps to ``OPEN`` (conservative: still needs a decision)
    and is reported in the flag so the twin can mark it. Zero-length
    directions fall back to x / y / z so a sloppy detection still shows.
    """
    state = int(msg.state)
    return (
        Crossing(
            id=int(msg.id),
            bar_ids=(int(msg.bar_ids[0]), int(msg.bar_ids[1])),
            point=_xyz(msg.point),
            dir_a=_unit_or(_xyz(msg.dir_a), (1.0, 0.0, 0.0)),
            dir_b=_unit_or(_xyz(msg.dir_b), (0.0, 1.0, 0.0)),
            normal=_unit_or(_xyz(msg.normal), (0.0, 0.0, 1.0)),
            state=STATE_FROM_MSG.get(state, CrossingState.OPEN),
        ),
        state not in STATE_FROM_MSG,
    )


def crossings_from_msgs(msgs: Sequence[Any]) -> tuple[list[Crossing], set[int]]:
    """Crossing messages -> (crossings, ids whose state is UNKNOWN)."""
    out: list[Crossing] = []
    unknown: set[int] = set()
    for m in msgs:
        c, is_unknown = crossing_from_msg(m)
        out.append(c)
        if is_unknown:
            unknown.add(c.id)
    return out, unknown


def bar_from_msg(msg: Any, default_radius: float = 0.005) -> Bar | None:
    """``ctrl_weld_interfaces/Bar`` -> ``Bar`` (None if it has < 2 points)."""
    pts = [_xyz(p) for p in msg.points]
    if len(pts) < 2:
        return None
    r = float(msg.radius)
    return Bar(
        int(msg.id),
        np.array(pts),
        r if r > 0 and math.isfinite(r) else default_radius,
        str(msg.role) or "bar",
    )


def cage_from_cage_model(
    msg: Any, T_world_frame: Mat4 | None = None
) -> tuple[Cage, set[int]]:
    """``ctrl_weld_interfaces/CageModel`` -> (``Cage``, unknown-state crossing ids).

    Geometry stays in ``header.frame_id``; ``T_world_frame`` becomes
    ``Cage.T_world_cage``.
    """
    bars = [b for b in (bar_from_msg(m) for m in msg.bars) if b is not None]
    crossings, unknown = crossings_from_msgs(msg.crossings)
    T = np.eye(4) if T_world_frame is None else np.asarray(T_world_frame, float)
    return (
        Cage(bars, crossings, T_world_cage=T, meta={"frame_id": msg.header.frame_id}),
        unknown,
    )


def cage_from_crossing_array(
    msg: Any, T_world_frame: Mat4 | None = None, bars: Sequence[Bar] = ()
) -> tuple[Cage, set[int]]:
    """``ctrl_weld_interfaces/CrossingArray`` -> (``Cage`` with crossings only, unknown ids)."""
    crossings, unknown = crossings_from_msgs(msg.crossings)
    T = np.eye(4) if T_world_frame is None else np.asarray(T_world_frame, float)
    return (
        Cage(
            list(bars),
            crossings,
            T_world_cage=T,
            meta={"frame_id": msg.header.frame_id},
        ),
        unknown,
    )


def cage_from_json(text: str) -> Cage:
    """``std_msgs/String`` payload on ``/sim/gt/cage`` (``Cage.to_dict()`` JSON)."""
    return Cage.from_dict(json.loads(text))


# ----------------------------------------------------------------- contacts


@dataclass
class Contact:
    """One sim contact (``/sim/gt/contacts``). Position in world [m]."""

    position: NDArray[np.float64]
    body1: str = ""
    body2: str = ""
    distance: float = 0.0  # signed distance [m], < 0 = penetration
    force: float = 0.0  # normal force magnitude [N] (0 if not given)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.body1}|{self.body2}" if self.body1 or self.body2 else "contact"


_POS_KEYS = ("pos", "position", "point", "p")
_PAIR_KEYS = (("body1", "body2"), ("geom1", "geom2"), ("a", "b"))


def _contact(d: Mapping[str, Any]) -> Contact | None:
    pos = next((d[k] for k in _POS_KEYS if k in d), None)
    if pos is None:
        return None
    p = np.asarray(pos, dtype=np.float64).reshape(-1)
    if p.size != 3 or not np.all(np.isfinite(p)):
        return None
    b1 = b2 = ""
    if "bodies" in d and len(d["bodies"]) >= 2:
        b1, b2 = str(d["bodies"][0]), str(d["bodies"][1])
    else:
        for k1, k2 in _PAIR_KEYS:
            if k1 in d or k2 in d:
                b1, b2 = str(d.get(k1, "")), str(d.get(k2, ""))
                break
    dist = float(d.get("dist", d.get("distance", 0.0)) or 0.0)
    f = d.get("force", d.get("normal_force", 0.0)) or 0.0
    force = float(np.linalg.norm(np.asarray(f, dtype=np.float64)))
    known = {*_POS_KEYS, "bodies", "dist", "distance", "force", "normal_force"}
    known |= {k for pair in _PAIR_KEYS for k in pair}
    meta = {k: v for k, v in d.items() if k not in known}
    return Contact(p, b1, b2, dist, force, meta)


def contacts_from_json(text: str) -> list[Contact]:
    """Parse ``/sim/gt/contacts`` JSON leniently.

    Accepts a list of contact objects or an object with a ``"contacts"`` list.
    Per contact: position under ``pos`` | ``position`` | ``point`` (world, m);
    body names as ``body1``/``body2``, ``geom1``/``geom2`` or ``bodies: [a, b]``;
    optional ``dist`` [m] and ``force`` (scalar or vector) [N]. Entries
    without a usable position are skipped.
    """
    data = json.loads(text) if text.strip() else []
    if isinstance(data, Mapping):
        data = data.get("contacts", [])
    if not isinstance(data, list):
        return []
    return [c for c in (_contact(d) for d in data if isinstance(d, Mapping)) if c]


# ------------------------------------------------------------- point clouds

# sensor_msgs/PointField datatypes -> numpy kind
_POINTFIELD_DTYPES = {
    1: "i1",
    2: "u1",
    3: "i2",
    4: "u2",
    5: "i4",
    6: "u4",
    7: "f4",
    8: "f8",
}


def pointcloud2_to_numpy(
    msg: Any,
    max_points: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.uint8] | None]:
    """``sensor_msgs/PointCloud2`` -> ``(xyz (N, 3) float32, rgb (N, 3) uint8 | None)``.

    Reads ``x``/``y``/``z`` and, if present, a packed ``rgb``/``rgba`` field
    (float32 or uint32, 0x00RRGGBB). Non-finite points are dropped, then at
    most ``max_points`` are kept (random). Frame: ``msg.header.frame_id``.
    """
    fields = {f.name: f for f in msg.fields}
    for name in ("x", "y", "z"):
        if name not in fields:
            raise ValueError(f"PointCloud2 has no {name!r} field")
    order = ">" if msg.is_bigendian else "<"
    names, formats, offsets = [], [], []
    for name in ("x", "y", "z", "rgb", "rgba"):
        f = fields.get(name)
        if f is None or int(f.datatype) not in _POINTFIELD_DTYPES:
            continue
        kind = _POINTFIELD_DTYPES[int(f.datatype)]
        if name in ("rgb", "rgba"):
            kind = "u4"  # packed colour: reinterpret the 4 bytes
        names.append(name)
        formats.append(order + kind)
        offsets.append(int(f.offset))
    point_step = int(msg.point_step)
    dtype = np.dtype(
        {"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step}
    )
    h, w = int(msg.height), int(msg.width)
    raw = _u8(msg.data)
    row_step = int(msg.row_step) or w * point_step
    if raw.size < h * row_step:
        raise ValueError(f"PointCloud2 data has {raw.size} bytes, need {h * row_step}")
    rows = raw[: h * row_step].reshape(h, row_step)[:, : w * point_step]
    cloud = np.ascontiguousarray(rows).view(dtype).reshape(-1)
    xyz = np.column_stack([cloud[n].astype(np.float32) for n in ("x", "y", "z")])
    good = np.all(np.isfinite(xyz), axis=1)
    idx = np.flatnonzero(good)
    idx = idx[subsample_indices(idx.size, max_points, rng)]
    xyz = xyz[idx]
    color_name = "rgb" if "rgb" in names else ("rgba" if "rgba" in names else None)
    colors = None
    if color_name is not None:
        packed = cloud[color_name][idx].astype(np.uint32)
        colors = np.column_stack(
            [(packed >> 16) & 0xFF, (packed >> 8) & 0xFF, packed & 0xFF]
        ).astype(np.uint8)
    return np.ascontiguousarray(xyz), colors


def transform_points(points: NDArray[np.floating], T: Mat4) -> NDArray[np.float32]:
    """Apply a 4x4 transform to ``(N, 3)`` points."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(T, dtype=np.float64)
    return (p @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
