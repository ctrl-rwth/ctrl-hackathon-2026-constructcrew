"""Scene logging for the twin: cage, crossings, clouds, camera, plans, metrics.

All entity paths and colours are defined here (single source of truth, see
``docs/twin.md``). Every function takes an optional ``recording``; without it
Rerun's current default recording is used. Functions with ``time`` set the
``TIMELINE`` (seconds) first; otherwise the recording's current time is used.

Entity layout (frames in brackets)::

    world                       ViewCoordinates RIGHT_HAND_Z_UP  [world = robot base]
    world/robot/...             live robot (RobotLogger)
    world/plan_ghost/...        planned-pose robot ghost (RobotLogger)
    world/cage                  Transform3D T_world_cage         [cage]
    world/cage/bars             Capsules3D per bar segment
    world/cage/tie_wires        LineStrips3D
    world/cage/crossings        Points3D coloured by state, labels "c<id>"
    world/cage/crossing_normals Arrows3D (approach normals)
    world/camera                Transform3D T_world_cam          [camera optical, RDF]
    world/camera/image          Pinhole (K, resolution)
    world/camera/image/rgb      Image
    world/camera/image/depth    DepthImage
    world/cloud                 Points3D, live camera cloud      [world]
    world/scan_cloud            Points3D, fused scan cloud       [world]
    world/cage/crossings_unknown Points3D, crossings whose state is UNKNOWN
    world/plan/<name>           LineStrips3D + Points3D (TCP paths)
    world/clearance             LineStrips3D closest-point segment
    world/gt/cage/...           sim ground-truth cage (same layout as world/cage)
    world/gt/contacts           Points3D, sim contacts (labels "body1|body2")
    world/gt/contact_links      Points3D at the origins of robot links in contact
    metrics/<name>              Scalar time series
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import rerun as rr
from numpy.typing import NDArray

from ctrl_weld.cage.model import Cage, CrossingState
from ctrl_weld.viz.robot import transform3d

# ------------------------------------------------------------- entity paths

TIMELINE = "time"  # seconds (sim or ROS time)
WORLD = "world"
ROBOT = f"{WORLD}/robot"
PLAN_GHOST = f"{WORLD}/plan_ghost"
CAGE = f"{WORLD}/cage"
CAMERA = f"{WORLD}/camera"
CAMERA_IMAGE = f"{CAMERA}/image"
CLOUD = f"{WORLD}/cloud"
SCAN_CLOUD = f"{WORLD}/scan_cloud"
PLAN = f"{WORLD}/plan"
CLEARANCE = f"{WORLD}/clearance"
JOB = f"{CAGE}/job"  # worker workflow plan: one entity per job status
JOB_WORLD = f"{WORLD}/job"  # live job layer (twin), points in the world frame
GT = f"{WORLD}/gt"  # sim ground truth layer (toggle in the viewer or via the node)
GT_CAGE = f"{GT}/cage"
GT_CONTACTS = f"{GT}/contacts"
METRICS = "metrics"

# ------------------------------------------------------------------ palette
# RGB uint8. Crossing state colours are the pitch convention: red = needs a
# weld, yellow = tied, green = welded/done.

Color = tuple[int, int, int]

STATE_COLORS: dict[CrossingState, Color] = {
    CrossingState.OPEN: (230, 40, 40),
    CrossingState.TIED: (245, 200, 20),
    CrossingState.WELDED: (40, 200, 70),
}
COLOR_BAR: Color = (150, 105, 80)  # rusty steel
COLOR_TIE_WIRE: Color = (70, 70, 75)
COLOR_WELD_BEAD: Color = (90, 90, 100)  # dark grey slag/bead
COLOR_CLOUD: Color = (120, 170, 230)
COLOR_PLAN: Color = (40, 140, 255)
COLOR_GHOST: Color = (60, 150, 255)
COLOR_CLEARANCE_OK: Color = (40, 200, 70)
COLOR_CLEARANCE_LOW: Color = (255, 120, 0)
COLOR_UNKNOWN: Color = (170, 80, 220)  # crossing state undecided (purple)
COLOR_CONTACT: Color = (255, 0, 200)  # sim contact (magenta)
# Worker workflow job status (ctrl_weld.job.Status values), same convention:
# red = robot still has to weld, green = welded, yellow = tied by a worker.
JOB_STATUS_COLORS: dict[str, Color] = {
    "planned": (230, 40, 40),  # robot welds (to do)
    "welded": (40, 200, 70),  # robot welded
    "tie_hand": (255, 140, 0),  # workers tie (plan or robot skip; orange)
    "tied": (245, 200, 20),  # a worker tied it
    "untouched": (150, 150, 155),  # left open by the plan (grey)
}

CROSSING_RADIUS = 0.012  # point radius [m] for crossing markers
NORMAL_LENGTH = 0.05  # crossing normal arrow length [m]


def set_time(
    t: float, timeline: str = TIMELINE, recording: rr.RecordingStream | None = None
) -> None:
    """Set the current time [s] on ``timeline``."""
    rr.set_time_seconds(timeline, t, recording=recording)


def _maybe_time(time: float | None, recording: rr.RecordingStream | None) -> None:
    if time is not None:
        set_time(time, recording=recording)


def log_world(recording: rr.RecordingStream | None = None) -> None:
    """Declare the world frame as right-handed, z up (ROS convention)."""
    rr.log(WORLD, rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True, recording=recording)


# --------------------------------------------------------------------- cage


def bar_segments(cage: Cage) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(starts, ends) of all bar polyline segments, (M, 3) each, cage frame."""
    starts = [b.points[:-1] for b in cage.bars]
    ends = [b.points[1:] for b in cage.bars]
    return np.concatenate(starts), np.concatenate(ends)


def capsule_params(
    starts: NDArray[np.float64], ends: NDArray[np.float64]
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Lengths, translations and xyzw quaternions placing capsules (+z) on segments."""
    d = ends - starts
    lengths = np.linalg.norm(d, axis=1)
    u = d / np.maximum(lengths, 1e-12)[:, None]
    z = np.array([0.0, 0.0, 1.0])
    # Quaternion rotating +z onto u: (z x u, 1 + z.u), normalised.
    xyz = np.cross(np.broadcast_to(z, u.shape), u)
    w = 1.0 + u[:, 2]
    quat = np.column_stack([xyz, w])
    flip = w < 1e-9  # u == -z: rotate 180 deg about x
    quat[flip] = [1.0, 0.0, 0.0, 0.0]
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    return (
        lengths.astype(np.float32),
        starts.astype(np.float32),
        quat.astype(np.float32),
    )


def log_cage(
    cage: Cage,
    path: str = CAGE,
    show_states: bool = True,
    *,
    bar_style: str = "capsules",
    static: bool = True,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Log cage geometry (bars, tie wires, weld beads) and crossings.

    ``bar_style``: ``"capsules"`` (shaded ``Capsules3D``) or ``"lines"``
    (``LineStrips3D`` with radii, cheaper). Geometry is static by default;
    crossings are logged with :func:`log_crossing_states` (temporal, so state
    changes can follow). ``show_states=False`` draws crossings in one colour.
    """
    _maybe_time(time, recording)
    rr.log(path, transform3d(cage.T_world_cage), static=static, recording=recording)
    if cage.bars:
        if bar_style == "capsules":
            starts, ends = bar_segments(cage)
            radii = np.concatenate(
                [[b.radius] * (len(b.points) - 1) for b in cage.bars]
            )
            lengths, trans, quats = capsule_params(starts, ends)
            arch: rr.Capsules3D | rr.LineStrips3D = rr.Capsules3D(
                lengths=lengths,
                radii=radii.astype(np.float32),
                translations=trans,
                quaternions=quats,
                colors=COLOR_BAR,
            )
        elif bar_style == "lines":
            arch = rr.LineStrips3D(
                [b.points for b in cage.bars],
                radii=[b.radius for b in cage.bars],
                colors=COLOR_BAR,
            )
        else:
            raise ValueError(f"unknown bar_style {bar_style!r}")
        rr.log(f"{path}/bars", arch, static=static, recording=recording)
    if cage.tie_wires:
        rr.log(
            f"{path}/tie_wires",
            rr.LineStrips3D(
                [t.points for t in cage.tie_wires],
                radii=[t.radius for t in cage.tie_wires],
                colors=COLOR_TIE_WIRE,
            ),
            static=static,
            recording=recording,
        )
    if cage.weld_beads:
        rr.log(
            f"{path}/weld_beads",
            rr.Ellipsoids3D(
                centers=[b.center for b in cage.weld_beads],
                half_sizes=[b.radii for b in cage.weld_beads],
                quaternions=[_matrix_to_quat_xyzw(b.axes) for b in cage.weld_beads],
                colors=COLOR_WELD_BEAD,
                fill_mode=rr.components.FillMode.Solid,
            ),
            static=static,
            recording=recording,
        )
    log_crossing_states(cage, path, show_states=show_states, recording=recording)


def _matrix_to_quat_xyzw(R: NDArray[np.float64]) -> NDArray[np.float32]:
    """Rotation matrix (columns = principal axes) -> Rerun quaternion (xyzw)."""
    from scipy.spatial.transform import Rotation

    return (
        Rotation.from_matrix(np.asarray(R, dtype=np.float64))
        .as_quat()
        .astype(np.float32)
    )


def log_crossing_states(
    cage: Cage,
    path: str = CAGE,
    *,
    show_states: bool = True,
    show_labels: bool = True,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> dict[CrossingState, int]:
    """(Re)log crossing markers + normals with state colours. Returns counts.

    Cheap (one ``Points3D`` + one ``Arrows3D``); call whenever states change.
    """
    _maybe_time(time, recording)
    counts = {s: 0 for s in CrossingState}
    if not cage.crossings:
        return counts
    points = np.array([c.point for c in cage.crossings], dtype=np.float32)
    normals = np.array([c.normal for c in cage.crossings], dtype=np.float32)
    if show_states:
        colors = np.array([STATE_COLORS[c.state] for c in cage.crossings], np.uint8)
    else:
        colors = np.tile(np.array(COLOR_CLOUD, np.uint8), (len(points), 1))
    for c in cage.crossings:
        counts[c.state] += 1
    rr.log(
        f"{path}/crossings",
        rr.Points3D(
            points,
            radii=CROSSING_RADIUS,
            colors=colors,
            labels=[f"c{c.id} {c.state.value}" for c in cage.crossings],
            show_labels=show_labels,
            class_ids=[list(CrossingState).index(c.state) for c in cage.crossings],
        ),
        recording=recording,
    )
    rr.log(
        f"{path}/crossing_normals",
        rr.Arrows3D(
            origins=points, vectors=normals * NORMAL_LENGTH, colors=colors, radii=0.002
        ),
        recording=recording,
    )
    return counts


def log_job_groups(
    groups: dict[str, dict],
    path: str = JOB_WORLD,
    *,
    current_point: NDArray[np.float64] | None = None,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Job crossings per status: ``{status: {points, labels?, normals?}}``.

    One ``Points3D`` per status under ``path/<status>`` (toggle each in the
    viewer), coloured with :data:`JOB_STATUS_COLORS`; normals as arrows for the
    robot's crossings (planned, welded). Statuses without points are cleared.
    """
    _maybe_time(time, recording)
    for status, color in JOB_STATUS_COLORS.items():
        g = groups.get(status) or {}
        pts = np.asarray(g.get("points", []), dtype=np.float32).reshape(-1, 3)
        sub = f"{path}/{status}"
        if not len(pts):
            rr.log(sub, rr.Clear(recursive=True), recording=recording)
            continue
        rr.log(
            sub,
            rr.Points3D(
                pts,
                radii=CROSSING_RADIUS,
                colors=color,
                labels=g.get("labels"),
                show_labels=False,
            ),
            recording=recording,
        )
        normals = g.get("normals")
        if normals is not None and status in ("planned", "welded"):
            rr.log(
                f"{sub}/normals",
                rr.Arrows3D(
                    origins=pts,
                    vectors=np.asarray(normals, np.float32).reshape(-1, 3)
                    * NORMAL_LENGTH,
                    colors=color,
                    radii=0.002,
                ),
                recording=recording,
            )
    if current_point is None:
        rr.log(f"{path}/current", rr.Clear(recursive=False), recording=recording)
    else:
        rr.log(
            f"{path}/current",
            rr.Points3D(
                [current_point], radii=CROSSING_RADIUS * 2.2, colors=COLOR_PLAN
            ),
            recording=recording,
        )


# ------------------------------------------------------------ clouds, camera


def log_point_cloud(
    points: NDArray[np.floating],
    colors: NDArray[np.integer] | Sequence[int] | None = None,
    path: str = CLOUD,
    *,
    radius: float = 0.002,
    static: bool = False,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Log an (N, 3) cloud [m]; ``colors`` (N, 3|4) uint8 or one colour."""
    _maybe_time(time, recording)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    rr.log(
        path,
        rr.Points3D(
            pts, colors=COLOR_CLOUD if colors is None else colors, radii=radius
        ),
        static=static,
        recording=recording,
    )


def log_camera(
    path: str,
    K: NDArray[np.floating] | None,
    width: int,
    height: int,
    T_world_cam: NDArray[np.floating],
    rgb: NDArray[np.uint8] | None = None,
    depth: NDArray[np.floating] | NDArray[np.uint16] | None = None,
    depth_meter: float = 1000.0,
    *,
    image_plane_distance: float = 0.1,
    jpeg_quality: int | None = None,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Log camera pose, frustum and optional images.

    ``T_world_cam`` is the **optical** frame (x right, y down, z forward;
    ROS ``*_optical_frame``). ``K`` is the 3x3 intrinsics (None: keep the last
    Pinhole). ``depth`` in units of ``1/depth_meter`` m (1000: uint16 mm, as on
    ``/camera/aligned_depth_to_color/image_raw``; 1.0: float metres).
    Images go under ``<path>/image`` (the 2D view origin). ``jpeg_quality``
    (1-100) sends ``rgb`` JPEG-compressed (about 10x smaller, for live streams).
    """
    _maybe_time(time, recording)
    rr.log(path, transform3d(np.asarray(T_world_cam, np.float64)), recording=recording)
    image = f"{path}/image"
    if K is not None:
        rr.log(
            image,
            rr.Pinhole(
                image_from_camera=np.asarray(K, np.float32),
                resolution=[width, height],
                image_plane_distance=image_plane_distance,
            ),
            recording=recording,
        )
    if rgb is not None:
        img: rr.Image | rr.EncodedImage = rr.Image(rgb)
        if jpeg_quality:
            img = img.compress(jpeg_quality=int(jpeg_quality))
        rr.log(f"{image}/rgb", img, recording=recording)
    if depth is not None:
        rr.log(
            f"{image}/depth",
            rr.DepthImage(depth, meter=depth_meter),
            recording=recording,
        )


# -------------------------------------------------------------- plans, safety


def log_path(
    points: NDArray[np.floating],
    path: str = f"{PLAN}/tcp",
    *,
    color: Color = COLOR_PLAN,
    radius: float = 0.003,
    show_waypoints: bool = True,
    static: bool = False,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Log a planned TCP path, (N, 3) world points, as a line with waypoints."""
    _maybe_time(time, recording)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    rr.log(
        path,
        rr.LineStrips3D([pts], radii=radius, colors=color),
        static=static,
        recording=recording,
    )
    if show_waypoints:
        rr.log(
            f"{path}/waypoints",
            rr.Points3D(pts, radii=radius * 1.8, colors=color),
            static=static,
            recording=recording,
        )


def log_clearance(
    p_robot: NDArray[np.floating],
    p_obstacle: NDArray[np.floating],
    threshold: float = 0.02,
    path: str = CLEARANCE,
    *,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> float:
    """Draw the closest-point segment robot -> obstacle and log its length.

    The segment is orange below ``threshold`` [m]. Also logs
    ``metrics/clearance_m``. Returns the distance [m].
    """
    _maybe_time(time, recording)
    a = np.asarray(p_robot, np.float64).reshape(3)
    b = np.asarray(p_obstacle, np.float64).reshape(3)
    dist = float(np.linalg.norm(b - a))
    color = COLOR_CLEARANCE_OK if dist >= threshold else COLOR_CLEARANCE_LOW
    rr.log(
        path,
        rr.LineStrips3D(
            [[a, b]], radii=0.0015, colors=color, labels=f"{dist * 1000:.0f} mm"
        ),
        recording=recording,
    )
    log_scalar("clearance_m", dist, recording=recording)
    return dist


# ------------------------------------------------------------------ metrics


def log_scalar(
    name: str,
    value: float,
    *,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Log one metric sample at ``metrics/<name>``."""
    _maybe_time(time, recording)
    rr.log(f"{METRICS}/{name}", rr.Scalar(float(value)), recording=recording)


def log_metrics(
    values: Mapping[str, float],
    *,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Log several metrics at once, e.g. ``{"found": 7, "total": 12}``."""
    _maybe_time(time, recording)
    for name, value in values.items():
        log_scalar(name, value, recording=recording)


def set_metric_style(
    name: str,
    color: Color,
    label: str | None = None,
    width: float = 2.0,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Static line style (colour, legend name) for ``metrics/<name>``."""
    rr.log(
        f"{METRICS}/{name}",
        rr.SeriesLine(color=color, name=label or name, width=width),
        static=True,
        recording=recording,
    )


def log_crossing_counts(
    cage: Cage,
    *,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Log ``metrics/crossings/<state>`` counts (colours match the palette)."""
    _maybe_time(time, recording)
    for state in CrossingState:
        log_scalar(
            f"crossings/{state.value}",
            len(cage.crossings_in(state)),
            recording=recording,
        )


def style_crossing_counts(recording: rr.RecordingStream | None = None) -> None:
    for state, color in STATE_COLORS.items():
        set_metric_style(
            f"crossings/{state.value}", color, state.value, recording=recording
        )


# ------------------------------------------------------- live-twin overlays


def log_unknown_crossings(
    cage: Cage,
    unknown_ids: Sequence[int] | set[int],
    path: str = CAGE,
    *,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> int:
    """Purple ring markers on crossings whose detected state is UNKNOWN.

    Logged at ``<path>/crossings_unknown`` (cage frame); an empty set clears
    it. Returns the number of markers.
    """
    _maybe_time(time, recording)
    ids = set(unknown_ids)
    pts = [c.point for c in cage.crossings if c.id in ids]
    rr.log(
        f"{path}/crossings_unknown",
        rr.Points3D(
            np.array(pts, dtype=np.float32).reshape(-1, 3),
            radii=CROSSING_RADIUS * 1.6,
            colors=COLOR_UNKNOWN,
            labels=[f"c{c.id} unknown" for c in cage.crossings if c.id in ids],
        ),
        recording=recording,
    )
    return len(pts)


def log_contacts(
    points: NDArray[np.floating],
    labels: Sequence[str] = (),
    path: str = GT_CONTACTS,
    *,
    radius: float = 0.008,
    color: Color = COLOR_CONTACT,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Sim contacts as magenta points [m, world]; an empty array clears them."""
    _maybe_time(time, recording)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    rr.log(
        path,
        rr.Points3D(
            pts,
            radii=radius,
            colors=color,
            labels=list(labels) if len(labels) == len(pts) else None,
        ),
        recording=recording,
    )


def clear(
    path: str,
    *,
    recursive: bool = True,
    time: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Clear ``path`` (and children) from ``time`` on, e.g. to hide a layer."""
    _maybe_time(time, recording)
    rr.log(path, rr.Clear(recursive=recursive), recording=recording)
