"""Typed, validated hardware configs: robot, wrist camera, weld head, cell.

YAML lives in ``configs/{robot,camera,weld_head,cell}/<name>.yaml`` (units and
frames are commented there). Loaders take a name or a path and raise
:class:`ConfigError` with the file and key on bad input.

Units: m, rad, kg, s, px. Poses are ``xyz`` [m] + URDF ``rpy`` [rad].
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ctrl_weld.config import config_path, load_config
from ctrl_weld.urdf import matrix_to_rpy, transform

Vec3 = tuple[float, float, float]

# camera_link (x forward, y left, z up) -> *_optical_frame (z forward, x right,
# y down), as in realsense2_description / REP-103.
OPTICAL_RPY: Vec3 = (-math.pi / 2, 0.0, -math.pi / 2)


class ConfigError(ValueError):
    """A hardware config is missing a key or has an invalid value."""


# --------------------------------------------------------------------------- #
# Small validated readers
# --------------------------------------------------------------------------- #
class _Reader:
    """Reads keys from a nested mapping and reports errors with their path."""

    def __init__(self, data: Mapping[str, Any], where: str) -> None:
        self.data = data
        self.where = where

    def _fail(self, key: str, msg: str) -> ConfigError:
        return ConfigError(f"{self.where}: '{key}' {msg}")

    def has(self, key: str) -> bool:
        return key in self.data

    def raw(self, key: str, default: Any = ...) -> Any:
        if key not in self.data:
            if default is ...:
                raise self._fail(key, "is missing")
            return default
        return self.data[key]

    def sub(self, key: str) -> _Reader:
        value = self.raw(key)
        if not isinstance(value, Mapping):
            raise self._fail(key, f"must be a mapping, got {type(value).__name__}")
        return _Reader(value, f"{self.where}.{key}")

    def text(self, key: str, default: Any = ...) -> str:
        value = self.raw(key, default)
        if not isinstance(value, str):
            raise self._fail(key, f"must be a string, got {value!r}")
        return value

    def number(
        self,
        key: str,
        default: Any = ...,
        *,
        positive: bool = False,
        nonnegative: bool = False,
        lo: float | None = None,
        hi: float | None = None,
    ) -> float:
        value = self.raw(key, default)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise self._fail(key, f"must be a number, got {value!r}")
        value = float(value)
        if not math.isfinite(value):
            raise self._fail(key, f"must be finite, got {value}")
        if positive and value <= 0:
            raise self._fail(key, f"must be > 0, got {value}")
        if nonnegative and value < 0:
            raise self._fail(key, f"must be >= 0, got {value}")
        if lo is not None and value < lo:
            raise self._fail(key, f"must be >= {lo}, got {value}")
        if hi is not None and value > hi:
            raise self._fail(key, f"must be <= {hi}, got {value}")
        return value

    def integer(self, key: str, default: Any = ..., *, positive: bool = False) -> int:
        value = self.raw(key, default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise self._fail(key, f"must be an integer, got {value!r}")
        if positive and value <= 0:
            raise self._fail(key, f"must be > 0, got {value}")
        return value

    def prob(self, key: str, default: Any = ...) -> float:
        return self.number(key, default, lo=0.0, hi=1.0)

    def vec(
        self, key: str, n: int, default: Any = ..., *, positive: bool = False
    ) -> tuple[float, ...]:
        value = self.raw(key, default)
        if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != n:
            raise self._fail(key, f"must be a list of {n} numbers, got {value!r}")
        out = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int | float):
                raise self._fail(key, f"must be a list of {n} numbers, got {value!r}")
            if not math.isfinite(float(item)) or (positive and item <= 0):
                raise self._fail(key, f"has an invalid entry {item!r}")
            out.append(float(item))
        return tuple(out)

    def vec3(self, key: str, default: Any = ..., *, positive: bool = False) -> Vec3:
        return self.vec(key, 3, default, positive=positive)  # type: ignore[return-value]

    def per_joint(
        self, key: str, joints: Sequence[str], *, positive: bool = False
    ) -> dict[str, float]:
        """A ``{joint: number}`` mapping that covers exactly ``joints``."""
        sub = self.sub(key)
        names = set(sub.data)
        if names != set(joints):
            missing = sorted(set(joints) - names)
            extra = sorted(names - set(joints))
            raise self._fail(
                key, f"must list every joint: missing {missing}, unknown {extra}"
            )
        return {j: sub.number(j, positive=positive) for j in joints}


def _reader(kind: str, name_or_path: str | Path) -> tuple[_Reader, Path]:
    path = config_path(kind, name_or_path)
    return _Reader(load_config(kind, path), f"{kind} config {str(path)!r}"), path


# --------------------------------------------------------------------------- #
# Shared value types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Pose:
    """Translation [m] + URDF roll-pitch-yaw [rad] of a child in its parent."""

    xyz: Vec3 = (0.0, 0.0, 0.0)
    rpy: Vec3 = (0.0, 0.0, 0.0)

    def matrix(self) -> np.ndarray:
        return transform(self.xyz, self.rpy)

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> Pose:
        matrix = np.asarray(matrix, dtype=float)
        xyz = tuple(float(v) for v in matrix[:3, 3])
        return cls(xyz, matrix_to_rpy(matrix[:3, :3]))  # type: ignore[arg-type]

    @classmethod
    def read(cls, r: _Reader) -> Pose:
        return cls(r.vec3("xyz"), r.vec3("rpy", (0.0, 0.0, 0.0)))


@dataclass(frozen=True)
class Inertial:
    """Rigid-body inertial: mass [kg], centre of mass [m] and inertia [kg m^2].

    ``inertia`` is ``(ixx, iyy, izz, ixy, ixz, iyz)`` about the COM, in the link
    frame axes (URDF ``<inertia>``).
    """

    mass: float
    com: Vec3
    inertia: tuple[float, float, float, float, float, float]

    def __post_init__(self) -> None:
        ixx, iyy, izz = self.inertia[:3]
        if self.mass <= 0 or min(ixx, iyy, izz) <= 0:
            raise ConfigError(f"inertial needs mass > 0 and positive inertia: {self}")
        tol = 1e-12
        if ixx + iyy < izz - tol or iyy + izz < ixx - tol or ixx + izz < iyy - tol:
            raise ConfigError(
                f"inertia violates the triangle inequality: {self.inertia}"
            )

    @classmethod
    def read(cls, r: _Reader) -> Inertial:
        mass = r.number("mass", positive=True)
        com = r.vec3("com")
        raw = r.raw("inertia")
        n = len(raw) if isinstance(raw, Sequence) else 0
        if n not in (3, 6):
            raise ConfigError(
                f"{r.where}: 'inertia' must be [ixx, iyy, izz] or 6 values"
            )
        values = r.vec("inertia", n)
        full = values if n == 6 else (*values, 0.0, 0.0, 0.0)
        return cls(mass, com, full)  # type: ignore[arg-type]

    @classmethod
    def solid_box(
        cls, mass: float, size: Vec3, com: Vec3 = (0.0, 0.0, 0.0)
    ) -> Inertial:
        x, y, z = size
        k = mass / 12.0
        return cls(
            mass,
            com,
            (k * (y * y + z * z), k * (x * x + z * z), k * (x * x + y * y), 0, 0, 0),
        )

    @classmethod
    def solid_cylinder(
        cls, mass: float, radius: float, length: float, com: Vec3 = (0.0, 0.0, 0.0)
    ) -> Inertial:
        """Cylinder with its axis along z."""
        side = mass * (3 * radius * radius + length * length) / 12.0
        return cls(mass, com, (side, side, 0.5 * mass * radius * radius, 0, 0, 0))


# --------------------------------------------------------------------------- #
# Robot
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RobotSimConfig:
    """MuJoCo-only parameters (per joint dicts keyed by joint name)."""

    timestep: float  # s
    gravity_compensation: bool
    kp: dict[str, float]  # N m / rad
    kv: dict[str, float]  # N m s / rad
    damping: dict[str, float]  # N m s / rad
    armature: dict[str, float]  # kg m^2
    inertials: dict[str, Inertial]  # link name -> estimate


@dataclass(frozen=True)
class RobotRealConfig:
    """Real controller connection (ADR-006). The controller sends EGM to us."""

    egm_port: int  # UDP port on this PC that abb_hardware_interface listens on
    rws_ip: str  # OmniCore RWS address (optional, not needed for EGM streaming)
    rws_port: int
    controller_rate: float  # Hz, ros2_control update rate
    # MoveIt joint velocity / acceleration cap on the real robot [rad/s, rad/s^2].
    # Below RAPID's egm_max_speed_dev, so the driver's 5 deg divergence guard
    # never trips, whatever the RViz scaling slider says.
    max_joint_velocity: float
    max_joint_acceleration: float


@dataclass(frozen=True)
class RobotConfig:
    name: str
    description_package: str
    xacro_file: str  # relative to the package share directory
    macro: str
    prefix: str
    joint_names: tuple[str, ...]
    base_frame: str
    flange_frame: str
    tool_mount_frame: str
    controller_name: str
    follow_joint_trajectory_action: str
    mount: Pose  # base_frame in world
    home: dict[str, float]  # rad
    velocity_scaling: float
    acceleration_scaling: float
    max_acceleration: dict[str, float]  # rad/s^2
    sim: RobotSimConfig
    real: RobotRealConfig
    # Joint position window [rad] (min, max) for planning, e.g. so the
    # unmodelled welding cable is not wound up (motion.joint_window_deg).
    joint_window: dict[str, tuple[float, float]] = field(default_factory=dict)
    source: Path | None = field(default=None, compare=False)

    @property
    def home_positions(self) -> tuple[float, ...]:
        """Home joint positions [rad] in ``joint_names`` order."""
        return tuple(self.home[j] for j in self.joint_names)


def load_robot_config(name_or_path: str | Path = "gofa_crb15000_12_127") -> RobotConfig:
    r, path = _reader("robot", name_or_path)
    desc = r.sub("description")
    joints_raw = r.raw("joints")
    if (
        not isinstance(joints_raw, list)
        or not joints_raw
        or not all(isinstance(j, str) for j in joints_raw)
    ):
        raise ConfigError(f"{r.where}: 'joints' must be a non-empty list of names")
    if len(set(joints_raw)) != len(joints_raw):
        raise ConfigError(f"{r.where}: 'joints' has duplicates: {joints_raw}")
    joints = tuple(joints_raw)
    frames = r.sub("frames")
    controller = r.sub("controller")
    motion = r.sub("motion")
    sim = r.sub("sim")
    actuator = sim.sub("actuator")
    joint = sim.sub("joint")
    inertials_r = sim.sub("inertials")
    inertials = {
        link: Inertial.read(inertials_r.sub(link)) for link in inertials_r.data
    }
    action = controller.text("follow_joint_trajectory")
    if not action.startswith("/"):
        raise ConfigError(
            f"{controller.where}: 'follow_joint_trajectory' must be absolute"
        )
    real = r.sub("real")
    gravcomp = sim.raw("gravity_compensation", True)
    if not isinstance(gravcomp, bool):
        raise ConfigError(f"{sim.where}: 'gravity_compensation' must be true/false")
    return RobotConfig(
        name=r.text("name"),
        description_package=desc.text("package"),
        xacro_file=desc.text("xacro_file"),
        macro=desc.text("macro"),
        prefix=desc.text("prefix", ""),
        joint_names=joints,
        base_frame=frames.text("base"),
        flange_frame=frames.text("flange"),
        tool_mount_frame=frames.text("tool_mount"),
        controller_name=controller.text("name"),
        follow_joint_trajectory_action=action,
        mount=Pose.read(r.sub("mount")),
        home=r.per_joint("home", joints),
        velocity_scaling=motion.number("velocity_scaling", lo=1e-3, hi=1.0),
        acceleration_scaling=motion.number("acceleration_scaling", lo=1e-3, hi=1.0),
        max_acceleration=motion.per_joint("max_acceleration", joints, positive=True),
        sim=RobotSimConfig(
            timestep=sim.number("timestep", positive=True),
            gravity_compensation=gravcomp,
            kp=actuator.per_joint("kp", joints, positive=True),
            kv=actuator.per_joint("kv", joints, positive=True),
            damping=joint.per_joint("damping", joints),
            armature=joint.per_joint("armature", joints),
            inertials=inertials,
        ),
        real=RobotRealConfig(
            egm_port=int(real.number("egm_port", lo=1, hi=65535)),
            rws_ip=real.text("rws_ip"),
            rws_port=int(real.number("rws_port", lo=1, hi=65535)),
            controller_rate=real.number("controller_rate", lo=1.0, hi=1000.0),
            max_joint_velocity=real.number("max_joint_velocity", lo=0.01, hi=1.0),
            max_joint_acceleration=real.number(
                "max_joint_acceleration", lo=0.01, hi=2.0
            ),
        ),
        joint_window=_joint_window(motion, joints),
        source=path,
    )


def _joint_window(motion: _Reader, joints: tuple[str, ...]) -> dict:
    raw = motion.raw("joint_window_deg", {}) or {}
    if not isinstance(raw, dict) or set(raw) - set(joints):
        raise ConfigError(
            f"{motion.where}: 'joint_window_deg' must map joints to [min, max]"
        )
    out = {}
    for j, v in raw.items():
        if not (isinstance(v, list) and len(v) == 2 and float(v[0]) < float(v[1])):
            raise ConfigError(
                f"{motion.where}: joint_window_deg.{j} must be [min, max]"
            )
        out[j] = (math.radians(float(v[0])), math.radians(float(v[1])))
    return out


# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StreamIntrinsics:
    """Pinhole intrinsics of one image stream [px]."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    rate_hz: float

    @property
    def K(self) -> np.ndarray:
        """3x3 camera matrix (sensor_msgs/CameraInfo ``k``)."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]
        )

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.width / (2.0 * self.fx)))

    @property
    def vfov_deg(self) -> float:
        """Vertical FOV [deg]; this is MuJoCo's ``fovy`` for a centred camera."""
        return math.degrees(2.0 * math.atan(self.height / (2.0 * self.fy)))

    @classmethod
    def read(cls, r: _Reader) -> StreamIntrinsics:
        width = r.integer("width", positive=True)
        height = r.integer("height", positive=True)
        if r.has("fx"):
            fx = r.number("fx", positive=True)
            fy = r.number("fy", fx, positive=True)
        elif r.has("hfov_deg"):
            hfov = r.number("hfov_deg", lo=1.0, hi=179.0)
            fx = (width / 2.0) / math.tan(math.radians(hfov) / 2.0)
            if r.has("vfov_deg"):
                vfov = r.number("vfov_deg", lo=1.0, hi=179.0)
                fy = (height / 2.0) / math.tan(math.radians(vfov) / 2.0)
            else:
                fy = fx  # square pixels
        else:
            raise ConfigError(
                f"{r.where}: give either 'fx' (+ fy, cx, cy) or 'hfov_deg'"
            )
        return cls(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=r.number("cx", width / 2.0),
            cy=r.number("cy", height / 2.0),
            rate_hz=r.number("rate_hz", positive=True),
        )


@dataclass(frozen=True)
class DepthNoiseModel:
    """Parameters of the simulated depth noise (applied by the sim renderer).

    Axial noise is ``sigma(z) = a + b z^2`` [m]; see the camera YAML for sources.
    """

    a: float  # m
    b: float  # 1/m
    lateral_px: float  # px
    edge_jump: float  # m
    edge_width_px: int  # px
    edge_dropout_prob: float
    flying_pixel_prob: float
    random_dropout_prob: float
    thin_width_px: int  # px
    thin_dropout_prob: float
    invalid_value: float  # m

    def sigma(self, z: float | np.ndarray) -> float | np.ndarray:
        """Axial depth standard deviation [m] at depth ``z`` [m]."""
        out = self.a + self.b * np.square(z)
        return float(out) if np.ndim(out) == 0 else out

    @classmethod
    def read(cls, r: _Reader) -> DepthNoiseModel:
        axial = r.sub("axial")
        edge = r.sub("edge")
        dropout = r.sub("dropout")
        return cls(
            a=axial.number("a", nonnegative=True),
            b=axial.number("b", nonnegative=True),
            lateral_px=r.number("lateral_px", 0.0, nonnegative=True),
            edge_jump=edge.number("jump", positive=True),
            edge_width_px=edge.integer("width_px"),
            edge_dropout_prob=edge.prob("dropout_prob"),
            flying_pixel_prob=edge.prob("flying_pixel_prob"),
            random_dropout_prob=dropout.prob("random_prob"),
            thin_width_px=dropout.integer("thin_width_px"),
            thin_dropout_prob=dropout.prob("thin_prob"),
            invalid_value=r.number("invalid_value", 0.0),
        )


@dataclass(frozen=True)
class CameraConfig:
    name: str
    model: str
    color: StreamIntrinsics  # colour stream; aligned depth uses these intrinsics
    depth: StreamIntrinsics  # native depth stream
    depth_unit: float  # m per 16-bit count of the native stream
    min_range: float  # m
    max_range: float  # m
    optimal_range: tuple[float, float]  # m
    noise: DepthNoiseModel
    mount_parent: str  # usually the robot tool mount (tool0)
    mount: Pose  # camera_link in mount_parent
    color_offset: Vec3  # camera_link -> camera_color_frame [m]
    body_size: Vec3  # m, along camera_link x, y, z
    body_center: Vec3  # m, in camera_link
    source: Path | None = field(default=None, compare=False)

    @property
    def K(self) -> np.ndarray:
        """Colour (= aligned depth) camera matrix."""
        return self.color.K

    @property
    def fovy_deg(self) -> float:
        """Vertical FOV of the colour stream [deg] (MuJoCo camera ``fovy``)."""
        return self.color.vfov_deg

    def depth_sigma(self, z: float | np.ndarray) -> float | np.ndarray:
        """Axial depth noise std [m] at depth ``z`` [m]."""
        return self.noise.sigma(z)

    def optical_in_link(self) -> np.ndarray:
        """camera_link -> camera_color_optical_frame (4x4)."""
        return transform(self.color_offset, OPTICAL_RPY)

    def optical_in_parent(self) -> np.ndarray:
        """mount_parent (tool0) -> camera_color_optical_frame (4x4)."""
        return self.mount.matrix() @ self.optical_in_link()


def camera_link_pose_from_optical(
    parent_T_optical: np.ndarray, color_offset: Vec3 = (0.0, 0.0, 0.0)
) -> Pose:
    """Convert a hand-eye result (parent -> colour optical frame, 4x4) into the
    ``mount`` pose of camera_link that the camera YAML expects."""
    link_T_optical = transform(color_offset, OPTICAL_RPY)
    return Pose.from_matrix(
        np.asarray(parent_T_optical) @ np.linalg.inv(link_T_optical)
    )


def load_camera_config(name_or_path: str | Path = "d405") -> CameraConfig:
    r, path = _reader("camera", name_or_path)
    rng = r.sub("range")
    mount = r.sub("mount")
    body = r.sub("body")
    min_range = rng.number("min", positive=True)
    max_range = rng.number("max", positive=True)
    if max_range <= min_range:
        raise ConfigError(f"{rng.where}: 'max' must be > 'min'")
    optimal = rng.vec("optimal", 2, positive=True)
    if not min_range <= optimal[0] <= optimal[1] <= max_range:
        raise ConfigError(f"{rng.where}: 'optimal' must lie within [min, max]")
    return CameraConfig(
        name=r.text("name"),
        model=r.text("model", ""),
        color=StreamIntrinsics.read(r.sub("color")),
        depth=StreamIntrinsics.read(r.sub("depth")),
        depth_unit=r.sub("depth").number("depth_unit", positive=True),
        min_range=min_range,
        max_range=max_range,
        optimal_range=optimal,  # type: ignore[arg-type]
        noise=DepthNoiseModel.read(r.sub("noise")),
        mount_parent=mount.text("parent"),
        mount=Pose.read(mount),
        color_offset=r.sub("optical").vec3("color_xyz"),
        body_size=body.vec3("size", positive=True),
        body_center=body.vec3("center"),
        source=path,
    )


# --------------------------------------------------------------------------- #
# Weld head
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CylinderPart:
    diameter: float  # m
    length: float  # m (along the part's z axis)

    @classmethod
    def read(cls, r: _Reader, length_key: str = "length") -> CylinderPart:
        return cls(
            diameter=r.number("diameter", positive=True),
            length=r.number(length_key, positive=True),
        )


@dataclass(frozen=True)
class BoxPart:
    size: Vec3  # m, edge lengths along the parent axes
    xyz: Vec3  # m, centre in the parent (tool0)

    @classmethod
    def read(cls, r: _Reader) -> BoxPart:
        return cls(size=r.vec3("size", positive=True), xyz=r.vec3("xyz"))


@dataclass(frozen=True)
class AdapterPart:
    """Flange adapter: steel ring on the flange + aluminium disc, coaxial with tool0."""

    diameter: float  # m, aluminium disc
    thickness: float  # m, ring + disc along tool0 z
    ring_diameter: float  # m
    ring_thickness: float  # m

    @property
    def length(self) -> float:
        return self.thickness

    @classmethod
    def read(cls, r: _Reader) -> AdapterPart:
        diameter = r.number("diameter", positive=True)
        thickness = r.number("thickness", positive=True)
        ring_t = r.number("ring_thickness", thickness / 2.0, positive=True)
        if ring_t >= thickness:
            raise ConfigError(f"{r.where}: 'ring_thickness' must be < 'thickness'")
        return cls(
            diameter=diameter,
            thickness=thickness,
            ring_diameter=r.number("ring_diameter", diameter, positive=True),
            ring_thickness=ring_t,
        )


@dataclass(frozen=True)
class TorchBodyPart:
    """Straight torch body along tool0 z: rear part, knurled connector, front taper.

    The collision cylinder uses ``diameter`` over the whole ``length``."""

    diameter: float  # m, knurled connector (largest)
    length: float  # m, adapter face -> neck start
    rear_diameter: float  # m
    connector_length: float  # m
    front_diameter: float  # m
    front_length: float  # m

    @property
    def rear_length(self) -> float:
        return max(self.length - self.connector_length - self.front_length, 0.0)

    @classmethod
    def read(cls, r: _Reader, length: float | None = None) -> TorchBodyPart:
        diameter = r.number("diameter", positive=True)
        return cls(
            diameter=diameter,
            length=r.number("length", positive=True) if length is None else length,
            rear_diameter=r.number("rear_diameter", diameter, positive=True),
            connector_length=r.number("connector_length", 0.0, nonnegative=True),
            front_diameter=r.number("front_diameter", diameter, positive=True),
            front_length=r.number("front_length", 0.0, nonnegative=True),
        )


@dataclass(frozen=True)
class NeckPart:
    """Swan neck: straight lead along tool0 z, an arc of ``bend_radius`` (bend angle
    = ``WeldHeadConfig.neck_angle``), then a straight part along the nozzle axis."""

    diameter: float  # m
    straight_length: float  # m, after the bend
    lead_length: float = 0.0  # m, before the bend
    bend_radius: float = 0.0  # m, centre line; 0 = sharp kink
    bend_segments: int = 4  # cylinder chords for the arc

    @classmethod
    def read(cls, r: _Reader) -> NeckPart:
        return cls(
            diameter=r.number("diameter", positive=True),
            straight_length=r.number("straight_length", positive=True),
            lead_length=r.number("lead_length", 0.0, nonnegative=True),
            bend_radius=r.number("bend_radius", 0.0, nonnegative=True),
            bend_segments=r.integer("bend_segments", 4, positive=True),
        )

    def nozzle_offset(self, angle: float) -> np.ndarray:
        """Neck base frame -> start of the nozzle (4x4); the bend is about +y."""
        s, c = math.sin(angle), math.cos(angle)
        r, ls = self.bend_radius, self.straight_length
        xyz = (r * (1 - c) + ls * s, 0.0, self.lead_length + r * s + ls * c)
        return transform(xyz, (0.0, angle, 0.0))


@dataclass(frozen=True)
class TorchBracketPart:
    """Aluminium clamp bracket (adapter -> torch): three boxes in tool0."""

    base: BoxPart
    arm: BoxPart
    clamp: BoxPart

    @property
    def boxes(self) -> tuple[BoxPart, BoxPart, BoxPart]:
        return (self.base, self.arm, self.clamp)

    @classmethod
    def read(cls, r: _Reader) -> TorchBracketPart:
        return cls(
            base=BoxPart.read(r.sub("base")),
            arm=BoxPart.read(r.sub("arm")),
            clamp=BoxPart.read(r.sub("clamp")),
        )


@dataclass(frozen=True)
class WeldHeadConfig:
    name: str
    adapter: AdapterPart
    body: TorchBodyPart
    neck: NeckPart
    neck_angle: float  # rad, bend angle = angle of the nozzle axis from tool0 z
    nozzle: CylinderPart
    wire_stickout: float  # m
    cable_box: BoxPart
    camera_bracket: BoxPart
    torch_bracket: TorchBracketPart
    collision_margin: float  # m
    nozzle_tip_margin: float  # m
    # Whole payload (head incl. camera) in tool0 axes: tooldata tload. The only
    # mass of the tool links in URDF / MuJoCo (on ``weld_adapter``, frame = tool0).
    load: Inertial
    body_xy: tuple[float, float] = (0.0, 0.0)  # m, torch body axis in tool0
    neck_rpy: Vec3 = (0.0, 0.0, 0.0)  # rad, neck base frame in tool0 (z = tool0 z)
    tcp_rpy: Vec3 = (0.0, 0.0, 0.0)  # rad, weld_tcp in the torch_nozzle frame
    tcp: np.ndarray | None = field(default=None, compare=False)  # tooldata, 4x4
    source: Path | None = field(default=None, compare=False)

    def neck_base_in_mount(self) -> np.ndarray:
        """tool0 -> start of the neck (end of the body; z along tool0 z, bend
        toward +x about y)."""
        return transform(
            (
                self.body_xy[0],
                self.body_xy[1],
                self.adapter.thickness + self.body.length,
            ),
            self.neck_rpy,
        )

    def nozzle_base_in_mount(self) -> np.ndarray:
        """tool0 -> start of the gas nozzle (z along the nozzle axis)."""
        return self.neck_base_in_mount() @ self.neck.nozzle_offset(self.neck_angle)

    def tcp_in_mount(self) -> np.ndarray:
        """tool0 -> weld_tcp (4x4). See the YAML / ADR-005 for the convention."""
        along = self.nozzle.length + self.wire_stickout
        return self.nozzle_base_in_mount() @ transform((0.0, 0.0, along), self.tcp_rpy)


def _quat_matrix(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def load_weld_head_config(name_or_path: str | Path = "dummy_torch") -> WeldHeadConfig:
    r, path = _reader("weld_head", name_or_path)
    neck_r = r.sub("neck")
    collision = r.sub("collision")
    adapter = AdapterPart.read(r.sub("adapter"))
    neck = NeckPart.read(neck_r)
    nozzle = CylinderPart.read(r.sub("nozzle"))
    stickout = r.number("wire_stickout", nonnegative=True)
    body_r = r.sub("body")
    cable_r = r.sub("cable_box")
    load_r = r.sub("load")
    load = Inertial(
        load_r.number("mass", positive=True),
        load_r.vec3("cog"),
        (*load_r.vec3("inertia", positive=True), 0.0, 0.0, 0.0),  # type: ignore[arg-type]
    )
    tcp = None
    neck_rpy: Vec3 = (0.0, 0.0, 0.0)
    tcp_rpy: Vec3 = (0.0, 0.0, 0.0)
    if r.has("tcp"):
        # The TCP is authoritative (robot controller tooldata). Stick-out, nozzle,
        # straight neck, bend and lead run back from it; the body drops straight
        # (along tool0 z) from the adapter to the start of the neck.
        t = r.sub("tcp")
        q = np.asarray(t.vec("quat_wxyz", 4), dtype=float)
        if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
            raise ConfigError(f"{t.where}: 'quat_wxyz' must be a non-zero quaternion")
        rot = _quat_matrix(q)
        tcp = np.eye(4)
        tcp[:3, :3], tcp[:3, 3] = rot, t.vec3("xyz")
        zt = rot[:, 2]
        angle = math.acos(float(np.clip(zt[2], -1.0, 1.0)))
        # Neck base frame: z = tool0 z, y = bend axis (tool0 z x nozzle axis).
        axis = np.cross([0.0, 0.0, 1.0], zt)
        if np.linalg.norm(axis) < 1e-9:
            axis = np.array([0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        neck_rot = np.column_stack([np.cross(axis, [0.0, 0.0, 1.0]), axis, [0, 0, 1]])
        neck_rpy = matrix_to_rpy(neck_rot)
        offset = neck.nozzle_offset(angle)
        nozzle_rot = neck_rot @ offset[:3, :3]
        tcp_rpy = matrix_to_rpy(nozzle_rot.T @ rot)
        nozzle_base = tcp[:3, 3] - (nozzle.length + stickout) * zt
        base = nozzle_base - neck_rot @ offset[:3, 3]
        body_len = float(base[2] - adapter.thickness)
        if body_len <= 0:
            raise ConfigError(
                f"{t.where}: neck + nozzle + stick-out reach behind the adapter "
                f"(body length {body_len:.3f} m); shorten the neck"
            )
        body = TorchBodyPart.read(body_r, length=body_len)
        body_xy = (float(base[0]), float(base[1]))
    else:
        body = TorchBodyPart.read(body_r)
        body_xy = (0.0, 0.0)
        angle = math.radians(neck_r.number("angle_deg", lo=0.0, hi=90.0))
    return WeldHeadConfig(
        name=r.text("name"),
        adapter=adapter,
        body=body,
        neck=neck,
        neck_angle=angle,
        nozzle=nozzle,
        wire_stickout=stickout,
        cable_box=BoxPart.read(cable_r),
        camera_bracket=BoxPart.read(r.sub("camera_bracket")),
        torch_bracket=TorchBracketPart.read(r.sub("torch_bracket")),
        collision_margin=collision.number("margin", nonnegative=True),
        nozzle_tip_margin=collision.number("nozzle_tip_margin", 0.0, nonnegative=True),
        load=load,
        body_xy=body_xy,
        neck_rpy=tuple(float(v) for v in neck_rpy),  # type: ignore[arg-type]
        tcp_rpy=tuple(float(v) for v in tcp_rpy),  # type: ignore[arg-type]
        tcp=tcp,
        source=path,
    )


# --------------------------------------------------------------------------- #
# Cell (static environment)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StandBraceConfig:
    """Diagonal brace from a column face (+-y) down onto the H crossbar [m]."""

    run: float  # horizontal run from the column face along the crossbar
    rise: float  # height above the crossbar top
    profile: float  # square section


@dataclass(frozen=True)
class StandBaseConfig:
    """H-shaped base on casters: two rails along x (at +-y), one crossbar along y.

    All sizes in m, in the stand frame (origin on the floor under base_link).
    """

    profile: tuple[float, float]  # rail / crossbar cross-section: width, height
    height: float  # underside of the rails above the floor (caster height)
    rail_front: float  # rail end in +x from the column axis
    rail_back: float  # rail end in -x from the column axis
    rail_spacing: float  # y distance between the rail centre lines
    caster_diameter: float
    caster_width: float
    brace: StandBraceConfig | None = None  # None = no braces

    @property
    def top_z(self) -> float:
        """Top of the rails / crossbar above the floor [m]."""
        return self.height + self.profile[1]


@dataclass(frozen=True)
class StandConfig:
    """Movable robot stand (URDF link ``stand``, see :mod:`ctrl_weld.cell`).

    Stand frame: origin on the floor directly under ``base_link``, axes parallel
    to ``world``; ``world`` (robot base mounting face = stand top) is at
    z = ``height`` in it. All sizes in m.
    """

    height: float  # floor -> stand top (robot base mounting face)
    column: tuple[float, float]  # square column along x, y
    top_plate: Vec3 | None = None  # plate x, y, z; top flush with the stand top
    base: StandBaseConfig | None = None  # None = column down to the floor

    @property
    def column_bottom(self) -> float:
        """Column bottom above the floor: top of the H base, else 0 [m]."""
        return self.base.top_z if self.base is not None else 0.0


@dataclass(frozen=True)
class CageSupportConfig:
    """Cage on sawhorses; the pose moves cage and sawhorses together.

    Support frame: origin at the centre of the cage footprint on top of the
    sawhorse beams (= cage frame origin, z = 0 at the underside of the bars),
    x along the cage's long side, z up. ``xyz`` [m] + ``yaw`` [rad] place it in
    ``world``; the sawhorse legs reach down to the floor.
    """

    xyz: Vec3
    yaw: float
    positions: tuple[float, ...]  # sawhorse centres along support x [m]
    beam: Vec3  # top beam: length (along support y), width (x), height (z) [m]
    leg: tuple[float, float]  # leg section: along support x, along y [m]
    leg_inset: float  # leg top from the beam end, along the beam [m]
    leg_spread: tuple[
        float, float
    ]  # foot offset from leg top: across (x), along (y) [m]

    def matrix(self) -> np.ndarray:
        return transform(self.xyz, (0.0, 0.0, self.yaw))


@dataclass(frozen=True)
class CellConfig:
    name: str
    stand: StandConfig
    source: Path | None = field(default=None, compare=False)
    cage_support: CageSupportConfig | None = None  # None = cage at its own placement

    @property
    def floor_z(self) -> float:
        """World z of the floor = stand origin [m]."""
        return -self.stand.height

    @property
    def stand_xyz(self) -> Vec3:
        """Stand frame origin in ``world`` (``world-stand`` joint) [m]."""
        return (0.0, 0.0, self.floor_z)


def _read_stand(r: _Reader) -> StandConfig:
    height = r.number("height", positive=True)
    base = None
    if r.has("base"):
        b = r.sub("base")
        rails, caster = b.sub("rails"), b.sub("caster")
        brace = None
        if b.has("brace"):
            br = b.sub("brace")
            brace = StandBraceConfig(
                run=br.number("run", positive=True),
                rise=br.number("rise", positive=True),
                profile=br.number("profile", positive=True),
            )
        base = StandBaseConfig(
            profile=b.vec("profile", 2, positive=True),  # type: ignore[arg-type]
            height=b.number("height", nonnegative=True),
            rail_front=rails.number("front", positive=True),
            rail_back=rails.number("back", positive=True),
            rail_spacing=rails.number("spacing", positive=True),
            caster_diameter=caster.number("diameter", positive=True),
            caster_width=caster.number("width", positive=True),
            brace=brace,
        )
    out = StandConfig(
        height=height,
        column=r.sub("column").vec("size", 2, positive=True),  # type: ignore[arg-type]
        top_plate=(
            r.sub("top_plate").vec3("size", positive=True)
            if r.has("top_plate")
            else None
        ),
        base=base,
    )
    plate_t = out.top_plate[2] if out.top_plate is not None else 0.0
    if out.column_bottom + plate_t >= height:
        raise r._fail("height", "must be above the H base + top plate")
    if base is not None and base.rail_spacing <= out.column[1] + base.profile[0]:
        raise (
            r.sub("base")
            .sub("rails")
            ._fail(
                "spacing", "rails must clear the column (spacing > column + profile)"
            )
        )
    if base is not None and base.brace is not None:
        free = (base.rail_spacing - base.profile[0] - out.column[1]) / 2.0
        if base.brace.run > free:
            raise (
                r.sub("base")
                .sub("brace")
                ._fail(
                    "run",
                    f"must fit on the crossbar beside the column (<= {free:.3f} m)",
                )
            )
    return out


def _read_cage_support(r: _Reader, floor_z: float) -> CageSupportConfig:
    horse = r.sub("sawhorse")
    raw = horse.raw("positions")
    if not isinstance(raw, Sequence) or isinstance(raw, str) or not raw:
        raise horse._fail("positions", "must be a non-empty list of numbers")
    positions = horse.vec("positions", len(raw))
    out = CageSupportConfig(
        xyz=r.vec3("xyz"),
        yaw=r.number("yaw", 0.0),
        positions=positions,
        beam=horse.vec3("beam", positive=True),
        leg=horse.vec("leg", 2, positive=True),  # type: ignore[arg-type]
        leg_inset=horse.number("leg_inset", nonnegative=True),
        leg_spread=horse.vec("leg_spread", 2),  # type: ignore[arg-type]
    )
    if out.xyz[2] - out.beam[2] <= floor_z + 0.05:
        raise r._fail("xyz", f"support top z {out.xyz[2]} too close to the floor")
    if 2 * out.leg_inset >= out.beam[0]:
        raise horse._fail("leg_inset", "must be less than half the beam length")
    return out


def load_cell_config(name_or_path: str | Path = "default") -> CellConfig:
    r, path = _reader("cell", name_or_path)
    stand = _read_stand(r.sub("stand"))
    return CellConfig(
        name=r.text("name"),
        stand=stand,
        source=path,
        cage_support=(
            _read_cage_support(r.sub("cage_support"), -stand.height)
            if r.has("cage_support")
            else None
        ),
    )


__all__ = [
    "OPTICAL_RPY",
    "AdapterPart",
    "BoxPart",
    "CageSupportConfig",
    "CameraConfig",
    "CellConfig",
    "ConfigError",
    "CylinderPart",
    "DepthNoiseModel",
    "Inertial",
    "NeckPart",
    "Pose",
    "RobotConfig",
    "RobotSimConfig",
    "StandBaseConfig",
    "StandBraceConfig",
    "StandConfig",
    "StreamIntrinsics",
    "TorchBodyPart",
    "TorchBracketPart",
    "WeldHeadConfig",
    "camera_link_pose_from_optical",
    "load_camera_config",
    "load_cell_config",
    "load_robot_config",
    "load_weld_head_config",
]
