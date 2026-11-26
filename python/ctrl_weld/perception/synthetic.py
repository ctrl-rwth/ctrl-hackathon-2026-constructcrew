"""Virtual depth camera for perception development, independent of MuJoCo.

Raycasts (Open3D ``RaycastingScene``) against the debug mesh of a cage
(:func:`ctrl_weld.cage.mesh.cage_mesh`) plus an optional table plane and applies
a stereo-like depth noise model. The MuJoCo sim produces the same kind of
frames later; perception only consumes :class:`Frame` (depth, K, pose).

Conventions
-----------
* Units: metres, radians. Depth images are float32 **z-depth** [m] along the
  optical axis (not range); 0 marks an invalid pixel.
* Camera frame: optical, RDF (x right, y down, z forward), as ROS
  ``*_optical_frame``. ``T_world_cam`` maps camera-frame points to world.
* World = robot base frame (cage placed by ``Cage.T_world_cage``).

Noise model (defaults roughly Intel RealSense D405 at 1280x720)
---------------------------------------------------------------
The D405 is a short-baseline (18 mm) passive/active stereo camera, best at
7-50 cm. Stereo depth RMS error grows as ``z^2 * subpixel / (f * baseline)``;
with f ~ 650 px and a subpixel accuracy of ~0.08 px that is b ~ 0.0068 1/m, i.e.
sigma ~ 0.8 mm at 35 cm, plus a floor a ~ 0.2 mm. These are assumptions from
the datasheet trend, not measurements. Effects modelled, in order:

1. axial Gaussian noise sigma(z) = a + b z^2 (along the ray: z is perturbed and
   the pixel kept), inflated at grazing incidence by 1/max(cos, 0.3)^0.5;
2. flying pixels: pixels at depth discontinuities (|dz| > ``edge_dz`` to a
   4-neighbour) are moved, with ``flying_prob``, to a random depth between
   their own and the neighbour's (mixed-pixel interpolation);
3. dropout: at depth edges (``edge_drop``), at grazing incidence (ramping from
   ``grazing_start_deg`` to ``grazing_end_deg`` up to ``grazing_max_drop``), on
   thin structures whose projected width is below a few pixels (stereo block
   matching loses them; tie wire at 35 cm is ~2.6 px wide at 1280x720), and
   random speckle (``speckle_drop``);
4. depth range clipping to ``[min_depth, max_depth]`` and quantisation to
   ``depth_unit`` (D405 default depth unit 0.1 mm).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import open3d as o3d
import trimesh
from numpy.typing import NDArray

from ctrl_weld.cage.mesh import cage_mesh
from ctrl_weld.cage.model import Cage
from ctrl_weld.geometry import transform_points, unit

# --- per-pixel labels (simulation ground truth, for debugging/metrics only) --

LABEL_NONE = -1  # no hit / invalid
LABEL_TABLE = -2  # support plane
LABEL_TIE_BASE = 100_000  # tie wire at crossing c: LABEL_TIE_BASE + c
LABEL_BEAD_BASE = 200_000  # weld bead at crossing c: LABEL_BEAD_BASE + c
# Bars use their own id (0 <= id < LABEL_TIE_BASE).


def label_kind(label: int) -> tuple[str, int]:
    """Decode a pixel label into ``(kind, id)``; kind in none/table/bar/tie/bead."""
    if label == LABEL_NONE:
        return "none", -1
    if label == LABEL_TABLE:
        return "table", -1
    if label >= LABEL_BEAD_BASE:
        return "bead", label - LABEL_BEAD_BASE
    if label >= LABEL_TIE_BASE:
        return "tie", label - LABEL_TIE_BASE
    return "bar", label


# --- camera -------------------------------------------------------------------


@dataclass(frozen=True)
class CameraModel:
    """Pinhole depth camera: intrinsics ``K`` [px], resolution, depth range [m]."""

    K: NDArray[np.float64]
    width: int
    height: int
    min_depth: float = 0.07  # [m] D405 minimum depth (~7 cm)
    max_depth: float = 0.6  # [m] D405 is specified to 50 cm; noisy beyond

    @classmethod
    def d405(cls, scale: float = 1.0, **kw: Any) -> CameraModel:
        """D405-like camera at 1280x720 (fx = fy = 650 px, ~89x58 deg FOV),
        optionally scaled (``scale=0.5`` -> 640x360 with K halved)."""
        K = np.array([[650.0, 0.0, 639.5], [0.0, 650.0, 359.5], [0.0, 0.0, 1.0]])
        return cls(K, 1280, 720, **kw).scaled(scale)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CameraModel:
        """From ``{fx, fy, cx, cy, width, height, min_depth, max_depth}`` or
        ``{preset: d405, scale: s}``."""
        if d.get("preset", "d405") == "d405" and "fx" not in d:
            extra = {k: d[k] for k in ("min_depth", "max_depth") if k in d}
            return cls.d405(float(d.get("scale", 1.0)), **extra)
        K = np.array(
            [[d["fx"], 0.0, d["cx"]], [0.0, d["fy"], d["cy"]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return cls(
            K,
            int(d["width"]),
            int(d["height"]),
            float(d.get("min_depth", 0.07)),
            float(d.get("max_depth", 0.6)),
        )

    def scaled(self, scale: float) -> CameraModel:
        """Same camera at a different resolution (pixel-centre convention)."""
        if scale == 1.0:
            return self
        w, h = round(self.width * scale), round(self.height * scale)
        sx, sy = w / self.width, h / self.height
        K = self.K.copy()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
        return replace(self, K=K, width=w, height=h)

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def fov_deg(self) -> tuple[float, float]:
        """Horizontal and vertical field of view [deg]."""
        return (
            float(np.degrees(2 * np.arctan(self.width / (2 * self.fx)))),
            float(np.degrees(2 * np.arctan(self.height / (2 * self.fy)))),
        )

    def pixel_rays(self) -> NDArray[np.float64]:
        """(h, w, 3) camera-frame ray directions with z = 1 (pixel centres)."""
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        x = (u - self.K[0, 2]) / self.K[0, 0]
        y = (v - self.K[1, 2]) / self.K[1, 1]
        return np.stack([x, y, np.ones_like(x)], axis=-1)


def backproject(
    depth: NDArray[np.floating],
    K: NDArray[np.float64],
    T_world_cam: NDArray[np.float64] | None = None,
    stride: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Valid pixels of a z-depth image [m] to points (camera or world frame).

    Returns ``(points (N, 3), flat pixel indices (N,))`` into the full image.
    """
    h, w = depth.shape
    vs, us = np.arange(0, h, stride), np.arange(0, w, stride)
    d = np.asarray(depth)[::stride, ::stride]
    valid = np.isfinite(d) & (d > 0)
    vv, uu = np.nonzero(valid)
    z = d[vv, uu].astype(np.float64)
    u, v = us[uu], vs[vv]
    pts = np.column_stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    if T_world_cam is not None:
        pts = transform_points(T_world_cam, pts)
    return pts, v * w + u


def project(
    points_cam: NDArray[np.floating], K: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Camera-frame points (N, 3) to pixel coordinates (N, 2) ``(u, v)``."""
    p = np.asarray(points_cam, dtype=np.float64).reshape(-1, 3)
    uvw = p @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


def look_at(
    eye: NDArray[np.floating],
    target: NDArray[np.floating],
    up: Sequence[float] | NDArray[np.floating] = (0.0, 0.0, 1.0),
) -> NDArray[np.float64]:
    """``T_world_cam`` of an optical (RDF) camera at ``eye`` looking at ``target``.

    Image "up" (-y) follows ``up`` projected onto the image plane; when the view
    is (nearly) parallel to ``up`` pass another hint.
    """
    eye_, tgt = np.asarray(eye, float), np.asarray(target, float)
    z = unit(tgt - eye_)
    y = -np.asarray(up, float)
    y = y - (y @ z) * z
    if np.linalg.norm(y) < 1e-6:
        raise ValueError("view direction parallel to the up hint")
    y = unit(y)
    x = np.cross(y, z)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye_
    return T


# --- noise --------------------------------------------------------------------


@dataclass(frozen=True)
class NoiseModel:
    """Depth noise parameters (see module docstring). ``NoiseModel.none()``
    gives exact depth (still range-clipped)."""

    sigma_a: float = 0.0002  # [m] axial noise floor
    sigma_b: float = 0.0068  # [1/m] axial noise growth, sigma = a + b z^2
    grazing_start_deg: float = 65.0  # [deg] incidence where grazing dropout starts
    grazing_end_deg: float = 85.0  # [deg] incidence of maximum grazing dropout
    grazing_max_drop: float = 0.9  # [-] dropout probability at grazing_end_deg
    edge_dz: float = 0.008  # [m] depth jump to a 4-neighbour that marks an edge
    edge_drop: float = 0.3  # [-] dropout probability of edge pixels
    flying_prob: float = 0.2  # [-] probability an edge pixel becomes a flying pixel
    speckle_drop: float = 0.01  # [-] i.i.d. random dropout
    thin_min_px: float = 1.0  # [px] structures thinner than this are always lost
    thin_full_px: float = 3.0  # [px] thicker structures get no thin dropout
    depth_unit: float = 0.0001  # [m] quantisation step (0 = none)

    @classmethod
    def none(cls) -> NoiseModel:
        return cls(0.0, 0.0, 90.0, 90.0, 0.0, np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> NoiseModel:
        if d is None or d == "none":
            return cls.none()
        return cls(**{k: float(v) for k, v in d.items()})

    def sigma(self, z: NDArray[np.floating] | float) -> NDArray[np.float64]:
        """Axial depth noise standard deviation [m] at depth ``z`` [m]."""
        return self.sigma_a + self.sigma_b * np.asarray(z, dtype=np.float64) ** 2


# --- scene --------------------------------------------------------------------


def _mesh_tensors(mesh: trimesh.Trimesh) -> tuple[o3d.core.Tensor, o3d.core.Tensor]:
    return (
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)),
    )


@dataclass
class CageScene:
    """A raycasting scene of a cage (world frame) with per-geometry labels.

    ``thickness[label]`` is the smallest physical width [m] of the hit
    structure, used by the thin-structure dropout.
    """

    scene: o3d.t.geometry.RaycastingScene
    labels: NDArray[np.int64]  # geometry id -> label
    thickness: dict[int, float] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        cage: Cage,
        table: bool = True,
        table_z: float = 0.0,
        table_pad: float = 0.5,
    ) -> CageScene:
        scene = o3d.t.geometry.RaycastingScene()
        labels: list[int] = []
        thick: dict[int, float] = {}
        T = cage.T_world_cage

        def add(mesh: trimesh.Trimesh, label: int, width: float) -> None:
            gid = scene.add_triangles(*_mesh_tensors(mesh))
            assert gid == len(labels)
            labels.append(label)
            thick[label] = width

        # One cage_mesh per entity, so each ray hit can be traced back.
        for bar in cage.bars:
            sub = Cage([bar], [], T_world_cage=T)
            add(cage_mesh(sub, world=True), bar.id, 2 * bar.radius)
        for tie in cage.tie_wires:
            sub = Cage([], [], [tie], T_world_cage=T)
            # Twisted pigtails are two strands: ~2 wire diameters wide.
            add(
                cage_mesh(sub, world=True),
                LABEL_TIE_BASE + tie.crossing_id,
                3 * tie.radius,
            )
        for bead in cage.weld_beads:
            sub = Cage([], [], T_world_cage=T, weld_beads=[bead])
            add(
                cage_mesh(sub, world=True),
                LABEL_BEAD_BASE + bead.crossing_id,
                2 * float(bead.radii.min()),
            )
        if table:
            lo, hi = cage_mesh(cage, world=True).bounds
            x0, y0 = lo[:2] - table_pad
            x1, y1 = hi[:2] + table_pad
            v = np.array(
                [
                    [x0, y0, table_z],
                    [x1, y0, table_z],
                    [x1, y1, table_z],
                    [x0, y1, table_z],
                ]
            )
            add(
                trimesh.Trimesh(v, [[0, 1, 2], [0, 2, 3]], process=False),
                LABEL_TABLE,
                np.inf,
            )
        return cls(scene, np.asarray(labels, dtype=np.int64), thick)

    def render(
        self, camera: CameraModel, T_world_cam: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
        """Exact z-depth [m] (inf = no hit), labels and the cosine of incidence."""
        rays_cam = camera.pixel_rays()
        dirs = rays_cam @ T_world_cam[:3, :3].T
        norm = np.linalg.norm(dirs, axis=-1, keepdims=True)
        origin = np.broadcast_to(T_world_cam[:3, 3], dirs.shape)
        rays = np.concatenate([origin, dirs / norm], axis=-1).astype(np.float32)
        ans = self.scene.cast_rays(o3d.core.Tensor(rays))
        t_hit = ans["t_hit"].numpy().astype(np.float64)  # range along unit ray
        gid = ans["geometry_ids"].numpy().astype(np.int64)
        hit = np.isfinite(t_hit)
        depth = np.where(hit, t_hit / norm[..., 0], np.inf)  # z = range / |ray|
        labels = np.full(gid.shape, LABEL_NONE, dtype=np.int64)
        labels[hit] = self.labels[gid[hit]]
        n = ans["primitive_normals"].numpy().astype(np.float64)
        cos_inc = np.abs(np.einsum("hwc,hwc->hw", n, dirs / norm))
        cos_inc[~hit] = 0.0
        return depth, labels, cos_inc


# --- noise application ----------------------------------------------------------


def _edge_neighbour(depth: NDArray[np.float64]) -> tuple[NDArray, NDArray]:
    """Largest absolute depth jump to a 4-neighbour and that neighbour's depth.

    No-hit neighbours (inf) count as a jump to ``depth + 1 m``.
    """
    h, w = depth.shape
    big = np.where(np.isfinite(depth), depth, np.nan)
    pad = np.pad(big, 1, constant_values=np.nan)
    best_jump = np.zeros((h, w))
    best_z = depth.copy()
    for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
        nb = pad[dy : dy + h, dx : dx + w]
        nbz = np.where(np.isnan(nb), big + 1.0, nb)
        jump = np.abs(nbz - big)
        jump = np.where(np.isnan(jump), 0.0, jump)
        upd = jump > best_jump
        best_jump = np.where(upd, jump, best_jump)
        best_z = np.where(upd, nbz, best_z)
    return best_jump, best_z


def apply_noise(
    depth: NDArray[np.float64],
    labels: NDArray[np.int64],
    cos_inc: NDArray[np.float64],
    camera: CameraModel,
    noise: NoiseModel,
    rng: np.random.Generator,
    thickness: dict[int, float] | None = None,
) -> NDArray[np.float32]:
    """Noisy z-depth [m] (0 = invalid) from an exact render (see module doc)."""
    hit = np.isfinite(depth)
    z = np.where(hit, depth, 0.0)
    jump, z_nb = _edge_neighbour(depth)
    edge = hit & (jump > noise.edge_dz)

    cos_c = np.clip(cos_inc, 1e-3, 1.0)
    sigma = noise.sigma(z) / np.sqrt(np.maximum(cos_c, 0.3))
    out = z + rng.standard_normal(z.shape) * sigma

    fly = edge & (rng.random(z.shape) < noise.flying_prob)
    frac = rng.random(z.shape)
    out = np.where(fly, z + frac * (z_nb - z), out)

    drop = ~hit
    drop |= edge & ~fly & (rng.random(z.shape) < noise.edge_drop)
    inc = np.degrees(np.arccos(cos_c))
    span = max(noise.grazing_end_deg - noise.grazing_start_deg, 1e-6)
    p_graze = noise.grazing_max_drop * np.clip(
        (inc - noise.grazing_start_deg) / span, 0, 1
    )
    drop |= rng.random(z.shape) < p_graze
    drop |= rng.random(z.shape) < noise.speckle_drop
    if thickness and noise.thin_full_px > 0:
        width = np.full(z.shape, np.inf)
        for lab, wd in thickness.items():
            if np.isfinite(wd):
                width[labels == lab] = wd
        px = camera.fx * width / np.maximum(z, 1e-6)
        lo, hi = noise.thin_min_px, max(noise.thin_full_px, noise.thin_min_px + 1e-6)
        p_thin = np.clip((hi - px) / (hi - lo), 0.0, 1.0)
        drop |= rng.random(z.shape) < p_thin

    out = np.where(drop, 0.0, out)
    out[(out < camera.min_depth) | (out > camera.max_depth)] = 0.0
    if noise.depth_unit > 0:
        out = np.round(out / noise.depth_unit) * noise.depth_unit
    return out.astype(np.float32)


# --- frames and scanning ----------------------------------------------------------


@dataclass
class Frame:
    """One depth frame. ``depth`` [m] z-depth, float32, 0 = invalid;
    ``T_world_cam`` optical camera pose in the world (robot base) frame.

    ``labels`` and ``points_world`` are optional extras of the synthetic camera
    (``labels`` is ground truth: debugging and metrics only).
    """

    depth: NDArray[np.float32]
    K: NDArray[np.float64]
    T_world_cam: NDArray[np.float64]
    points_world: NDArray[np.float64] | None = None
    labels: NDArray[np.int64] | None = None

    @property
    def camera_center(self) -> NDArray[np.float64]:
        return self.T_world_cam[:3, 3]


def render_frame(
    scene: CageScene,
    camera: CameraModel,
    T_world_cam: NDArray[np.float64],
    noise: NoiseModel,
    rng: np.random.Generator,
    with_points: bool = True,
) -> Frame:
    depth, labels, cos_inc = scene.render(camera, T_world_cam)
    noisy = apply_noise(depth, labels, cos_inc, camera, noise, rng, scene.thickness)
    labels = np.where(noisy > 0, labels, LABEL_NONE)
    pts = backproject(noisy, camera.K, T_world_cam)[0] if with_points else None
    return Frame(noisy, camera.K.copy(), np.asarray(T_world_cam, float), pts, labels)


def scan(
    cage: Cage,
    poses: Sequence[NDArray[np.float64]],
    camera: CameraModel | None = None,
    seed: int = 0,
    noise: NoiseModel | None = None,
    table: bool = True,
    with_points: bool = True,
) -> list[Frame]:
    """Render one noisy depth frame per camera pose (seeded)."""
    camera = camera or CameraModel.d405()
    noise = NoiseModel() if noise is None else noise
    scene = CageScene.build(cage, table=table)
    seqs = np.random.SeedSequence(int(seed)).spawn(len(poses))
    return [
        render_frame(scene, camera, T, noise, np.random.default_rng(s), with_points)
        for T, s in zip(poses, seqs, strict=True)
    ]


# --- viewpoints ---------------------------------------------------------------------


def cage_world_aabb(cage: Cage) -> NDArray[np.float64]:
    """World AABB ``[[min], [max]]`` of the bar tubes [m]."""
    pts = np.vstack([transform_points(cage.T_world_cage, b.points) for b in cage.bars])
    pad = max(b.radius for b in cage.bars)
    return np.stack([pts.min(axis=0) - pad, pts.max(axis=0) + pad])


def _ray_box_entry(
    origin: NDArray[np.float64], d: NDArray[np.float64], box: NDArray[np.float64]
) -> float | None:
    """Ray parameter where ``origin + s d`` enters ``box`` (None if it misses)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (box[0] - origin) / d
        t1 = (box[1] - origin) / d
    t_near = np.nanmax(np.where(np.isfinite(t0), np.minimum(t0, t1), -np.inf))
    t_far = np.nanmin(np.where(np.isfinite(t0), np.maximum(t0, t1), np.inf))
    if t_near > t_far:
        return None
    return float(t_near)


def plan_viewpoints(
    cage: Cage | NDArray[np.float64],
    standoff: float = 0.35,
    n: int = 8,
    base_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    elevations_deg: Sequence[float] = (90.0, 50.0, 20.0),
    weights: Sequence[float] = (0.35, 0.4, 0.25),
    azimuth_spread_deg: float = 20.0,
    edge_margin: float = 0.1,
    min_forward: float = 0.15,
    min_standoff: float = 0.2,
) -> list[NDArray[np.float64]]:
    """Camera poses ``T_world_cam`` around the accessible sides of a cage.

    Only the cage's world AABB is used (pass the cage or an AABB ``[[min],
    [max]]``), so this works on a rough box from an overview scan as well.
    The robot base at ``base_xyz`` defines the accessible side: let ``h`` be
    the horizontal robot->cage direction and ``t`` the horizontal axis across
    it. Views come in groups by elevation [deg] (90 = straight down, lower =
    from the robot side, looking over the face towards the robot); group ``g``
    gets ``round(n * weights[g])`` views spread along ``t`` over the box
    (minus ``edge_margin`` [m]), with alternating azimuth (+-
    ``azimuth_spread_deg``) or tilt (top views, +-10 deg) so crossings are seen
    from several directions. Each camera looks at the box centre line and
    sits ``standoff`` [m] before the point where its optical axis enters the
    box. A view whose camera would end up less than ``min_forward`` [m] in
    front of the base (along ``h``; inside or behind the robot) first moves
    closer (down to ``min_standoff``), then is raised in 10 deg steps; this
    turns side views of flat mats into oblique ones.
    Reachability (IK) is checked by the planner, not here.
    """
    box = cage_world_aabb(cage) if isinstance(cage, Cage) else np.asarray(cage, float)
    lo, hi = box
    center = 0.5 * (lo + hi)
    base = np.asarray(base_xyz, float)
    h = center[:2] - base[:2]
    h = unit(np.r_[h, 0.0]) if np.linalg.norm(h) > 1e-6 else np.array([1.0, 0.0, 0.0])
    zw = np.array([0.0, 0.0, 1.0])
    t = np.cross(zw, h)
    corners = np.array(
        [[x, y, z] for x in box[:, 0] for y in box[:, 1] for z in box[:, 2]]
    )
    t_lo, t_hi = float((corners @ t).min()), float((corners @ t).max())
    margin = min(edge_margin, 0.25 * (t_hi - t_lo))

    w = np.asarray(weights, float)
    share = n * w / w.sum()
    counts = np.floor(share).astype(int)
    for k in np.argsort(-(share - counts), kind="stable")[: n - counts.sum()]:
        counts[k] += 1

    poses: list[NDArray[np.float64]] = []
    for elev0, m in zip(elevations_deg, counts, strict=True):
        if m <= 0:
            continue
        ss = (
            [0.5 * (t_lo + t_hi)]
            if m == 1
            else np.linspace(t_lo + margin, t_hi - margin, m)
        )
        for k, s in enumerate(ss):
            sign = 0.0 if m == 1 else (1.0 if k % 2 == 0 else -1.0)
            target = center + (s - float(center @ t)) * t
            elev = float(elev0)
            while True:
                if elev >= 89.0:
                    tilt = np.radians(10.0) * sign
                    look = unit(-np.cos(tilt) * zw + np.sin(tilt) * t)
                    up = h
                else:
                    az = np.radians(azimuth_spread_deg) * sign
                    hor = np.cos(az) * h + np.sin(az) * t
                    el = np.radians(elev)
                    look = unit(np.cos(el) * hor - np.sin(el) * zw)
                    up = zw
                far = target - 10.0 * look
                s_in = _ray_box_entry(far, look, box)
                entry = target if s_in is None else far + s_in * look
                fwd = float((entry[:2] - base[:2]) @ h[:2])
                horiz = float(look[:2] @ h[:2])  # camera offset towards the base
                dist = standoff
                if horiz > 1e-6 and fwd - dist * horiz < min_forward:
                    dist = max(min_standoff, (fwd - min_forward) / horiz)
                eye = entry - dist * look
                if (eye[:2] - base[:2]) @ h[:2] >= min_forward - 1e-9 or elev >= 89.0:
                    break
                elev = min(90.0, elev + 10.0)
            poses.append(look_at(eye, target, up))
    return poses
