"""Fuse depth frames into one world-frame point cloud.

Steps: drop flying (mixed) pixels in each depth image, back-project it with
its ``K`` and ``T_world_cam`` (optionally every ``stride``-th pixel), crop to a workspace AABB, voxel-average
(per frame first, then across frames, so each fused point knows how many
frames saw it) and remove statistical outliers (Open3D). The cage lies on
sawhorses with nothing under it, so there is no support plane to remove;
use the workspace crop to drop the floor and the sawhorses.

Frames: input depth is z-depth [m] in the optical (RDF) camera frame; the output
is in the world (robot base) frame [m].
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
import open3d as o3d
from numpy.typing import NDArray

from ctrl_weld.perception.synthetic import Frame, backproject

_BITS = 21
_OFF = 1 << (_BITS - 1)


@dataclass
class FusionParams:
    stride: int = 1  # use every stride-th pixel in u and v [-]
    flying_dz: float = 0.004  # drop pixels between a nearer and a farther 8-neighbour by more than this [m] (0 = off)
    voxel: float = 0.0015  # voxel edge for averaging [m]
    min_support: int = 1  # keep voxels seen by at least this many frames [-]
    crop_min: tuple[float, float, float] | None = None  # workspace AABB min [m]
    crop_max: tuple[float, float, float] | None = None  # workspace AABB max [m]
    outlier_neighbors: int = 12  # statistical outlier removal: k [-]
    outlier_std: float = 3.0  # ... and std ratio [-] (0 disables)
    seed: int = 0  # Open3D RANSAC seed

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> FusionParams:
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise KeyError(f"unknown fusion params: {sorted(unknown)}")
        for k in ("crop_min", "crop_max"):
            if d.get(k) is not None:
                d[k] = tuple(float(x) for x in d[k])
        return cls(**d)


@dataclass
class FusedCloud:
    """Fused world-frame cloud. ``view_dirs[i]`` is the mean unit vector from
    point i towards the cameras that saw it; ``support[i]`` the number of
    frames that saw its voxel."""

    points: NDArray[np.float64]
    view_dirs: NDArray[np.float64]
    support: NDArray[np.int64]
    camera_centers: NDArray[np.float64]
    ranges: NDArray[np.float64] | None = (
        None  # mean point-camera distance per point [m]
    )
    timings: dict[str, float] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.points)


def voxel_keys(points: NDArray[np.float64], voxel: float) -> NDArray[np.int64]:
    """Unique int64 key per voxel of edge ``voxel`` (world-aligned grid)."""
    ijk = np.floor(points / voxel).astype(np.int64) + _OFF
    return (ijk[:, 0] << (2 * _BITS)) | (ijk[:, 1] << _BITS) | ijk[:, 2]


def _group_mean(
    keys: NDArray[np.int64], weights: NDArray[np.float64], *cols: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], list[NDArray]]:
    """Weighted mean of each column per unique key.

    Returns ``(unique keys, members per key, summed weights, means)``.
    """
    uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    wsum = np.bincount(inv, weights=weights, minlength=len(uk))
    means = []
    for c in cols:
        m = np.stack(
            [
                np.bincount(inv, weights=weights * c[:, j], minlength=len(uk))
                for j in range(c.shape[1])
            ],
            axis=1,
        )
        means.append(m / wsum[:, None])
    return uk, cnt, wsum, means


def remove_flying_pixels(depth: NDArray[np.floating], dz: float) -> NDArray[np.float32]:
    """Invalidate mixed pixels: depth more than ``dz`` [m] behind its nearest and
    in front of its farthest valid 8-neighbour (an interpolation between two
    surfaces at a depth edge). Thin foreground structures (local depth minima,
    e.g. a tie wire against the background) and ordinary silhouette pixels
    are kept. Returns a copy with 0 at removed pixels."""
    d = np.asarray(depth, dtype=np.float32)
    if dz <= 0:
        return d.copy()
    valid = np.isfinite(d) & (d > 0)
    lo = np.where(valid, d, np.inf)
    hi = np.where(valid, d, -np.inf)
    pad_lo = np.pad(lo, 1, constant_values=np.inf)
    pad_hi = np.pad(hi, 1, constant_values=-np.inf)
    h, w = d.shape
    nmin = np.full((h, w), np.inf, dtype=np.float32)
    nmax = np.full((h, w), -np.inf, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            nmin = np.minimum(nmin, pad_lo[dy : dy + h, dx : dx + w])
            nmax = np.maximum(nmax, pad_hi[dy : dy + h, dx : dx + w])
    flying = valid & (d - nmin > dz) & (nmax - d > dz)
    out = d.copy()
    out[flying | ~valid] = 0.0
    return out


def _crop_mask(p: NDArray[np.float64], lo: Any, hi: Any) -> NDArray[np.bool_]:
    m = np.ones(len(p), dtype=bool)
    if lo is not None:
        m &= np.all(p >= np.asarray(lo), axis=1)
    if hi is not None:
        m &= np.all(p <= np.asarray(hi), axis=1)
    return m


def fuse_frames(
    frames: Sequence[Frame], params: FusionParams | None = None
) -> FusedCloud:
    """Fuse depth frames into a :class:`FusedCloud` (see module docstring)."""
    p = params or FusionParams()
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    raw: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    centers = []
    for f in frames:
        depth = remove_flying_pixels(f.depth, p.flying_dz)
        pts, _ = backproject(depth, f.K, f.T_world_cam, p.stride)
        c = f.T_world_cam[:3, 3]
        centers.append(c)
        pts = pts[_crop_mask(pts, p.crop_min, p.crop_max)]
        raw.append((pts, c))
    timings["backproject"] = time.perf_counter() - t0

    t2 = time.perf_counter()
    keys_l, pts_l, view_l, rng_l, w_l = [], [], [], [], []
    for pts, c in raw:
        if len(pts) == 0:
            continue
        view = c - pts
        dist = np.linalg.norm(view, axis=1, keepdims=True)
        view /= dist
        k = voxel_keys(pts, p.voxel)
        uk, cnt, _, (mp, mv, mr) = _group_mean(k, np.ones(len(k)), pts, view, dist)
        keys_l.append(uk)
        pts_l.append(mp)
        view_l.append(mv)
        rng_l.append(mr)
        w_l.append(cnt.astype(np.float64))
    if keys_l:
        keys = np.concatenate(keys_l)
        _, support, _, (points, view_dirs, ranges) = _group_mean(
            keys,
            np.concatenate(w_l),
            np.concatenate(pts_l),
            np.concatenate(view_l),
            np.concatenate(rng_l),
        )
        nv = np.linalg.norm(view_dirs, axis=1, keepdims=True)
        view_dirs = view_dirs / np.maximum(nv, 1e-12)
        ranges = ranges[:, 0]
        keep = support >= p.min_support
        points, view_dirs, support = points[keep], view_dirs[keep], support[keep]
        ranges = ranges[keep]
    else:
        points = np.zeros((0, 3))
        view_dirs = np.zeros((0, 3))
        ranges = np.zeros(0)
        support = np.zeros(0, dtype=np.int64)
    timings["voxel"] = time.perf_counter() - t2

    t3 = time.perf_counter()
    if p.outlier_std > 0 and len(points) > p.outlier_neighbors:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        _, ind = pcd.remove_statistical_outlier(p.outlier_neighbors, p.outlier_std)
        ind = np.asarray(ind, dtype=np.int64)
        points, view_dirs, support = points[ind], view_dirs[ind], support[ind]
        ranges = ranges[ind]
    timings["outliers"] = time.perf_counter() - t3
    timings["total"] = time.perf_counter() - t0
    return FusedCloud(
        points,
        view_dirs,
        support.astype(np.int64),
        np.asarray(centers).reshape(-1, 3),
        ranges,
        timings,
    )


def frames_to_world(frames: Sequence[Frame], stride: int = 1) -> NDArray[np.float64]:
    """All valid pixels of all frames as one raw world-frame cloud (no fusion)."""
    out = [backproject(f.depth, f.K, f.T_world_cam, stride)[0] for f in frames]
    return np.vstack(out) if out else np.zeros((0, 3))


__all__ = [
    "FusedCloud",
    "FusionParams",
    "frames_to_world",
    "fuse_frames",
    "remove_flying_pixels",
    "voxel_keys",
]
