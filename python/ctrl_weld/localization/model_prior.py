"""The cage model as a prior for localization.

:class:`ModelPrior` holds what the registration needs from a model
:class:`~ctrl_weld.cage.model.Cage` (cage frame, bars only; crossing states,
ties and beads are ignored):

* dense **axis samples** of every bar with unit tangents and the bar radius,
  in a KD-tree: the targets of the point-to-axis ICP;
* a **raycasting scene** of the bar tubes, to predict which model surface a
  set of camera views should see at a hypothesised pose (the "empty" term of
  the score);
* the top-face height, footprint and in-plane bar directions.

Units: m. Frames: cage (model) frame unless a name says ``world``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import open3d as o3d
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ctrl_weld.cage.mesh import cage_mesh
from ctrl_weld.cage.model import Cage
from ctrl_weld.geometry import invert_transform, transform_points, unit
from ctrl_weld.perception.synthetic import CameraModel


def _samples(cage: Cage, step: float) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    pts, tans, rad, idx = [], [], [], []
    for i, bar in enumerate(cage.bars):
        P = bar.points
        for a, b in itertools.pairwise(P):
            L = float(np.linalg.norm(b - a))
            if L < 1e-9:
                continue
            n = max(1, int(np.ceil(L / step)))
            s = (np.arange(n) + 0.5) / n
            pts.append(a + s[:, None] * (b - a))
            tans.append(np.broadcast_to((b - a) / L, (n, 3)))
            rad.append(np.full(n, bar.radius))
            idx.append(np.full(n, i))
    return (
        np.vstack(pts),
        np.vstack(tans).copy(),
        np.concatenate(rad),
        np.concatenate(idx).astype(np.int64),
    )


def in_plane_angles(dirs: NDArray[np.float64], weights=None, bin_deg: float = 1.0):
    """Dominant horizontal line directions (angles mod pi, rad), strongest first.

    A weighted histogram of the xy angles of ``dirs`` modulo 180 deg,
    smoothed over +-3 bins; local maxima above 15% of the strongest are
    returned.
    """
    xy = dirs[:, :2]
    n = np.linalg.norm(xy, axis=1)
    keep = n > 0.5
    if not keep.any():
        return np.zeros(0)
    ang = np.mod(np.arctan2(xy[keep, 1], xy[keep, 0]), np.pi)
    w = None if weights is None else np.asarray(weights)[keep]
    nb = round(180.0 / bin_deg)
    hist, _ = np.histogram(ang, bins=nb, range=(0.0, np.pi), weights=w)
    k = np.ones(7)
    smooth = np.convolve(np.r_[hist[-3:], hist, hist[:3]], k, mode="same")[3:-3]
    peaks = [
        i
        for i in range(nb)
        if smooth[i] >= smooth[i - 1]
        and smooth[i] > smooth[(i + 1) % nb]
        and smooth[i] >= 0.15 * smooth.max()
    ]
    peaks.sort(key=lambda i: -smooth[i])
    out = []
    for i in peaks:
        # Refine: circular mean (doubled angles) of the members within +-3 deg.
        c = (i + 0.5) * np.radians(bin_deg)
        d = np.abs(np.angle(np.exp(2j * (ang - c)))) / 2.0
        m = d < np.radians(3.0)
        ww = np.ones(m.sum()) if w is None else w[m]
        out.append(np.mod(np.angle(np.sum(ww * np.exp(2j * ang[m]))) / 2.0, np.pi))
    return np.asarray(out)


@dataclass
class ModelPrior:
    cage: Cage
    samples: NDArray[np.float64]  # (N, 3) axis samples, cage frame [m]
    tangents: NDArray[np.float64]  # (N, 3) unit tangents
    radius: NDArray[np.float64]  # (N,) bar radius [m]
    bar_index: NDArray[np.int64]  # (N,) index into cage.bars
    tree: cKDTree
    scene: o3d.t.geometry.RaycastingScene
    step: float

    @classmethod
    def from_cage(cls, cage: Cage, step: float = 0.005) -> ModelPrior:
        model = Cage(list(cage.bars), [], meta=dict(cage.meta))
        s, t, r, i = _samples(model, step)
        scene = o3d.t.geometry.RaycastingScene()
        mesh = cage_mesh(model)
        scene.add_triangles(
            o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
            o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)),
        )
        return cls(model, s, t, r, i, cKDTree(s), scene, step)

    # --- geometry of the model (cage frame) -------------------------------------
    @property
    def top_z(self) -> float:
        """Top of the highest bar surface [m]."""
        return float((self.samples[:, 2] + self.radius).max())

    @property
    def bottom_z(self) -> float:
        return float((self.samples[:, 2] - self.radius).min())

    @property
    def max_radius(self) -> float:
        return float(self.radius.max())

    def footprint(self) -> NDArray[np.float64]:
        """xy AABB corners of the bars (4, 3) at z = top_z, counter-clockwise."""
        lo = self.samples[:, :2].min(axis=0) - self.max_radius
        hi = self.samples[:, :2].max(axis=0) + self.max_radius
        z = self.top_z
        return np.array(
            [[lo[0], lo[1], z], [hi[0], lo[1], z], [hi[0], hi[1], z], [lo[0], hi[1], z]]
        )

    def center(self) -> NDArray[np.float64]:
        f = self.footprint()
        return np.r_[f[:, :2].mean(axis=0), 0.5 * (self.top_z + self.bottom_z)]

    def top_angles(self, band: float = 0.03) -> NDArray[np.float64]:
        """In-plane bar directions of the top layer (angles mod pi in the cage xy)."""
        top = self.samples[:, 2] > self.top_z - band
        return in_plane_angles(self.tangents[top])

    # --- visibility ----------------------------------------------------------------
    def predict_visible(
        self,
        T_world_cage: NDArray[np.float64],
        views: Sequence[NDArray[np.float64]],
        camera: CameraModel,
        stride: int = 8,
    ) -> NDArray[np.float64]:
        """World points of the model surface the views would see (ray cast).

        Rays on a ``stride``-pixel grid of each view; hits outside the camera's
        depth range are dropped.
        """
        T_cw = invert_transform(T_world_cage)
        vs, us = np.mgrid[0 : camera.height : stride, 0 : camera.width : stride]
        K = camera.K
        rays_cam = np.stack(
            [(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(us.shape)],
            axis=-1,
        ).reshape(-1, 3)
        out = []
        for T_wc in views:
            T = T_cw @ T_wc  # camera -> cage
            d = rays_cam @ T[:3, :3].T
            norm = np.linalg.norm(d, axis=1, keepdims=True)
            o = np.broadcast_to(T[:3, 3], d.shape)
            rays = np.concatenate([o, d / norm], axis=1).astype(np.float32)
            t = self.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            z = t / norm[:, 0]  # z-depth
            ok = np.isfinite(t) & (z >= camera.min_depth) & (z <= camera.max_depth)
            out.append(o[ok] + (d / norm)[ok] * t[ok, None])
        pts = np.vstack(out) if out else np.zeros((0, 3))
        return transform_points(T_world_cage, pts)


def yaw_of(T: NDArray[np.float64]) -> float:
    """Heading of the cage x axis in the world xy plane [rad]."""
    x = unit(T[:3, 0])
    return float(np.arctan2(x[1], x[0]))


__all__ = ["ModelPrior", "in_plane_angles", "yaw_of"]
