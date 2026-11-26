"""Simulated wrist RGB-D camera: MuJoCo render + depth noise model.

Conventions (match ``realsense2_camera`` aligned depth, ADR-005):

- Colour: ``rgb8``, ``(H, W, 3)`` uint8.
- Depth: aligned to colour (same pixels, same K), **z-depth along the optical
  axis** (not ray length), ``16UC1`` in **millimetres**; ``0`` = invalid (no
  return, out of ``[min_range, max_range]``, dropout).
- Frame: ``camera_color_optical_frame`` (z forward, x right, y down).
- K: ``CameraConfig.K`` scaled by the decimation factor ``s``:
  ``fx' = fx / s``, ``cx' = (cx + 0.5) / s - 0.5`` (ROS pixel-centre convention).
  The scene renders with exactly this K (see ``scene._set_wrist_camera_intrinsics``).

``mujoco.Renderer`` depth (4.0.1) is already metric eye-space z [m]: it undoes the
(reverse-Z) projection with ``znear``/``zfar``. Pixels that hit nothing come back
at ``zfar`` and end up invalid.

Noise (``CameraConfig.noise``, applied in this order on the true depth):
lateral jitter (resample at a pixel offset ~ N(0, lateral_px)), edge band
(depth jump > ``edge_jump`` to a 4-neighbour, dilated by ``edge_width_px``):
dropout or flying pixels between the local fore- and background, thin-structure
dropout (structures narrower than ``thin_width_px`` that stand out by more than
``edge_jump``, dropped in 4x4 px blocks), axial Gaussian noise ``sigma(z)``,
random dropout, range clip. Pixel parameters are scaled by the decimation.

A ``Renderer`` owns a GL context: create and use :class:`WristCamera` in one thread.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Self

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ctrl_weld.hardware import CameraConfig, DepthNoiseModel

THIN_BLOCK_PX = 4  # thin-structure dropout acts on blocks of this size (px)


@dataclass
class CameraFrame:
    """One rendered RGB-D frame (see the module docstring for conventions)."""

    rgb: NDArray[np.uint8]  # (H, W, 3) rgb8
    depth_mm: NDArray[np.uint16]  # (H, W) aligned z-depth [mm], 0 = invalid
    depth_true: NDArray[np.float32]  # (H, W) noise-free z-depth [m], 0 = no hit
    K: NDArray[np.float64]  # 3x3 intrinsics of these images
    sim_time: float  # s, MuJoCo data.time of the rendered state
    render_ms: float  # GPU render + readback
    noise_ms: float  # depth noise model
    segmentation: NDArray[np.int32] | None = None  # (H, W) geom id, -1 = none

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def depth_m(self) -> NDArray[np.float32]:
        """Noisy depth [m], 0 = invalid."""
        return self.depth_mm.astype(np.float32) * 1e-3


def scaled_intrinsics(K: NDArray[np.float64], decimation: int) -> NDArray[np.float64]:
    """K of an image downsampled by ``decimation`` (ROS pixel-centre convention)."""
    s = float(decimation)
    out = np.array(K, dtype=np.float64)
    out[0, 0] /= s
    out[1, 1] /= s
    out[0, 2] = (K[0, 2] + 0.5) / s - 0.5
    out[1, 2] = (K[1, 2] + 0.5) / s - 0.5
    return out


def depth_to_mm(depth_m: NDArray[np.floating]) -> NDArray[np.uint16]:
    """Metric depth [m] (0 = invalid) -> 16UC1 [mm], rounded, saturated."""
    mm = np.rint(np.asarray(depth_m, dtype=np.float64) * 1000.0)
    return np.clip(mm, 0, np.iinfo(np.uint16).max).astype(np.uint16)


def _edge_mask(z: NDArray[np.float32], jump: float) -> NDArray[np.bool_]:
    """Pixels with a depth step > ``jump`` to a 4-neighbour (both sides marked)."""
    edge = np.zeros(z.shape, dtype=bool)
    dx = np.abs(np.diff(z, axis=1)) > jump
    dy = np.abs(np.diff(z, axis=0)) > jump
    edge[:, 1:] |= dx
    edge[:, :-1] |= dx
    edge[1:, :] |= dy
    edge[:-1, :] |= dy
    return edge


def _block_random(
    rng: np.random.Generator, shape: tuple[int, int], block: int
) -> NDArray[np.float64]:
    """Uniform [0, 1) field that is constant over ``block`` x ``block`` tiles."""
    h, w = shape
    coarse = rng.random(((h + block - 1) // block, (w + block - 1) // block))
    return np.repeat(np.repeat(coarse, block, axis=0), block, axis=1)[:h, :w]


def _gather_window(
    z: NDArray[np.float32], rows: NDArray[np.intp], cols: NDArray[np.intp], r: int
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Min and max of ``z`` over the (2r+1)^2 window around the given pixels."""
    h, w = z.shape
    lo = np.full(len(rows), np.inf, dtype=np.float32)
    hi = np.full(len(rows), -np.inf, dtype=np.float32)
    for dv in range(-r, r + 1):
        rr = np.clip(rows + dv, 0, h - 1)
        for du in range(-r, r + 1):
            vals = z[rr, np.clip(cols + du, 0, w - 1)]
            np.minimum(lo, vals, out=lo)
            np.maximum(hi, vals, out=hi)
    return lo, hi


def apply_depth_noise(
    z_true: NDArray[np.floating],
    noise: DepthNoiseModel,
    min_range: float,
    max_range: float,
    rng: np.random.Generator,
    pixel_scale: float = 1.0,
) -> NDArray[np.float32]:
    """Apply the camera noise model to a true z-depth image [m].

    ``z_true`` uses 0 (or non-finite) for "no return". Returns float32 depth [m]
    with ``noise.invalid_value`` (0) for invalid pixels. ``pixel_scale`` =
    1 / decimation scales the pixel-sized parameters. Random draws are only made
    where they matter (edge bands, thin structures), so the cost is dominated by
    a few full-image passes.
    """
    z = np.asarray(z_true, dtype=np.float32)
    h, w = z.shape
    far = np.float32(max(max_range * 10.0, 100.0))
    zf = np.where((z > 0) & np.isfinite(z), z, far).astype(np.float32)
    invalid = np.zeros((h, w), dtype=bool)
    edge = _edge_mask(zf, noise.edge_jump)

    # Lateral jitter: resample the true depth at a slightly offset pixel. Only
    # visible near depth edges, so only drawn there.
    if noise.lateral_px > 0 and edge.any():
        rows, cols = np.nonzero(ndimage.binary_dilation(edge))
        sigma = noise.lateral_px * pixel_scale
        dv = np.rint(rng.normal(0.0, sigma, len(rows))).astype(np.intp)
        du = np.rint(rng.normal(0.0, sigma, len(rows))).astype(np.intp)
        src = zf[np.clip(rows + dv, 0, h - 1), np.clip(cols + du, 0, w - 1)]
        zf = zf.copy()
        zf[rows, cols] = src
    out = zf.copy()

    # Edge band: dropout, or flying pixels between local fore- and background.
    width_px = max(round(noise.edge_width_px * pixel_scale), 0)
    if width_px > 0 and edge.any():
        band = edge
        if width_px > 1:
            band = ndimage.binary_dilation(edge, iterations=width_px - 1)
        rows, cols = np.nonzero(band)
        u = rng.random(len(rows), dtype=np.float32)
        drop = u < noise.edge_dropout_prob
        invalid[rows[drop], cols[drop]] = True
        fly = ~drop & (u < noise.edge_dropout_prob + noise.flying_pixel_prob)
        if fly.any():
            fr, fc = rows[fly], cols[fly]
            fg, bg = _gather_window(zf, fr, fc, max(width_px, 1))
            t = rng.random(len(fr), dtype=np.float32)
            out[fr, fc] = fg + t * (bg - fg)

    # Thin structures: nearer than the surroundings by > edge_jump and narrower
    # than thin_width_px (removed by a grey closing), dropped in blocks.
    thin_px = round(noise.thin_width_px * pixel_scale)
    if thin_px >= 2 and noise.thin_dropout_prob > 0:
        closed = ndimage.minimum_filter(
            ndimage.maximum_filter(zf, size=thin_px), size=thin_px
        )
        thin = (closed - zf) > noise.edge_jump
        if thin.any():
            block = max(round(THIN_BLOCK_PX * pixel_scale), 1)
            invalid |= thin & (
                _block_random(rng, (h, w), block) < noise.thin_dropout_prob
            )

    # Axial noise sigma(z) = a + b z^2, random dropout, range.
    sigma_z = np.float32(noise.a) + np.float32(noise.b) * out * out
    out += rng.standard_normal((h, w), dtype=np.float32) * sigma_z
    if noise.random_dropout_prob > 0:
        k = rng.binomial(h * w, noise.random_dropout_prob)
        invalid.reshape(-1)[rng.integers(0, h * w, k)] = True
    invalid |= (out < min_range) | (out > max_range) | ~np.isfinite(out)
    out[invalid] = noise.invalid_value
    return out


class WristCamera:
    """Renders the scene's wrist camera as an RGB-D frame with noise.

    ``decimation`` (int >= 1) renders at ``(W / s, H / s)`` with scaled K.
    ``noise=False`` returns the ideal (range-clipped) depth.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        camera: CameraConfig,
        camera_name: str = "wrist_camera",
        *,
        decimation: int = 1,
        seed: int = 0,
        noise: bool = True,
    ) -> None:
        if decimation < 1:
            raise ValueError("decimation must be >= 1")
        self.model = model
        self.camera = camera
        self.camera_name = camera_name
        self.decimation = int(decimation)
        self.width = camera.color.width // self.decimation
        self.height = camera.color.height // self.decimation
        self.K = scaled_intrinsics(camera.K, self.decimation)
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        if model.camera(camera_name).id < 0:  # pragma: no cover - name lookup raises
            raise ValueError(f"no camera {camera_name!r}")
        self._renderer = mujoco.Renderer(model, self.height, self.width)
        self._option = mujoco.MjvOption()
        self._option.sitegroup[:] = 0  # TCP / optical-frame marker sites
        self._option.geomgroup[:] = 0
        for group in (0, 1, 2):  # world/visual/cage; 3 = collision hulls
            self._option.geomgroup[group] = 1

    def close(self) -> None:
        self._renderer.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def render(self, data: mujoco.MjData, *, segmentation: bool = False) -> CameraFrame:
        """Render ``data`` (kinematics must be current, e.g. after mj_forward)."""
        r = self._renderer
        t0 = time.perf_counter()
        r.disable_depth_rendering()
        r.disable_segmentation_rendering()
        r.update_scene(data, camera=self.camera_name, scene_option=self._option)
        rgb = r.render()
        r.enable_depth_rendering()
        r.update_scene(data, camera=self.camera_name, scene_option=self._option)
        z = r.render()
        r.disable_depth_rendering()
        seg = None
        if segmentation:
            r.enable_segmentation_rendering()
            r.update_scene(data, camera=self.camera_name, scene_option=self._option)
            ids = r.render()
            r.disable_segmentation_rendering()
            seg = np.where(
                ids[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), ids[..., 0], -1
            ).astype(np.int32)
        t1 = time.perf_counter()

        zfar = float(self.model.vis.map.zfar * self.model.stat.extent)
        hit = z < 0.999 * zfar
        z_true = np.where(hit, z, 0.0).astype(np.float32)
        cam = self.camera
        if self.noise:
            z_out = apply_depth_noise(
                z_true,
                cam.noise,
                cam.min_range,
                cam.max_range,
                self.rng,
                pixel_scale=1.0 / self.decimation,
            )
        else:
            in_range = hit & (z_true >= cam.min_range) & (z_true <= cam.max_range)
            z_out = np.where(in_range, z_true, cam.noise.invalid_value)
        depth_mm = depth_to_mm(z_out)
        t2 = time.perf_counter()
        return CameraFrame(
            rgb=rgb,
            depth_mm=depth_mm,
            depth_true=z_true,
            K=self.K.copy(),
            sim_time=float(data.time),
            render_ms=(t1 - t0) * 1e3,
            noise_ms=(t2 - t1) * 1e3,
            segmentation=seg,
        )


def backproject(
    depth_m: NDArray[np.floating], K: NDArray[np.float64]
) -> NDArray[np.float64]:
    """(H, W) z-depth [m] -> (N, 3) points in the optical frame (valid pixels only)."""
    v, u = np.nonzero(depth_m > 0)
    z = np.asarray(depth_m, dtype=np.float64)[v, u]
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], axis=1)


__all__ = [
    "CameraFrame",
    "WristCamera",
    "apply_depth_noise",
    "backproject",
    "depth_to_mm",
    "scaled_intrinsics",
]
