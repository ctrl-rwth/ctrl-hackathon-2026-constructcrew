"""Camera image helpers shared by the RealSense tools and ROS nodes (no ROS imports).

Units: depth in mm (uint16, 0 = invalid) unless a name says ``_m``; px.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# sensor_msgs/Image encoding -> (dtype, channels)
ENCODINGS: dict[str, tuple[str, int]] = {
    "rgb8": ("uint8", 3),
    "bgr8": ("uint8", 3),
    "rgba8": ("uint8", 4),
    "bgra8": ("uint8", 4),
    "mono8": ("uint8", 1),
    "16UC1": ("uint16", 1),
    "mono16": ("uint16", 1),
    "32FC1": ("float32", 1),
}


def image_from_buffer(
    width: int,
    height: int,
    encoding: str,
    step: int,
    data: bytes | bytearray | memoryview,
    big_endian: bool = False,
) -> np.ndarray:
    """A ``sensor_msgs/Image`` buffer as an (H, W[, C]) array; ``bgr*`` -> RGB order."""
    if encoding not in ENCODINGS:
        raise ValueError(f"unsupported encoding {encoding!r}")
    dtype_name, channels = ENCODINGS[encoding]
    dtype = np.dtype(dtype_name).newbyteorder(">" if big_endian else "<")
    row = width * channels * dtype.itemsize
    if step < row:
        raise ValueError(f"step {step} < row size {row}")
    buf = np.frombuffer(bytes(data), dtype=np.uint8)
    if buf.size < step * height:
        raise ValueError(f"buffer has {buf.size} bytes, need {step * height}")
    rows = buf[: step * height].reshape(height, step)[:, :row]
    img = np.ascontiguousarray(rows).view(dtype).astype(dtype.newbyteorder("="))
    img = (
        img.reshape(height, width, channels)
        if channels > 1
        else img.reshape(height, width)
    )
    if encoding.startswith("bgr"):
        img = img[..., [2, 1, 0, *range(3, channels)]]
    return img


def depth_to_mm(raw: np.ndarray, depth_unit_m: float) -> np.ndarray:
    """Raw depth counts (``depth_unit_m`` m each, 0 invalid) -> uint16 mm (0 invalid)."""
    mm = raw.astype(np.float64) * (depth_unit_m * 1000.0)
    out = np.clip(np.rint(mm), 0, 65535).astype(np.uint16)
    out[raw == 0] = 0
    return out


@dataclass(frozen=True)
class DepthStats:
    valid_fraction: float  # share of pixels with depth > 0
    median_mm: float  # of valid pixels (nan if none)
    p05_mm: float
    p95_mm: float


def depth_stats(depth_mm: np.ndarray) -> DepthStats:
    valid = depth_mm[depth_mm > 0].astype(np.float64)
    if valid.size == 0:
        nan = float("nan")
        return DepthStats(0.0, nan, nan, nan)
    p05, med, p95 = np.percentile(valid, [5, 50, 95])
    return DepthStats(valid.size / depth_mm.size, float(med), float(p05), float(p95))


def colorize_depth(
    depth_mm: np.ndarray, near_mm: float = 70.0, far_mm: float = 500.0
) -> np.ndarray:
    """Depth -> RGB uint8 for viewing: near = yellow, far = blue, invalid = black."""
    t = np.clip(
        (depth_mm.astype(np.float64) - near_mm) / max(far_mm - near_mm, 1e-9), 0, 1
    )
    rgb = np.stack([1.0 - t, 0.85 * (1.0 - t) + 0.15, 0.2 + 0.8 * t], axis=-1)
    out = (rgb * 255).astype(np.uint8)
    out[depth_mm == 0] = 0
    return out


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics [px] (+ distortion model name and coefficients)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    model: str = "none"
    coeffs: tuple[float, ...] = ()

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def scaled_to(self, width: int, height: int) -> Intrinsics:
        sx, sy = width / self.width, height / self.height
        return Intrinsics(
            width,
            height,
            self.fx * sx,
            self.fy * sy,
            self.cx * sx,
            self.cy * sy,
            self.model,
            self.coeffs,
        )


def compare_intrinsics(measured: Intrinsics, nominal: Intrinsics) -> dict[str, float]:
    """Relative focal error and principal-point offset [px] at the measured size."""
    nom = nominal.scaled_to(measured.width, measured.height)
    return {
        "fx_rel": measured.fx / nom.fx - 1.0,
        "fy_rel": measured.fy / nom.fy - 1.0,
        "cx_px": measured.cx - nom.cx,
        "cy_px": measured.cy - nom.cy,
    }


def save_snapshot(
    out_dir: Path,
    rgb: np.ndarray,
    depth_mm: np.ndarray | None,
    meta: dict,
) -> list[Path]:
    """Write ``color.png`` (RGB), ``depth_mm.png`` (16-bit mm), ``depth_vis.png``, ``meta.json``."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "color.png"]
    cv2.imwrite(str(paths[0]), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if depth_mm is not None:
        paths.append(out_dir / "depth_mm.png")
        cv2.imwrite(str(paths[-1]), depth_mm.astype(np.uint16))
        paths.append(out_dir / "depth_vis.png")
        cv2.imwrite(
            str(paths[-1]), cv2.cvtColor(colorize_depth(depth_mm), cv2.COLOR_RGB2BGR)
        )
        meta = {**meta, "depth_stats": asdict(depth_stats(depth_mm))}
    paths.append(out_dir / "meta.json")
    paths[-1].write_text(json.dumps(meta, indent=2, default=_json_default) + "\n")
    return paths


def _json_default(obj: object) -> object:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)  # type: ignore[arg-type]
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")
