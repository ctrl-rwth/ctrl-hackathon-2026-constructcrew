"""Camera image helpers (no camera, no ROS)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from ctrl_weld.camera.images import (
    Intrinsics,
    colorize_depth,
    compare_intrinsics,
    depth_stats,
    depth_to_mm,
    image_from_buffer,
    save_snapshot,
)


def test_rgb_and_bgr_buffers_with_padding() -> None:
    rgb = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    step = 3 * 3 + 2  # 2 padding bytes per row
    buf = b"".join(row.tobytes() + b"\0\0" for row in rgb)
    np.testing.assert_array_equal(image_from_buffer(3, 2, "rgb8", step, buf), rgb)
    bgr = b"".join(row[:, ::-1].tobytes() + b"\0\0" for row in rgb)
    np.testing.assert_array_equal(image_from_buffer(3, 2, "bgr8", step, bgr), rgb)


def test_depth_buffer_endianness() -> None:
    d = np.array([[0, 300], [65535, 7]], dtype=np.uint16)
    out = image_from_buffer(2, 2, "16UC1", 4, d.astype("<u2").tobytes())
    np.testing.assert_array_equal(out, d)
    out_be = image_from_buffer(
        2, 2, "16UC1", 4, d.astype(">u2").tobytes(), big_endian=True
    )
    np.testing.assert_array_equal(out_be, d)
    assert out.dtype == np.uint16


def test_bad_buffers() -> None:
    with pytest.raises(ValueError, match="encoding"):
        image_from_buffer(1, 1, "yuv422", 2, b"\0\0")
    with pytest.raises(ValueError, match="step"):
        image_from_buffer(4, 1, "rgb8", 3, b"\0" * 12)
    with pytest.raises(ValueError, match="bytes"):
        image_from_buffer(2, 2, "mono8", 2, b"\0" * 3)


def test_d405_depth_units_to_mm() -> None:
    raw = np.array([[0, 2500, 10]], dtype=np.uint16)  # D405: 0.1 mm per count
    np.testing.assert_array_equal(depth_to_mm(raw, 0.0001), [[0, 250, 1]])
    np.testing.assert_array_equal(depth_to_mm(raw, 0.001), raw)


def test_depth_stats_and_colorize() -> None:
    d = np.zeros((10, 10), np.uint16)
    assert depth_stats(d).valid_fraction == 0.0
    d[:5] = 200
    st = depth_stats(d)
    assert st.valid_fraction == 0.5 and st.median_mm == 200
    vis = colorize_depth(d)
    assert vis.shape == (10, 10, 3) and vis.dtype == np.uint8
    assert (vis[5:] == 0).all() and (vis[:5] > 0).any()


def test_intrinsics_compare_scales() -> None:
    nominal = Intrinsics(848, 480, 446.8, 446.8, 424.0, 240.0)
    measured = Intrinsics(
        1280, 720, 1.01 * 446.8 * 1280 / 848, 446.8 * 1.5, 641.0, 360.0
    )
    diff = compare_intrinsics(measured, nominal)
    assert diff["fx_rel"] == pytest.approx(0.01)
    assert diff["fy_rel"] == pytest.approx(0.0, abs=1e-3)
    assert diff["cx_px"] == pytest.approx(641.0 - 424.0 * 1280 / 848)


def test_save_snapshot(tmp_path) -> None:
    rgb = np.zeros((4, 6, 3), np.uint8)
    rgb[..., 0] = 255
    depth = np.full((4, 6), 250, np.uint16)
    intr = Intrinsics(6, 4, 5.0, 5.0, 3.0, 2.0)
    paths = save_snapshot(
        tmp_path / "s", rgb, depth, {"intrinsics": intr, "k": np.eye(3)}
    )
    assert [p.name for p in paths] == [
        "color.png",
        "depth_mm.png",
        "depth_vis.png",
        "meta.json",
    ]
    import cv2

    back = cv2.imread(str(paths[0]))[..., ::-1]
    np.testing.assert_array_equal(back, rgb)
    d = cv2.imread(str(paths[1]), cv2.IMREAD_UNCHANGED)
    assert d.dtype == np.uint16 and (d == 250).all()
    meta = json.loads(paths[3].read_text())
    assert meta["intrinsics"]["fx"] == 5.0 and meta["depth_stats"]["median_mm"] == 250
