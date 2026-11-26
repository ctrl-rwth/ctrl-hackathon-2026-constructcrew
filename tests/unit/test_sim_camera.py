"""Depth noise model (pure numpy) and the wrist camera render (Docker + EGL)."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from ctrl_weld.hardware import load_camera_config
from ctrl_weld.sim.camera import (
    apply_depth_noise,
    backproject,
    depth_to_mm,
    scaled_intrinsics,
)

CAM = load_camera_config("d405")
NOISE = CAM.noise


def test_scaled_intrinsics_pixel_centres() -> None:
    K = CAM.K
    K2 = scaled_intrinsics(K, 2)
    assert K2[0, 0] == pytest.approx(K[0, 0] / 2)
    # Pixel 0 and 1 at full res map to pixel 0 at half res: centre at 0.25.
    assert K2[0, 2] == pytest.approx((K[0, 2] + 0.5) / 2 - 0.5)
    np.testing.assert_allclose(scaled_intrinsics(K, 1), K)


def test_depth_to_mm() -> None:
    out = depth_to_mm(np.array([[0.0, 0.1234, 0.12351, 70.0]]))
    assert out.dtype == np.uint16
    assert out.tolist() == [[0, 123, 124, 65535]]


def test_plane_noise_statistics_and_dropout() -> None:
    z = np.full((200, 300), 0.3, dtype=np.float32)
    out = apply_depth_noise(
        z, NOISE, CAM.min_range, CAM.max_range, np.random.default_rng(0)
    )
    valid = out > 0
    assert 1 - valid.mean() == pytest.approx(NOISE.random_dropout_prob, abs=1e-3)
    assert np.std(out[valid] - 0.3) == pytest.approx(CAM.depth_sigma(0.3), rel=0.05)
    assert abs(np.mean(out[valid] - 0.3)) < 1e-4


def test_seeded_and_range() -> None:
    z = np.full((50, 60), 0.3, dtype=np.float32)
    z[:, :10] = 0.0  # no return
    z[:, 10:20] = 0.05  # too close
    z[:, 20:30] = 0.9  # too far
    a = apply_depth_noise(
        z, NOISE, CAM.min_range, CAM.max_range, np.random.default_rng(3)
    )
    b = apply_depth_noise(
        z, NOISE, CAM.min_range, CAM.max_range, np.random.default_rng(3)
    )
    np.testing.assert_array_equal(a, b)
    # Outside the 2 px edge bands (where flying pixels may land in range) all
    # no-return / too-close / too-far pixels are invalid.
    assert np.all(a[:, 0:8] == 0) and np.all(a[:, 12:18] == 0)
    assert np.all(a[:, 22:28] == 0)
    assert (a[:, 32:] > 0).mean() > 0.99


def test_thin_structures_drop_and_wide_survive() -> None:
    z = np.full((400, 400), 0.40, dtype=np.float32)
    z[:, 100:102] = 0.30  # 2 px wire
    z[:, 250:270] = 0.30  # 20 px bar
    out = apply_depth_noise(
        z, NOISE, CAM.min_range, CAM.max_range, np.random.default_rng(1)
    )
    thin_valid = (np.abs(out[:, 100:102] - 0.3) < 0.01).mean()
    wide_valid = (np.abs(out[:, 254:266] - 0.3) < 0.01).mean()
    # Edge dropout (0.4) and thin dropout (0.5, in blocks) both hit the wire.
    assert thin_valid < 0.5
    assert wide_valid > 0.98
    # Edge band of the wide bar: dropout ~ 0.4 and some flying pixels in between.
    band = out[:, 248:252]
    assert 0.25 < (band == 0).mean() < 0.55
    flying = (band > 0.305) & (band < 0.395)
    assert flying.mean() > 0.05


def test_backproject_plane() -> None:
    K = CAM.K
    z = np.full((CAM.color.height, CAM.color.width), 0.25)
    pts = backproject(z, K)
    assert pts.shape == (z.size, 3)
    np.testing.assert_allclose(pts[:, 2], 0.25)
    # Principal point pixel back-projects onto the optical axis.
    u, v = int(K[0, 2]), int(K[1, 2])
    p = pts[v * z.shape[1] + u]
    assert abs(p[0]) <= 0.25 / K[0, 0] and abs(p[1]) <= 0.25 / K[1, 1]
