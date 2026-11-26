import numpy as np
import pytest
from ctrl_weld.cage.model import Bar, Cage
from ctrl_weld.geometry import transform_points
from ctrl_weld.perception.synthetic import (
    LABEL_NONE,
    CameraModel,
    NoiseModel,
    backproject,
    label_kind,
    look_at,
    plan_viewpoints,
    project,
    scan,
)

R = 0.008


def one_bar_cage() -> Cage:
    return Cage([Bar(3, [[0.3, -0.2, 0.05], [0.3, 0.2, 0.05]], R)], [])


def test_d405_intrinsics_and_scaling() -> None:
    cam = CameraModel.d405()
    assert (cam.width, cam.height) == (1280, 720)
    h, v = cam.fov_deg
    assert 85 < h < 92 and 55 < v < 60
    half = cam.scaled(0.5)
    assert (half.width, half.height) == (640, 360)
    assert half.fov_deg == pytest.approx(cam.fov_deg, abs=0.2)


def test_backproject_project_round_trip() -> None:
    cam = CameraModel.d405(0.25)
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.1, 0.5, (cam.height, cam.width)).astype(np.float32)
    depth[5, 7] = 0.0  # invalid pixel is skipped
    T = look_at([0.0, 0.0, 0.5], [0.3, 0.1, 0.0])
    pts_w, flat = backproject(depth, cam.K, T)
    assert len(pts_w) == depth.size - 1
    pts_c = transform_points(np.linalg.inv(T), pts_w)
    uv = project(pts_c, cam.K)
    u, v = flat % cam.width, flat // cam.width
    assert np.allclose(uv, np.column_stack([u, v]), atol=1e-6)
    assert np.allclose(pts_c[:, 2], depth.ravel()[flat], atol=1e-6)


def test_look_at_is_optical_frame() -> None:
    eye, tgt = np.array([0.0, -0.3, 0.4]), np.array([0.3, 0.0, 0.0])
    T = look_at(eye, tgt)
    Rm = T[:3, :3]
    assert np.allclose(Rm.T @ Rm, np.eye(3), atol=1e-12)
    assert np.linalg.det(Rm) == pytest.approx(1.0)
    z = Rm[:, 2]
    assert np.allclose(z, (tgt - eye) / np.linalg.norm(tgt - eye))
    assert Rm[2, 1] < 0  # image y (down) points down in the world


def test_exact_scan_hits_the_bar_surface() -> None:
    cage = one_bar_cage()
    T = look_at([0.3, 0.0, 0.35], [0.3, 0.0, 0.05], up=[0.0, 1.0, 0.0])
    (f,) = scan(cage, [T], CameraModel.d405(0.25), noise=NoiseModel.none(), table=False)
    assert f.points_world is not None and len(f.points_world) > 100
    p = f.points_world
    d = np.linalg.norm(p[:, [0, 2]] - [0.3, 0.05], axis=1)  # distance to the axis
    assert np.abs(d - R).max() < 2e-4  # mesh facets + float32 depth
    kinds = {label_kind(int(lab))[0] for lab in np.unique(f.labels)}
    assert kinds <= {"bar", "none"}
    assert (f.labels[f.depth == 0] == LABEL_NONE).all()


def test_noise_is_seeded_and_scales_with_depth() -> None:
    cage = one_bar_cage()
    T = look_at([0.3, 0.0, 0.35], [0.3, 0.0, 0.05], up=[0.0, 1.0, 0.0])
    cam = CameraModel.d405(0.25)
    a = scan(cage, [T], cam, seed=1, table=True)[0].depth
    b = scan(cage, [T], cam, seed=1, table=True)[0].depth
    c = scan(cage, [T], cam, seed=2, table=True)[0].depth
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    nm = NoiseModel()
    assert nm.sigma(0.5) > nm.sigma(0.2) > 0


def test_plan_viewpoints_count_and_distance() -> None:
    cage = one_bar_cage()
    poses = plan_viewpoints(cage, standoff=0.3, n=5)
    assert len(poses) == 5
    for T in poses:
        assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9)
        assert 0.15 < np.linalg.norm(T[:3, 3] - [0.3, 0.0, 0.05]) < 0.8
