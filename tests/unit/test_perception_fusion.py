import numpy as np
from ctrl_weld.cage.model import Bar, Cage
from ctrl_weld.perception.fusion import (
    FusionParams,
    fuse_frames,
    remove_flying_pixels,
    voxel_keys,
)
from ctrl_weld.perception.synthetic import CameraModel, NoiseModel, look_at, scan

R = 0.008


def test_remove_flying_pixels_keeps_thin_foreground() -> None:
    d = np.full((5, 7), 0.5, dtype=np.float32)
    d[:, :3] = 0.3  # foreground block (edge at column 2/3)
    d[2, 3] = 0.4  # mixed pixel between 0.3 and 0.5
    d[:, 5] = 0.45  # thin structure in front of the background
    out = remove_flying_pixels(d, 0.004)
    assert out[2, 3] == 0.0
    assert (out[:, 5] == np.float32(0.45)).all()
    assert (out[:, :3] == np.float32(0.3)).all()
    assert np.array_equal(remove_flying_pixels(d, 0.0), d)


def test_voxel_keys_unique_per_voxel() -> None:
    p = np.array([[0.0001, 0, 0], [0.0009, 0, 0], [0.0011, 0, 0], [-0.0001, 0, 0]])
    k = voxel_keys(p, 0.001)
    assert k[0] == k[1] and len(set(k.tolist())) == 3


def test_fused_frames_land_in_world_and_drop_table() -> None:
    cage = Cage([Bar(0, [[0.4, -0.15, 0.05], [0.4, 0.15, 0.05]], R)], [])
    poses = [
        look_at([0.4, 0.0, 0.35], [0.4, 0.0, 0.05], up=[0.0, 1.0, 0.0]),
        look_at([0.2, 0.05, 0.3], [0.4, 0.0, 0.05]),
    ]
    frames = scan(cage, poses, CameraModel.d405(0.25), noise=NoiseModel.none())
    fc = fuse_frames(frames, FusionParams(voxel=0.001, outlier_std=0.0))
    assert fc.plane is not None and abs(fc.plane[3]) < 1e-3  # table z = 0
    assert len(fc) > 200
    d = np.linalg.norm(fc.points[:, [0, 2]] - [0.4, 0.05], axis=1)
    assert np.percentile(np.abs(d - R), 95) < 1e-3  # all on the bar, no table
    assert fc.ranges is not None and np.all((fc.ranges > 0.2) & (fc.ranges < 0.4))
    # view directions point from the surface to a camera (outward hemisphere)
    out = fc.points - np.column_stack(
        [np.full(len(fc), 0.4), fc.points[:, 1], np.full(len(fc), 0.05)]
    )
    assert np.mean(np.einsum("ij,ij->i", out, fc.view_dirs) > 0) > 0.95
    assert set(np.unique(fc.support)) <= {1, 2}
