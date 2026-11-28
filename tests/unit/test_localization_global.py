"""Global cage pose (ctrl_weld.localization) on small synthetic grids."""

from __future__ import annotations

import numpy as np
import pytest
from ctrl_weld.cage.as_built import AsBuiltParams, perturb
from ctrl_weld.cage.model import Bar, Cage, Crossing
from ctrl_weld.geometry import transform_from_xyz_rpy
from ctrl_weld.localization.global_pose import (
    estimate_global_pose,
    icp,
    pose_distance,
)
from ctrl_weld.localization.model_prior import ModelPrior, in_plane_angles
from ctrl_weld.localization.params import (
    GlobalParams,
    LocalizationParams,
    SurveyParams,
)
from ctrl_weld.localization.survey import survey_views
from ctrl_weld.perception.fusion import FusionParams, fuse_frames
from ctrl_weld.perception.synthetic import CameraModel, NoiseModel, look_at, scan

R = 0.006  # bar radius [m]
PITCH = 0.1  # m


def grid_cage(nx: int = 6, ny: int = 5, T=None) -> Cage:
    """Flat two-layer grid: bars along x (bottom), bars along y on top."""
    lx, ly = (nx - 1) * PITCH, (ny - 1) * PITCH
    bars, crossings = [], []
    for j in range(ny):
        y = j * PITCH - ly / 2
        bars.append(Bar(j, [[-lx / 2 - 0.05, y, R], [lx / 2 + 0.05, y, R]], R))
    for i in range(nx):
        x = i * PITCH - lx / 2
        bars.append(
            Bar(ny + i, [[x, -ly / 2 - 0.05, 3 * R], [x, ly / 2 + 0.05, 3 * R]], R)
        )
    k = 0
    for j in range(ny):
        for i in range(nx):
            p = [i * PITCH - lx / 2, j * PITCH - ly / 2, 2 * R]
            crossings.append(
                Crossing(k, (j, ny + i), p, [1, 0, 0], [0, 1, 0], [0, 0, 1])
            )
            k += 1
    return Cage(bars, crossings, T_world_cage=np.eye(4) if T is None else T)


T_NOM = transform_from_xyz_rpy([0.7, 0.0, -0.2], [0.0, 0.0, 0.0])
CAM = CameraModel.d405(0.25)
SURVEY = SurveyParams(standoff=0.35, step=(0.3, 0.22), margin=0.1, corner_views=1)


def _scan(gt: Cage, views, seed=0, noise=None):
    frames = scan(
        gt, views, CAM, seed=seed, noise=noise or NoiseModel.none(), with_points=False
    )
    return fuse_frames(frames, FusionParams(voxel=0.002, outlier_std=0.0))


def _moved(T, dx=0.0, dy=0.0, yaw_deg=0.0) -> np.ndarray:
    D = transform_from_xyz_rpy([dx, dy, 0.0], [0.0, 0.0, np.radians(yaw_deg)])
    c = T[:3, 3].copy()
    C, Ci = np.eye(4), np.eye(4)
    C[:3, 3], Ci[:3, 3] = c, -c
    return C @ D @ Ci @ T


def test_params_load_default():
    p = LocalizationParams.load("default")
    assert p.global_.shift_step <= 0.5 * PITCH
    assert p.global_.max_corr[0] > p.global_.max_corr[1]
    with pytest.raises(KeyError):
        LocalizationParams.from_dict({"global": {"nope": 1}})


def test_in_plane_angles_finds_two_directions():
    rng = np.random.default_rng(0)
    a = np.r_[np.full(300, 0.3), np.full(200, 0.3 + np.pi / 2)] + rng.normal(
        0, 0.01, 500
    )
    dirs = np.stack([np.cos(a), np.sin(a), np.zeros(500)], 1) * rng.choice(
        [-1, 1], (500, 1)
    )
    out = in_plane_angles(dirs)
    assert len(out) == 2
    assert abs(out[0] - 0.3) < np.radians(1.0)
    assert abs(out[1] - (0.3 + np.pi / 2)) < np.radians(1.0)


def test_icp_converges_from_small_offset():
    model = grid_cage(T=T_NOM)
    prior = ModelPrior.from_cage(model)
    views = survey_views(prior, T_NOM, SURVEY)
    cloud = _scan(model, views)
    T0 = _moved(T_NOM, 0.02, -0.015, 3.0)
    r = icp(prior, cloud.points, cloud.view_dirs, T0, 25, GlobalParams())
    d, a = pose_distance(r.T, T_NOM, prior.center())
    assert d < 1e-3 and a < 0.1
    assert r.rms < 1e-3


@pytest.mark.parametrize(
    "dx,dy,yaw", [(0.07, 0.0, 0.0), (-0.12, 0.08, 12.0), (0.18, -0.15, -18.0)]
)
def test_global_pose_beats_grid_aliasing(dx, dy, yaw):
    """The prior is more than half a pitch off: plain ICP would lock on a wrong bar."""
    model = grid_cage(T=T_NOM)
    gt = Cage(model.bars, model.crossings, T_world_cage=_moved(T_NOM, dx, dy, yaw))
    prior = ModelPrior.from_cage(model)
    views = survey_views(prior, T_NOM, SURVEY)
    cloud = _scan(gt, views, noise=NoiseModel())
    res = estimate_global_pose(cloud, prior, T_NOM, views, CAM)
    assert res.ok, res.reason
    d, a = pose_distance(res.T_world_cage, gt.T_world_cage, prior.center())
    assert d < 2e-3 and a < 0.3
    assert res.margin >= 0.1


def test_no_corner_in_view_is_ambiguous_not_wrong():
    """Only the inside of a large grid is seen: shifts by a pitch are indistinguishable."""
    model = grid_cage(16, 16, T=T_NOM)
    gt = Cage(model.bars, model.crossings, T_world_cage=_moved(T_NOM, 0.03, 0.02, 0.0))
    prior = ModelPrior.from_cage(model)
    c = T_NOM[:3, 3] + [0.0, 0.0, 4 * R]
    views = [look_at(c + [0.0, 0.0, 0.2], c, [1.0, 0.0, 0.0])]
    cloud = _scan(gt, views)
    res = estimate_global_pose(cloud, prior, T_NOM, views, CAM)
    assert res.status == "AMBIGUOUS"


def test_too_few_points_fails():
    model = grid_cage(T=T_NOM)
    prior = ModelPrior.from_cage(model)
    res = estimate_global_pose(np.zeros((10, 3)), prior, T_NOM, [], CAM)
    assert res.status == "FAILED"


def test_predict_visible_matches_scan():
    model = grid_cage(T=T_NOM)
    prior = ModelPrior.from_cage(model)
    views = survey_views(prior, T_NOM, SURVEY)
    pred = prior.predict_visible(T_NOM, views, CAM, stride=4)
    cloud = _scan(model, views)
    from scipy.spatial import cKDTree

    d, _ = cKDTree(cloud.points).query(pred)
    assert len(pred) > 100
    assert np.mean(d < 0.004) > 0.95


def test_survey_views_reachable_and_see_a_corner():
    model = grid_cage(T=T_NOM)
    prior = ModelPrior.from_cage(model)
    views = survey_views(prior, T_NOM, SURVEY)
    assert len(views) >= 3
    r = np.array([np.linalg.norm(T[:2, 3]) for T in views])
    assert np.all((r >= SURVEY.min_reach - 1e-9) & (r <= SURVEY.max_reach + 1e-9))
    # Last view is the oblique corner view: optical axis not straight down.
    assert views[-1][2, 2] > -0.9


def test_perturb_moves_crossings_with_bars_and_drops_missing():
    model = grid_cage(T=T_NOM)
    gt, T_off = perturb(model, 3, AsBuiltParams(bar_shift=0.01, missing_bars=2))
    assert np.allclose(gt.T_world_cage, T_off @ model.T_world_cage)
    assert len(gt.bars) == len(model.bars) - 2
    missing = set(gt.meta["as_built"]["missing_bar_ids"])
    assert len(missing) == 2
    assert all(not (set(c.bar_ids) & missing) for c in gt.crossings)
    bars = {b.id: b for b in gt.bars}
    for c in gt.crossings:
        a, b = (bars[i] for i in c.bar_ids)
        # Bars along x move in y, bars along y move in x: the crossing follows both.
        assert abs(c.point[1] - a.points[0, 1]) < 1e-9
        assert abs(c.point[0] - b.points[0, 0]) < 1e-9
    gt2, _ = perturb(model, 3, AsBuiltParams(bar_shift=0.01, missing_bars=2))
    assert np.allclose(gt2.T_world_cage, gt.T_world_cage)
