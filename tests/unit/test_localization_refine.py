"""Per-crossing refinement, grid split and as-built plants (ctrl_weld.localization)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from ctrl_weld.cage.as_built import AsBuiltParams, perturb
from ctrl_weld.cage.grid import grid_indices, weld_split
from ctrl_weld.cage.model import Cage
from ctrl_weld.geometry import transform_from_xyz_rpy, transform_points
from ctrl_weld.localization.model_prior import ModelPrior
from ctrl_weld.localization.params import RefineParams, SurveyParams
from ctrl_weld.localization.pipeline import localize
from ctrl_weld.localization.refine import (
    OK,
    REVIEW,
    SKIP,
    BarFit,
    RefinedCrossing,
    _neighbour_check,
    refine_crossings,
)
from ctrl_weld.localization.survey import survey_views
from ctrl_weld.perception.fusion import FusionParams, fuse_frames
from ctrl_weld.perception.synthetic import CameraModel, NoiseModel, scan
from loc_fixtures import R, grid_cage

T_NOM = transform_from_xyz_rpy([0.7, 0.0, -0.2], [0.0, 0.0, 0.0])
CAM = CameraModel.d405(0.5)
SURVEY = SurveyParams(standoff=0.3, step=(0.25, 0.18), margin=0.05, corner_views=0)
NOMOVE = {"shift": 0.0, "yaw_deg": 0.0, "dz": 0.0, "tilt_deg": 0.0, "bar_shift": 0.0}


def _cloud(gt: Cage, model: Cage, noise=None, seed=0):
    prior = ModelPrior.from_cage(model)
    views = survey_views(prior, model.T_world_cage, SURVEY)
    frames = scan(gt, views, CAM, seed=seed, noise=noise or NoiseModel.none())
    return fuse_frames(frames, FusionParams(voxel=0.002, outlier_std=0.0)), views


def _inner(model: Cage) -> list[int]:
    return [i for i, g in grid_indices(model).items() if not g.edge]


def _replace_bar(cage: Cage, bar_id: int, dxyz) -> Cage:
    bars = [
        dataclasses.replace(b, points=b.points + np.asarray(dxyz))
        if b.id == bar_id
        else b
        for b in cage.bars
    ]
    return Cage(bars, cage.crossings, T_world_cage=cage.T_world_cage)


def _gt_point(gt: Cage, cid: int) -> np.ndarray:
    c = next(c for c in gt.crossings if c.id == cid)
    return transform_points(gt.T_world_cage, c.point)


def test_exact_grid_all_ok_and_accurate():
    model = grid_cage(T=T_NOM)
    cloud, _ = _cloud(model, model, noise=NoiseModel())
    ids = _inner(model)
    res = refine_crossings(cloud, model, T_NOM, RefineParams(), ids)
    assert [r.model_id for r in res] == ids
    for r in res:
        assert r.status == OK, r.reason
        assert np.linalg.norm(r.point - _gt_point(model, r.model_id)) < 0.8e-3
        assert abs(r.gap) < 1.0e-3
        assert r.normal[2] > 0.99


def test_hand_placed_bar_is_found_with_its_shift():
    model = grid_cage(T=T_NOM)
    gt = _replace_bar(model, 2, [0.0, 0.015, 0.0])  # bar along x, 15 mm in +y
    moved = [c.id for c in model.crossings if 2 in c.bar_ids]
    gt.crossings = [
        dataclasses.replace(c, point=c.point + [0.0, 0.015, 0.0])
        if c.id in moved
        else c
        for c in model.crossings
    ]
    cloud, _ = _cloud(gt, model)
    ids = [i for i in _inner(model) if i in moved]
    for r in refine_crossings(cloud, model, T_NOM, RefineParams(), ids):
        assert r.status == OK, r.reason
        assert abs(r.shift - 0.015) < 1.5e-3
        assert np.linalg.norm(r.point - _gt_point(gt, r.model_id)) < 1e-3


@pytest.mark.parametrize("lift,status", [(0.002, OK), (0.005, SKIP)])
def test_gap_is_measured_and_gated(lift, status):
    model = grid_cage(T=T_NOM)
    bar = 5 + 2  # third bar along y (outer layer)
    gt = _replace_bar(model, bar, [0.0, 0.0, lift])
    cloud, _ = _cloud(gt, model)
    ids = [c.id for c in model.crossings if bar in c.bar_ids and c.id in _inner(model)]
    for r in refine_crossings(cloud, model, T_NOM, RefineParams(), ids):
        assert r.status == status, r.reason
        assert abs(r.gap - lift) < 0.8e-3
        if status == SKIP:
            assert "gap" in r.reason


def test_missing_bar_is_skipped_with_reason():
    model = grid_cage(T=T_NOM)
    bar = 5 + 3
    gt = Cage([b for b in model.bars if b.id != bar], [], T_world_cage=T_NOM)
    cloud, _ = _cloud(gt, model)
    ids = [c.id for c in model.crossings if bar in c.bar_ids and c.id in _inner(model)]
    res = refine_crossings(cloud, model, T_NOM, RefineParams(), ids)
    assert res and all(r.status == SKIP and r.reason == "bar missing" for r in res)


def test_sag_and_no_points():
    model = grid_cage(T=T_NOM)
    gt, _ = perturb(model, 0, AsBuiltParams(**NOMOVE, sag=0.015))
    cloud, _ = _cloud(gt, model)
    ids = _inner(model)
    for r in refine_crossings(cloud, model, T_NOM, RefineParams(), ids):
        assert r.status == OK, r.reason
        assert np.linalg.norm(r.point - _gt_point(gt, r.model_id)) < 1e-3
    empty = refine_crossings(np.zeros((0, 3)), model, T_NOM, RefineParams(), ids[:2])
    assert all(r.status == SKIP and r.reason == "not seen" for r in empty)


def test_neighbour_outlier_drops_to_review():
    model = grid_cage(T=T_NOM)
    # Three crossings along bar 0 (along x): ids 1, 2, 3 at x = -0.15, -0.05, 0.05.
    res = []
    for cid in (1, 2, 3):
        c = model.crossings[cid]
        p = transform_points(T_NOM, c.point)
        fa = BarFit(200, 2, p - [0, 0, R], np.array([1.0, 0, 0]), 0.001)
        fb = BarFit(200, 2, p + [0, 0, R], np.array([0, 1.0, 0]), 0.001)
        res.append(RefinedCrossing(cid, c.bar_ids, OK, fit_a=fa, fit_b=fb))
    res[1].fit_a.point = res[1].fit_a.point + [0.0, 0.005, 0.0]
    _neighbour_check(res, model, RefineParams())
    assert [r.status for r in res] == [OK, REVIEW, OK]
    assert "neighbour" in res[1].reason


def test_pipeline_end_to_end_from_a_moved_prior():
    model = grid_cage(T=T_NOM)
    T_gt = transform_from_xyz_rpy([0.74, 0.03, -0.2], [0.0, 0.0, np.radians(8.0)])
    gt = Cage(model.bars, model.crossings, T_world_cage=T_gt)
    prior = ModelPrior.from_cage(model)
    views = survey_views(prior, T_NOM, SurveyParams(standoff=0.35, margin=0.1))
    frames = scan(gt, views, CAM, seed=0, noise=NoiseModel())
    cloud = fuse_frames(frames, FusionParams(voxel=0.002, outlier_std=0.0))
    ids = _inner(model)
    loc = localize(cloud, model, T_NOM, views, CAM, crossing_ids=ids, prior=prior)
    assert loc.ok
    assert loc.counts()["OK"] >= len(ids) - 2
    measured = loc.as_cage(model)
    assert np.allclose(measured.T_world_cage, loc.global_pose.T_world_cage)
    for c in measured.crossings:
        assert (
            np.linalg.norm(
                transform_points(T_gt, model.crossings[c.id].point)
                - transform_points(measured.T_world_cage, c.point)
            )
            < 1e-3
        )
    assert set(measured.meta["localization"]["crossings"]) == set(ids)


def test_weld_split_st1000_counts_and_labels():
    model = grid_cage(17, 11)
    split = weld_split(model)
    assert (len(split.tie), len(split.weld), len(split.untouched)) == (52, 67, 68)
    assert len(weld_split(model, parity=0).weld) == 68
    g = grid_indices(model)
    assert g[0].label == "A1" and g[0].edge
    assert g[16 + 17 * 10].label == "K17"
    assert all((g[i].i + g[i].j) % 2 == 1 for i in split.weld)


def test_two_layers_are_split_by_height():
    a = grid_cage(4, 3)
    b = grid_cage(4, 3)
    off = len(a.crossings)
    bars = a.bars + [
        dataclasses.replace(x, id=x.id + 100, points=x.points + [0, 0, 0.3])
        for x in b.bars
    ]
    crossings = a.crossings + [
        dataclasses.replace(
            c,
            id=c.id + off,
            bar_ids=(c.bar_ids[0] + 100, c.bar_ids[1] + 100),
            point=c.point + [0, 0, 0.3],
        )
        for c in b.crossings
    ]
    g = grid_indices(Cage(bars, crossings))
    assert sum(x.layer == "top" for x in g.values()) == 12
    assert sum(x.layer == "bottom" for x in g.values()) == 12


def test_perturb_plants_gaps_and_records_them():
    model = grid_cage(8, 6, T=T_NOM)
    gt, _ = perturb(model, 1, AsBuiltParams(**NOMOVE, gaps=2))
    ab = gt.meta["as_built"]
    assert len(ab["gap_ids"]) == 2
    for cid in ab["gap_ids"]:
        assert 0.005 - 1e-4 <= ab["gaps"][cid] <= 0.008 + 1e-4
    others = [g for cid, g in ab["gaps"].items() if cid not in ab["gap_ids"]]
    assert max(others) < 0.005 and min(others) > -1e-6


def test_as_built_bars_follow_the_measured_shift():
    model = grid_cage(T=T_NOM)
    gt = _replace_bar(model, 2, [0.0, 0.008, 0.0])
    prior = ModelPrior.from_cage(model)
    views = survey_views(prior, T_NOM, SurveyParams(standoff=0.35, margin=0.1))
    frames = scan(gt, views, CAM, seed=0, noise=NoiseModel.none())
    cloud = fuse_frames(frames, FusionParams(voxel=0.002, outlier_std=0.0))
    loc = localize(
        cloud, model, T_NOM, views, CAM, crossing_ids=_inner(model), prior=prior
    )
    assert loc.ok
    bars = {b.id: b for b in loc.as_built_bars(model)}
    moved = bars[2].points[0] - transform_points(
        loc.global_pose.T_world_cage, model.bar(2).points[0]
    )
    assert abs(moved[1] - 0.008) < 1.5e-3
    still = bars[0].points[0] - transform_points(
        loc.global_pose.T_world_cage, model.bar(0).points[0]
    )
    assert np.linalg.norm(still) < 1.5e-3
