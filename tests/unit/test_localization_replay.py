"""Offline replay of a saved survey session (ctrl_weld.localization.replay)."""

from __future__ import annotations

import json

import numpy as np
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cell import place_cage
from ctrl_weld.hardware import load_cell_config
from ctrl_weld.localization.model_prior import ModelPrior
from ctrl_weld.localization.params import SurveyParams
from ctrl_weld.localization.replay import replay
from ctrl_weld.localization.survey import survey_views
from ctrl_weld.perception.synthetic import CameraModel, NoiseModel, scan


def test_replay_of_a_saved_session(tmp_path):
    model = place_cage(generate_from_config("mat", 0), load_cell_config("default"))
    cam = CameraModel.d405(0.25)
    prior = ModelPrior.from_cage(model)
    views = survey_views(prior, model.T_world_cage, SurveyParams(margin=0.1))
    frames = scan(model, views, cam, seed=0, noise=NoiseModel(), with_points=False)
    for k, f in enumerate(frames):
        np.savez(
            tmp_path / f"view_{k:02d}.npz",
            depth=f.depth,
            K=f.K,
            T_world_cam=f.T_world_cam,
        )
    meta = {
        "cage": "mat",
        "cell": "default",
        "localization": "default",
        "crossings": "top",
        "T_prior": model.T_world_cage.tolist(),
        "camera": {
            "K": cam.K.tolist(),
            "width": cam.width,
            "height": cam.height,
            "min_depth": cam.min_depth,
            "max_depth": cam.max_depth,
        },
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    loc, _ = replay(tmp_path)
    assert loc.ok, loc.global_pose.reason
    d = loc.global_pose.T_world_cage[:3, 3] - model.T_world_cage[:3, 3]
    assert np.linalg.norm(d) < 3e-3
    assert loc.counts()["OK"] > 0
