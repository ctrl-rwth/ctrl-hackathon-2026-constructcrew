"""End-to-end: synthetic scan -> detect -> metrics, at reduced resolution."""

import numpy as np
import pytest
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.eval.metrics import aggregate, crossing_visibility, evaluate_scene
from ctrl_weld.perception.pipeline import PerceptionParams, detect, summary
from ctrl_weld.perception.synthetic import CameraModel, plan_viewpoints, scan


def test_default_config_loads() -> None:
    p = PerceptionParams.load("default")
    assert p.fusion.stride == 2
    assert p.bars.nominal_diameters == (0.008, 0.010, 0.012, 0.016)
    assert "synthetic" in p.extra
    with pytest.raises(KeyError):
        PerceptionParams.from_dict({"bars": {"no_such_param": 1}})


@pytest.mark.parametrize("name", ["beam", "mat"])
def test_end_to_end(name: str) -> None:
    cage = generate_from_config(name, 0)
    frames = scan(cage, plan_viewpoints(cage, 0.35, 8), CameraModel.d405(0.5), seed=0)
    params = PerceptionParams.load("default")
    params.fusion.stride = 1  # 640x360 frames, full use
    det = detect(frames, params)
    s = summary(det)
    assert s["bars"] >= len(cage.bars) - 2
    m = evaluate_scene(det.crossings, cage, visible=crossing_visibility(cage, frames))
    agg = aggregate([m])
    assert agg["crossings"]["recall_visible"] > 0.85
    assert agg["crossings"]["precision"] > 0.9
    assert agg["position_error_mm"]["median"] < 2.0
    assert agg["open"]["recall_visible"] > 0.7
    assert np.isfinite(det.timings["total"])


def test_debug_view_saves_a_recording(tmp_path) -> None:
    from ctrl_weld.perception.debug_view import main

    out = tmp_path / "debug.rrd"
    assert (
        main(
            [
                "--cage",
                "mat",
                "--views",
                "2",
                "--scale",
                "0.25",
                "--mode",
                f"save:{out}",
            ]
        )
        == 0
    )
    assert out.stat().st_size > 1000
