"""Evaluate cage localization on synthetic scans of perturbed cages.

Usage::

    python -m ctrl_weld.eval.localization --cage st1000 --cell test_stand_short \
        --seeds 0-19 [--scale 0.5] [--config default] [--json out.json]

Per seed: the model cage is placed by the cell (``cage_support``), an as-built
ground truth is drawn (:func:`ctrl_weld.cage.as_built.perturb`: pose offset,
per-bar shifts), survey views are planned from the **model** pose (the
prior), noisy depth frames of the **ground truth** are rendered with the
synthetic D405 camera, fused, and the global pose is estimated from the
model. Errors are measured against the ground-truth ``T_world_cage``
(rule 3: ground truth for metrics only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ctrl_weld.cage.as_built import AsBuiltParams, perturb
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cell import place_cage
from ctrl_weld.eval.run import parse_seeds
from ctrl_weld.hardware import load_cell_config
from ctrl_weld.localization.global_pose import estimate_global_pose, pose_distance
from ctrl_weld.localization.model_prior import ModelPrior
from ctrl_weld.localization.params import LocalizationParams
from ctrl_weld.localization.survey import survey_views
from ctrl_weld.perception.fusion import FusionParams, fuse_frames
from ctrl_weld.perception.synthetic import CameraModel, NoiseModel, scan


@dataclass
class LocResult:
    seed: int
    status: str
    reason: str
    t_err_mm: float  # cage centre position error
    r_err_deg: float
    offset_mm: float  # size of the applied pose offset (prior error)
    offset_deg: float
    score: float
    margin: float
    n_views: int
    n_points: int
    hypotheses: int
    t_scan_s: float
    t_loc_s: float

    @property
    def correct(self) -> bool:
        """Right grid hypothesis: well inside half a bar pitch."""
        return self.t_err_mm < 20.0 and self.r_err_deg < 2.0


def run_seed(
    cage_name: str,
    cell_name: str,
    seed: int,
    params: LocalizationParams,
    as_built: AsBuiltParams,
    camera: CameraModel,
    noise: NoiseModel,
) -> LocResult:
    model = place_cage(
        generate_from_config(cage_name, seed), load_cell_config(cell_name)
    )
    gt, _ = perturb(model, seed, as_built)
    prior = ModelPrior.from_cage(model, params.model.sample_step)
    views = survey_views(prior, model.T_world_cage, params.survey)
    t0 = time.perf_counter()
    frames = scan(gt, views, camera, seed=seed, noise=noise, with_points=False)
    cloud = fuse_frames(frames, FusionParams(voxel=0.002, outlier_std=0.0))
    t1 = time.perf_counter()
    res = estimate_global_pose(
        cloud, prior, model.T_world_cage, views, camera, params.global_
    )
    t2 = time.perf_counter()
    center = prior.center()
    te, re = pose_distance(res.T_world_cage, gt.T_world_cage, center)
    oe, od = pose_distance(model.T_world_cage, gt.T_world_cage, center)
    return LocResult(
        seed,
        res.status,
        res.reason,
        te * 1e3,
        re,
        oe * 1e3,
        od,
        res.score,
        res.margin,
        len(views),
        res.n_points,
        len(res.hypotheses),
        t1 - t0,
        t2 - t1,
    )


def summarize(results: list[LocResult]) -> dict[str, Any]:
    ok = [r for r in results if r.status == "OK"]
    wrong_ok = [r for r in ok if not r.correct]
    t = np.array([r.t_err_mm for r in ok]) if ok else np.zeros(0)
    a = np.array([r.r_err_deg for r in ok]) if ok else np.zeros(0)
    return {
        "scenes": len(results),
        "ok": len(ok),
        "ambiguous": sum(r.status == "AMBIGUOUS" for r in results),
        "failed": sum(r.status == "FAILED" for r in results),
        "correct_hypothesis": sum(r.correct for r in results),
        "wrong_but_ok": len(wrong_ok),
        "t_err_mm": _stats(t),
        "r_err_deg": _stats(a),
        "margin_min": float(min((r.margin for r in ok), default=float("nan"))),
        "t_loc_s_median": float(np.median([r.t_loc_s for r in results])),
        "views_median": float(np.median([r.n_views for r in results])),
    }


def _stats(x: np.ndarray) -> dict[str, float]:
    if len(x) == 0:
        return {}
    return {
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "max": float(x.max()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cage", default="st1000")
    ap.add_argument("--cell", default="test_stand_short")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--config", default="default")
    ap.add_argument("--scale", type=float, default=0.5, help="camera resolution scale")
    ap.add_argument("--shift", type=float, default=None, help="max prior shift [m]")
    ap.add_argument("--yaw", type=float, default=None, help="max prior yaw [deg]")
    ap.add_argument(
        "--bar-shift", type=float, default=None, help="max per-bar shift [m]"
    )
    ap.add_argument("--missing", type=int, default=None, help="bars removed")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    params = LocalizationParams.load(a.config)
    over = {
        "shift": a.shift,
        "yaw_deg": a.yaw,
        "bar_shift": a.bar_shift,
        "missing_bars": a.missing,
    }
    ab = AsBuiltParams(**{k: v for k, v in over.items() if v is not None})
    camera = CameraModel.d405(a.scale)
    noise = NoiseModel()
    seeds = parse_seeds(a.seeds)
    print(
        f"== localization {a.cage} on {a.cell}, seeds {a.seeds} ({len(seeds)} scenes)"
    )
    results = []
    for s in seeds:
        r = run_seed(a.cage, a.cell, s, params, ab, camera, noise)
        results.append(r)
        flag = "" if r.correct or r.status != "OK" else "  <-- WRONG"
        print(
            f"seed {s:3d}: {r.status:9s} err {r.t_err_mm:6.1f} mm {r.r_err_deg:5.2f} deg"
            f" | prior off {r.offset_mm:5.0f} mm {r.offset_deg:5.1f} deg"
            f" | score {r.score:.2f} margin {r.margin:.2f} | {r.n_views} views"
            f" {r.n_points} pts | scan {r.t_scan_s:.1f} s loc {r.t_loc_s:.1f} s"
            f"{flag} {r.reason}"
        )
    summ = summarize(results)
    print(json.dumps(summ, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"summary": summ, "seeds": [asdict(r) for r in results]}, f)
    return 0 if summ["wrong_but_ok"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
