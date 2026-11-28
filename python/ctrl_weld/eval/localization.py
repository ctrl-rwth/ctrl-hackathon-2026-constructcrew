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

With an OK global pose, the crossings to visit (``--crossings weld``: the
top-layer weld checkerboard of :func:`ctrl_weld.cage.grid.weld_split`;
``top``; ``all``) are refined, and each is compared with its ground truth:
position error of OK crossings, **false OK** (OK but > 3 mm off, on a missing
bar, or with a real gap above ``gap_limit``), OK recall over the seen and
weldable ones, and whether planted gaps and missing bars were skipped.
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
from ctrl_weld.cage.grid import grid_indices, weld_split
from ctrl_weld.cell import place_cage
from ctrl_weld.eval.run import parse_seeds
from ctrl_weld.geometry import invert_transform, transform_points
from ctrl_weld.hardware import load_cell_config
from ctrl_weld.localization.global_pose import pose_distance
from ctrl_weld.localization.model_prior import ModelPrior
from ctrl_weld.localization.params import LocalizationParams
from ctrl_weld.localization.pipeline import localize
from ctrl_weld.localization.survey import survey_views
from ctrl_weld.perception.fusion import FusionParams, fuse_frames
from ctrl_weld.perception.synthetic import CameraModel, NoiseModel, project, scan

FALSE_OK_MM = 3.0  # an OK crossing further off than this is a false OK [mm]


@dataclass
class CrossingResult:
    seed: int
    model_id: int
    label: str
    status: str
    reason: str
    err_mm: float  # |measured - ground truth| (nan without a measurement)
    gt_gap_mm: float  # nan if a bar is missing
    present: bool  # both bars exist in the ground truth
    covered: bool  # the ground-truth point is inside a survey view's frustum and range
    seen: bool  # >= 20 cloud points within 15 mm of the ground-truth point
    planted_gap: bool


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
    t_refine_s: float = 0.0
    crossings: list[CrossingResult] | None = None
    bar_err_mm: list[float] | None = (
        None  # as-built bar estimate vs ground truth, per bar (max over its points)
    )

    @property
    def correct(self) -> bool:
        """Right grid hypothesis: well inside half a bar pitch."""
        return self.t_err_mm < 20.0 and self.r_err_deg < 2.0


def _covered(points, views, camera: CameraModel) -> np.ndarray:
    out = np.zeros(len(points), dtype=bool)
    for T in views:
        pc = transform_points(invert_transform(T), points)
        z = pc[:, 2]
        uv = project(np.where(z[:, None] > 1e-6, pc, 1.0), camera.K)
        out |= (
            (z >= camera.min_depth)
            & (z <= camera.max_depth)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < camera.width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < camera.height)
        )
    return out


def select_crossings(model, which: str) -> list[int]:
    if which == "weld":
        return weld_split(model, layer="top").weld
    if which == "top":
        return [i for i, g in grid_indices(model).items() if g.layer == "top"]
    return [c.id for c in model.crossings]


def run_seed(
    cage_name: str,
    cell_name: str,
    seed: int,
    params: LocalizationParams,
    as_built: AsBuiltParams,
    camera: CameraModel,
    noise: NoiseModel,
    which: str = "weld",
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
    ids = select_crossings(model, which)
    loc = localize(
        cloud, model, model.T_world_cage, views, camera, params, ids, prior=prior
    )
    res = loc.global_pose
    center = prior.center()
    te, re = pose_distance(res.T_world_cage, gt.T_world_cage, center)
    oe, od = pose_distance(model.T_world_cage, gt.T_world_cage, center)
    out = LocResult(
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
        loc.timings["global"],
        loc.timings["refine"],
    )
    if not loc.crossings:
        return out
    if not gt.meta["as_built"].get("sag") and not gt.meta["as_built"].get("gap_ids"):
        est = {b.id: b for b in loc.as_built_bars(model)}
        errs = []
        for b in gt.bars:  # rigid per-bar shifts: points correspond one to one
            P = transform_points(gt.T_world_cage, b.points)
            Q = est[b.id].points
            if len(P) == len(Q):
                errs.append(float(np.linalg.norm(P - Q, axis=1).max() * 1e3))
        out.bar_err_mm = errs
    ab = gt.meta["as_built"]
    gt_c = {c.id: c for c in gt.crossings}
    mod_c = {c.id: c for c in model.crossings}
    labels = {i: g.label for i, g in grid_indices(model).items()}
    gt_pts = np.array(
        [
            transform_points(gt.T_world_cage, gt_c[r.model_id].point)
            if r.model_id in gt_c
            else transform_points(gt.T_world_cage, mod_c[r.model_id].point)
            for r in loc.crossings
        ]
    )
    cov = _covered(gt_pts, views, camera)
    from scipy.spatial import cKDTree

    tree = cKDTree(cloud.points)
    n_near = np.array([len(x) for x in tree.query_ball_point(gt_pts, 0.015)])
    rows = []
    for k, r in enumerate(loc.crossings):
        present = r.model_id in gt_c
        err = (
            float(np.linalg.norm(r.point - gt_pts[k]) * 1e3)
            if r.point is not None and present
            else float("nan")
        )
        g = ab["gaps"].get(r.model_id) if present else None
        rows.append(
            CrossingResult(
                seed,
                r.model_id,
                labels.get(r.model_id, ""),
                r.status,
                r.reason,
                err,
                float("nan") if g is None else g * 1e3,
                present,
                bool(cov[k]),
                bool(n_near[k] >= 20),
                r.model_id in ab["gap_ids"],
            )
        )
    out.crossings = rows
    return out


def summarize_crossings(results: list[LocResult], gap_limit_mm: float) -> dict:
    rows = [c for r in results for c in (r.crossings or [])]
    if not rows:
        return {}
    ok = [c for c in rows if c.status == "OK"]

    def weldable(c):
        return c.present and not (c.gt_gap_mm > gap_limit_mm)

    false_ok = [c for c in ok if not weldable(c) or not (c.err_mm <= FALSE_OK_MM)]
    target = [c for c in rows if c.seen and weldable(c)]
    planted = [c for c in rows if c.planted_gap and c.seen]
    missing = [c for c in rows if not c.present and c.covered]
    return {
        "crossings": len(rows),
        "covered": sum(c.covered for c in rows),
        "seen": sum(c.seen for c in rows),
        "OK": len(ok),
        "REVIEW": sum(c.status == "REVIEW" for c in rows),
        "SKIP": sum(c.status == "SKIP" for c in rows),
        "ok_recall_seen_weldable": len([c for c in target if c.status == "OK"])
        / max(len(target), 1),
        "false_ok": len(false_ok),
        "err_mm_ok": _stats(np.array([c.err_mm for c in ok if c.present])),
        "planted_gaps_seen": len(planted),
        "planted_gaps_skipped_gap": sum(
            c.status == "SKIP" and "gap" in c.reason for c in planted
        ),
        "missing_bar_covered": len(missing),
        "missing_bar_skipped": sum(c.status == "SKIP" for c in missing),
        "reasons": _reason_counts(rows),
        "as_built_bar_err_mm": _stats(
            np.array([e for r in results for e in (r.bar_err_mm or [])])
        ),
    }


def _reason_counts(rows) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in rows:
        if c.status == "OK":
            continue
        for part in c.reason.split(", "):
            key = part.split(" (")[0].split(" ")[0] if part else "?"
            key = f"{c.status}:{key}"
            out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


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
        "t_refine_s_median": float(np.median([r.t_refine_s for r in results])),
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
    ap.add_argument("--sag", type=float, default=None, help="max cage sag [m]")
    ap.add_argument("--gaps", type=int, default=None, help="planted gaps")
    ap.add_argument("--crossings", default="weld", choices=["weld", "top", "all"])
    ap.add_argument("--verbose", action="store_true", help="print non-OK crossings")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    params = LocalizationParams.load(a.config)
    over = {
        "shift": a.shift,
        "yaw_deg": a.yaw,
        "bar_shift": a.bar_shift,
        "missing_bars": a.missing,
        "sag": a.sag,
        "gaps": a.gaps,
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
        r = run_seed(a.cage, a.cell, s, params, ab, camera, noise, a.crossings)
        results.append(r)
        flag = "" if r.correct or r.status != "OK" else "  <-- WRONG"
        print(
            f"seed {s:3d}: {r.status:9s} err {r.t_err_mm:6.1f} mm {r.r_err_deg:5.2f} deg"
            f" | prior off {r.offset_mm:5.0f} mm {r.offset_deg:5.1f} deg"
            f" | score {r.score:.2f} margin {r.margin:.2f} | {r.n_views} views"
            f" {r.n_points} pts | scan {r.t_scan_s:.1f} s loc {r.t_loc_s:.1f} s"
            f"{flag} {r.reason}"
        )
        if r.crossings:
            cs = r.crossings
            n_ok = sum(c.status == "OK" for c in cs)
            errs = [c.err_mm for c in cs if c.status == "OK" and c.present]
            print(
                f"          crossings: {len(cs)} planned, {sum(c.seen for c in cs)} seen,"
                f" OK {n_ok} REVIEW {sum(c.status == 'REVIEW' for c in cs)}"
                f" SKIP {sum(c.status == 'SKIP' for c in cs)}"
                f" | err max {max(errs, default=float('nan')):.2f} mm"
                f" | refine {r.t_refine_s:.1f} s"
            )
            if a.verbose:
                for c in cs:
                    if c.status != "OK" or not (c.err_mm <= FALSE_OK_MM):
                        print(
                            f"            {c.label:4s} {c.status:6s} err {c.err_mm:5.2f}"
                            f" gt gap {c.gt_gap_mm:5.2f} seen {c.seen:d} | {c.reason}"
                        )
    summ = summarize(results)
    summ["refine"] = summarize_crossings(results, params.refine.gap_limit * 1e3)
    print(json.dumps(summ, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"summary": summ, "seeds": [asdict(r) for r in results]}, f)
    bad = summ["wrong_but_ok"] or summ["refine"].get("false_ok", 0)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
