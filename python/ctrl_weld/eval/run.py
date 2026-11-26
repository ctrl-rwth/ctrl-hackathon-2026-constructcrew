"""Evaluate perception v0 on synthetic scans of generated cages.

Usage::

    python -m ctrl_weld.eval.run --cage beam --seeds 0-19 [--views 8] \
        [--scale 1.0] [--config default] [--json out.json]

Per seed: generate the cage (``configs/cage/<cage>.yaml``), plan ``views``
camera poses around it, render noisy depth frames with the synthetic D405-like
camera (seeded), run :func:`ctrl_weld.perception.pipeline.detect` and compare
with the generator ground truth (:mod:`ctrl_weld.eval.metrics`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.eval.metrics import (
    SceneMetrics,
    aggregate,
    crossing_visibility,
    evaluate_scene,
)
from ctrl_weld.perception.pipeline import PerceptionParams, detect
from ctrl_weld.perception.synthetic import (
    CameraModel,
    NoiseModel,
    plan_viewpoints,
    scan,
)


def parse_seeds(text: str) -> list[int]:
    """``"0-9"``, ``"3"``, ``"0,2,5-7"`` -> list of ints."""
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _synthetic(params: PerceptionParams) -> dict[str, Any]:
    return dict(params.extra.get("synthetic", {}) or {})


def run_scene(
    cage_name: str,
    seed: int,
    params: PerceptionParams,
    views: int | None = None,
    scale: float | None = None,
    gate: float = 0.02,
) -> SceneMetrics:
    """Generate, scan, detect and score one scene."""
    syn = _synthetic(params)
    cam_cfg = dict(syn.get("camera", {}) or {})
    if scale is not None:
        cam_cfg["scale"] = scale
    camera = CameraModel.from_dict(cam_cfg)
    noise_cfg = syn.get("noise", "default")
    noise = (
        NoiseModel()
        if noise_cfg in (None, "default")
        else NoiseModel.from_dict(noise_cfg)
    )
    n_views = int(views if views is not None else syn.get("views", 8))
    standoff = float(syn.get("standoff", 0.35))

    cage = generate_from_config(cage_name, seed)
    t0 = time.perf_counter()
    poses = plan_viewpoints(cage, standoff, n_views)
    frames = scan(cage, poses, camera, seed=seed, noise=noise, with_points=False)
    t_scan = time.perf_counter() - t0
    visible = crossing_visibility(cage, frames)
    det = detect(frames, params)
    timings = {"scan": t_scan, **det.timings}
    return evaluate_scene(det.crossings, cage, gate, visible, timings)


def _fmt(x: float, nd: int = 3) -> str:
    return "nan" if not np.isfinite(x) else f"{x:.{nd}f}"


def report(summary: dict[str, Any], title: str = "") -> str:
    """Human-readable summary."""
    c, o = summary["crossings"], summary["open"]
    pe, ne = summary["position_error_mm"], summary["normal_error_deg"]
    conf = summary["confusion"]
    lines = [
        f"== {title} ({summary['scenes']} scenes)",
        (
            f"crossings: gt {c['gt']} (visible {c['gt_visible']}), detected {c['detected']}, "
            f"matched {c['matched']} -> recall {_fmt(c['recall'])} "
            f"(visible {_fmt(c['recall_visible'])}), precision {_fmt(c['precision'])}; "
            f"state accuracy (matched) {_fmt(c['state_accuracy_matched'])}; "
            f"needs_review {c['needs_review']}"
        ),
        (
            f"OPEN: tp {o['tp']} fn {o['fn']} fp {o['fp']} -> recall {_fmt(o['recall'])} "
            f"precision {_fmt(o['precision'])} | visible: recall "
            f"{_fmt(o['recall_visible'])} precision {_fmt(o['precision_visible'])} | "
            f"auto (no needs_review): recall {_fmt(o['recall_auto'])} "
            f"precision {_fmt(o['precision_auto'])}"
        ),
        "confusion (rows gt, cols det " + "/".join(conf["cols_det"]) + "):",
    ]
    for name, row in zip(conf["rows_gt"], conf["matrix"], strict=True):
        lines.append(f"  {name:7s} " + " ".join(f"{v:5d}" for v in row))
    lines.append(f"  unmatched detections: {conf['unmatched_detections']}")
    lines.append(
        f"position error [mm]: mean {_fmt(pe['mean'], 2)} median {_fmt(pe['median'], 2)} "
        f"p95 {_fmt(pe['p95'], 2)}"
    )
    nf = ne["not_flipped"]
    lines.append(
        f"normal error [deg]: median {_fmt(ne['median'], 1)} p95 {_fmt(ne['p95'], 1)}; "
        f"flipped (>90 deg) {ne['flipped']}; without flipped: median "
        f"{_fmt(nf['median'], 1)} p95 {_fmt(nf['p95'], 1)}"
    )
    lines.append(
        "timings [s/scene]: "
        + ", ".join(
            f"{k} {v:.2f}" for k, v in summary["timings_s"].items() if "." not in k
        )
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cage", default="beam", help="cage config name or YAML path")
    ap.add_argument("--seeds", default="0-9", help='e.g. "0-19" or "0,3,5-7"')
    ap.add_argument("--views", type=int, default=None, help="camera views per scene")
    ap.add_argument("--scale", type=float, default=None, help="camera resolution scale")
    ap.add_argument("--config", default="default", help="perception config name/path")
    ap.add_argument("--gate", type=float, default=0.02, help="matching gate [m]")
    ap.add_argument("--json", type=Path, default=None, help="write results here")
    ap.add_argument("--quiet", action="store_true", help="no per-seed lines")
    args = ap.parse_args(argv)

    params = PerceptionParams.load(args.config)
    seeds = parse_seeds(args.seeds)
    scenes: list[SceneMetrics] = []
    for seed in seeds:
        m = run_scene(args.cage, seed, params, args.views, args.scale, args.gate)
        scenes.append(m)
        if not args.quiet:
            pe = np.median(m.pos_err_mm) if m.pos_err_mm else float("nan")
            print(
                f"seed {seed:3d}: gt {m.n_gt} det {m.n_det} matched {m.n_matched} "
                f"open tp/fn/fp {m.open_tp}/{m.open_fn}/{m.open_fp} "
                f"pos med {pe:.2f} mm  t {m.timings.get('total', 0):.1f}s "
                f"(+scan {m.timings.get('scan', 0):.1f}s)",
                flush=True,
            )
    summary = aggregate(scenes)
    summary["config"] = {
        "cage": args.cage,
        "seeds": seeds,
        "views": args.views,
        "scale": args.scale,
        "perception_config": str(args.config),
        "gate_m": args.gate,
    }
    print(report(summary, f"{args.cage} seeds {args.seeds}"))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        out = {"summary": summary, "scenes": [s.to_dict() for s in scenes]}
        args.json.write_text(json.dumps(out, indent=1))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
