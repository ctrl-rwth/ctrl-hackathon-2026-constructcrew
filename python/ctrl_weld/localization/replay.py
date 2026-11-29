"""Re-run cage localization offline on saved survey frames (plan M3).

Usage::

    python -m ctrl_weld.localization.replay data/scans/<session> [--config default] \
        [--crossings weld|top|all] [--json out.json]

A session directory is what the localize node writes with ``save_dir``:
``meta.json`` (cage, cell, prior pose, camera) and one ``view_NN.npz`` per
survey stop (``depth`` [m], ``K``, ``T_world_cam``, joints). The model is
rebuilt from the cage and cell configs; the prior is ``meta["T_prior"]``.
Prints the global pose and the per-crossing results.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.grid import grid_indices, weld_split
from ctrl_weld.cell import place_cage
from ctrl_weld.hardware import load_cell_config
from ctrl_weld.localization.assist import assist_corner, prior_from_click
from ctrl_weld.localization.params import LocalizationParams
from ctrl_weld.localization.pipeline import Localization, localize
from ctrl_weld.perception.fusion import FusionParams, fuse_frames
from ctrl_weld.perception.synthetic import CameraModel, Frame


def load_session(path: str | Path) -> tuple[dict, list[Frame]]:
    d = Path(path)
    meta = json.loads((d / "meta.json").read_text())
    frames = []
    for f in sorted(d.glob("view_*.npz")):
        z = np.load(f)
        depth = z["depth"].astype(np.float32)
        max_depth = meta.get("camera", {}).get("max_depth")
        if max_depth:  # as in the node: same range as the visibility prediction
            depth[depth > float(max_depth)] = 0.0
        frames.append(Frame(depth, z["K"], z["T_world_cam"]))
    if not frames:
        raise FileNotFoundError(f"no view_*.npz in {d}")
    return meta, frames


def replay(
    path: str | Path,
    config: str | None = None,
    crossings: str | None = None,
    click: tuple[float, float] | None = None,
    assist_shift: float = 0.04,
) -> tuple[Localization, dict]:
    """Re-run a saved session; ``click`` (world x, y [m]) = the operator's click
    on the corner crossing (``assist`` module), as in the node's ``assist``."""
    meta, frames = load_session(path)
    params = LocalizationParams.load(config or meta.get("localization", "default"))
    model = place_cage(
        generate_from_config(meta["cage"], 0), load_cell_config(meta["cell"])
    )
    c = meta["camera"]
    cam = CameraModel(
        np.asarray(c["K"]),
        int(c["width"]),
        int(c["height"]),
        c["min_depth"],
        c["max_depth"],
    )
    which = crossings or meta.get("crossings", "weld")
    if which == "weld":
        ids = weld_split(model, layer="top").weld
    elif which == "top":
        ids = [i for i, g in grid_indices(model).items() if g.layer == "top"]
    else:
        ids = [x.id for x in model.crossings]
    cloud = fuse_frames(frames, FusionParams(voxel=0.002, outlier_std=0.0))
    T_prior, pivot = np.asarray(meta["T_prior"]), None
    if click is not None:
        _, pc = assist_corner(model, T_prior)
        pivot = np.array([click[0], click[1], 0.0])
        T_prior = prior_from_click(T_prior, pc, pivot)
        params = dataclasses.replace(
            params,
            global_=dataclasses.replace(params.global_, shift_search=assist_shift),
        )
    loc = localize(
        cloud,
        model,
        T_prior,
        [f.T_world_cam for f in frames],
        cam,
        params,
        ids,
        pivot_world=pivot,
    )
    return loc, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session")
    ap.add_argument("--config", default=None)
    ap.add_argument("--crossings", default=None, choices=["weld", "top", "all"])
    ap.add_argument("--json", default=None)
    ap.add_argument(
        "--click", default=None, help="x,y [m, world]: assisted prior (corner crossing)"
    )
    a = ap.parse_args(argv)
    click = tuple(float(v) for v in a.click.split(",")) if a.click else None
    loc, meta = replay(a.session, a.config, a.crossings, click)
    g = loc.global_pose
    T0 = np.asarray(meta["T_prior"])
    d = g.T_world_cage[:3, 3] - T0[:3, 3]
    yaw = np.degrees(
        np.arctan2(g.T_world_cage[1, 0], g.T_world_cage[0, 0])
        - np.arctan2(T0[1, 0], T0[0, 0])
    )
    print(
        f"global {g.status} score {g.score:.2f} margin {g.margin:.2f} {g.reason}\n"
        f"  moved from the prior: {np.round(d * 1e3, 1).tolist()} mm, yaw {yaw:.2f} deg"
    )
    print(f"crossings {loc.counts()}")
    for r in loc.crossings:
        if r.status != "OK":
            print(f"  {r.model_id:4d} {r.status:6s} {r.reason}")
    if a.json:
        out = {
            "global": {
                "status": g.status,
                "score": g.score,
                "margin": g.margin,
                "T_world_cage": g.T_world_cage.tolist(),
            },
            "counts": loc.counts(),
            "crossings": [
                {
                    "id": r.model_id,
                    "status": r.status,
                    "reason": r.reason,
                    "point": None if r.point is None else r.point.tolist(),
                    "gap": None if np.isnan(r.gap) else r.gap,
                }
                for r in loc.crossings
            ],
        }
        Path(a.json).write_text(json.dumps(out, indent=1))
    return 0 if g.ok else 1


if __name__ == "__main__":
    sys.exit(main())
