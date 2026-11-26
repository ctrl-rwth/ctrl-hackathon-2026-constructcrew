"""Rerun debug view of perception v0 on a synthetic scan.

Usage::

    python -m ctrl_weld.perception.debug_view --cage beam --seed 0 \
        --mode save:data/perception_debug.rrd   # or --mode web

Logs the ground-truth cage (``world/cage``), the camera poses
(``world/scan_cameras/<k>``), the fused cloud (``world/scan_cloud``) and the
detection as a cage (``world/detected``: fitted bars as lines, crossings
coloured by detected state, normals = torch side).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.perception.pipeline import PerceptionParams, detect, summary
from ctrl_weld.perception.synthetic import CameraModel, plan_viewpoints, scan
from ctrl_weld.viz import scene, session

DETECTED = f"{scene.WORLD}/detected"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cage", default="beam")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--scale", type=float, default=1.0, help="camera resolution scale")
    ap.add_argument("--config", default="default", help="perception config")
    ap.add_argument("--mode", default="save:data/perception_debug.rrd")
    args = ap.parse_args(argv)

    cage = generate_from_config(args.cage, args.seed)
    camera = CameraModel.d405(args.scale)
    poses = plan_viewpoints(cage, 0.35, args.views)
    frames = scan(cage, poses, camera, seed=args.seed, with_points=False)
    det = detect(frames, PerceptionParams.load(args.config))
    print(summary(det))

    rec = session.start("ctrl_weld_perception_debug", args.mode)
    scene.log_world(recording=rec)
    scene.log_cage(cage, recording=rec)
    for k, f in enumerate(frames):
        scene.log_camera(
            f"{scene.WORLD}/scan_cameras/{k}",
            f.K,
            camera.width,
            camera.height,
            f.T_world_cam,
            depth=f.depth,
            depth_meter=1.0,
            image_plane_distance=0.05,
            recording=rec,
        )
    scene.log_point_cloud(
        det.cloud.points,
        scene.COLOR_CLOUD,
        scene.SCAN_CLOUD,
        radius=0.0008,
        static=True,
        recording=rec,
    )
    scene.log_cage(det.as_cage(), DETECTED, bar_style="lines", recording=rec)
    session.finish(rec, args.mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
