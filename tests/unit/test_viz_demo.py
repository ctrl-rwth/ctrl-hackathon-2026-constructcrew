import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from ctrl_weld.cage.model import CrossingState
from ctrl_weld.viz import demo
from ctrl_weld.viz.urdf import find_package_share

needs_abb = pytest.mark.skipif(
    find_package_share(demo.ABB_PACKAGE) is None or shutil.which("xacro") is None,
    reason="ABB support package / xacro not available (run in the container)",
)


def test_demo_cage() -> None:
    cage = demo.build_demo_cage(seed=3)
    assert len(cage.crossings) == 32
    assert len({c.id for c in cage.crossings}) == 32
    states = {s: len(cage.crossings_in(s)) for s in CrossingState}
    assert sum(states.values()) == 32 and states[CrossingState.OPEN] > 0
    assert len(cage.tie_wires) == states[CrossingState.TIED]
    for c in cage.crossings:  # contact point sits between the two bar axes
        a, b = (cage.bar(i) for i in c.bar_ids)
        assert a.points[0, 2] < c.point[2] < b.points[0, 2]
    assert demo.build_demo_cage(seed=3).to_dict() == cage.to_dict()  # seeded


def test_render_camera_sees_cage() -> None:
    cage = demo.build_demo_cage()
    rng = np.random.default_rng(0)
    pts = demo.sample_bar_surfaces(cage, 50_000, rng)
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])  # optical z pointing down
    T[:3, 3] = [0.6, 0.0, 0.4]
    depth, rgb, cloud = demo.render_camera(pts, T, rng)
    assert depth.shape == (demo.CAM_H, demo.CAM_W) and depth.dtype == np.uint16
    assert rgb.shape == (demo.CAM_H, demo.CAM_W, 3)
    hit = depth[depth > 0]
    assert hit.size > 1000
    assert 200 < hit.min() and hit.max() < 450  # [mm]: cage is 0.26-0.4 m away
    assert len(cloud) > 1000 and cloud[:, 2].max() < 0.16


@needs_abb
def test_demo_save_mode(tmp_path: Path) -> None:
    rrd = tmp_path / "twin_demo.rrd"
    t0 = time.monotonic()
    demo.main(["--mode", f"save:{rrd}"])
    assert time.monotonic() - t0 < 30
    assert rrd.stat().st_size > 100_000
    rec = rr.dataframe.load_recording(str(rrd))
    paths = {c.entity_path for c in rec.schema().component_columns()}
    assert "/world/robot/base_link/link_1" in paths
    assert "/world/plan_ghost/base_link/visual_0" in paths
    assert "/world/cage/crossings" in paths
    assert "/world/camera/image/depth" in paths
    assert "/metrics/found" in paths
