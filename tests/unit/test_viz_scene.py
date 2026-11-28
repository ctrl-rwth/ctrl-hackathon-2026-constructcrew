from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from ctrl_weld.cage.model import Bar, Cage, Crossing, CrossingState, TieWire
from ctrl_weld.viz import scene, session
from scipy.spatial.transform import Rotation


def entity_paths(rrd: Path) -> set[str]:
    rec = rr.dataframe.load_recording(str(rrd))
    return {c.entity_path for c in rec.schema().component_columns()}


@pytest.fixture
def cage() -> Cage:
    r = 0.006
    bars = [
        Bar(0, [[-0.2, 0, r], [0.2, 0, r]], r, "x"),
        Bar(1, [[0, -0.2, 3 * r], [0, 0, 3 * r], [0, 0.2, 3 * r + 0.01]], r, "y"),
    ]
    crossings = [
        Crossing(0, (0, 1), [0, 0, 2 * r], [1, 0, 0], [0, 1, 0], [0, 0, 1]),
        Crossing(1, (0, 1), [0.1, 0, 2 * r], [1, 0, 0], [0, 1, 0], [0, 0, 1], "tied"),
    ]
    wires = [TieWire(1, [[0.1, 0, 0], [0.1, 0.01, 0.02], [0.1, 0, 0.03]])]
    return Cage(bars, crossings, wires)


def test_capsule_params_orient_z_onto_segment() -> None:
    starts = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 0.0]])
    ends = np.array([[0, 0, 2], [1, 2, 1], [0, 0, -1], [1, 1, 0.0]])
    lengths, trans, quats = scene.capsule_params(starts, ends)
    np.testing.assert_allclose(lengths, [2, 1, 1, np.sqrt(2)], rtol=1e-6)
    np.testing.assert_allclose(trans, starts)
    z = Rotation.from_quat(quats).apply([0, 0, 1])  # scipy uses xyzw too
    u = (ends - starts) / lengths[:, None]
    np.testing.assert_allclose(z, u, atol=1e-6)


def test_bar_segments(cage: Cage) -> None:
    starts, ends = scene.bar_segments(cage)
    assert starts.shape == ends.shape == (3, 3)


def test_palette_covers_states() -> None:
    assert set(scene.STATE_COLORS) == set(CrossingState)
    assert scene.STATE_COLORS[CrossingState.OPEN][0] > 200  # red
    assert scene.STATE_COLORS[CrossingState.WELDED][1] > 150  # green


def test_scene_logging_into_memory(cage: Cage) -> None:
    rec = rr.new_recording("test_viz_scene_mem")
    mem = rec.memory_recording()
    scene.log_world(rec)
    scene.log_cage(cage, recording=rec, time=0.0)
    scene.log_cage(cage, path="world/cage_lines", bar_style="lines", recording=rec)
    cage.crossings[0].state = CrossingState.WELDED
    counts = scene.log_crossing_states(cage, time=1.0, recording=rec)
    assert counts == {
        CrossingState.OPEN: 0,
        CrossingState.TIED: 1,
        CrossingState.WELDED: 1,
    }
    rec.flush()
    assert mem.num_msgs() > 0
    with pytest.raises(ValueError):
        scene.log_cage(cage, bar_style="tubes", recording=rec)


def test_all_helpers_into_saved_recording(cage: Cage, tmp_path: Path) -> None:
    rrd = tmp_path / "scene.rrd"
    rec = session.start("test_viz_scene", f"save:{rrd}", make_default=False)
    scene.log_world(rec)
    scene.log_cage(cage, recording=rec, time=0.0)
    scene.log_crossing_counts(cage, recording=rec)
    scene.style_crossing_counts(rec)
    K = np.array([[200.0, 0, 80], [0, 200.0, 60], [0, 0, 1]])
    T = np.eye(4)
    T[:3, 3] = [0.0, 0.0, 0.5]
    depth = np.full((120, 160), 500, np.uint16)
    rgb = np.zeros((120, 160, 3), np.uint8)
    scene.log_camera(scene.CAMERA, K, 160, 120, T, rgb=rgb, depth=depth, recording=rec)
    scene.log_point_cloud(np.random.default_rng(0).random((100, 3)), recording=rec)
    scene.log_point_cloud(
        np.zeros((2, 3)),
        np.array([[255, 0, 0], [0, 255, 0]]),
        scene.SCAN_CLOUD,
        recording=rec,
    )
    scene.log_path(
        np.array([[0, 0, 0.3], [0.1, 0, 0.3], [0.2, 0, 0.25]]), recording=rec
    )
    d = scene.log_clearance([0, 0, 0.1], [0, 0, 0.11], recording=rec)
    assert d == pytest.approx(0.01)
    scene.log_metrics({"found": 1, "total": 2}, time=1.0, recording=rec)
    scene.set_metric_style("found", (0, 255, 0), recording=rec)
    session.finish(rec, f"save:{rrd}")
    assert rrd.stat().st_size > 0
    paths = entity_paths(rrd)
    for p in (
        scene.CAGE,
        f"{scene.CAGE}/bars",
        f"{scene.CAGE}/tie_wires",
        f"{scene.CAGE}/crossings",
        f"{scene.CAGE}/crossing_normals",
        scene.CAMERA,
        scene.CAMERA_IMAGE,
        f"{scene.CAMERA_IMAGE}/rgb",
        f"{scene.CAMERA_IMAGE}/depth",
        scene.CLOUD,
        scene.SCAN_CLOUD,
        f"{scene.PLAN}/tcp",
        scene.CLEARANCE,
        f"{scene.METRICS}/found",
        f"{scene.METRICS}/clearance_m",
        f"{scene.METRICS}/crossings/open",
    ):
        assert "/" + p in paths, p


def test_session_modes(tmp_path: Path) -> None:
    assert session.web_url(1, 2) == "http://localhost:1/?url=ws://localhost:2"
    assert session.default_blueprint() is not None
    with pytest.raises(ValueError, match="unknown mode"):
        session.start("x", "bogus", make_default=False)
    with pytest.raises(ValueError, match="needs a path"):
        session.start("x", "save:", make_default=False)
    rrd = tmp_path / "sub" / "a.rrd"
    rec = session.start("x", f"save:{rrd}", make_default=False)
    session.finish(rec, f"save:{rrd}")
    assert rrd.exists()


def test_log_cage_with_generated_beads() -> None:
    from ctrl_weld.cage.generator import generate_from_config

    cage = generate_from_config("beam", 0)
    assert cage.weld_beads
    rec = rr.new_recording("test_beads")
    mem = rec.memory_recording()
    scene.log_cage(cage, recording=rec)
    assert mem.num_msgs() > 0


@pytest.mark.parametrize("k", [0, 1, 2, 3, 5])
def test_rot90_camera_keeps_projection(k: int) -> None:
    """A 3D point lands on the same image content after np.rot90 + rot90_camera."""
    K = np.array([[400.0, 0, 70.0], [0, 410.0, 50.0], [0, 0, 1]])
    w, h = 160, 120
    img = np.arange(h * w).reshape(h, w)
    K2, w2, h2, R = scene.rot90_camera(K, w, h, k)
    turned = np.rot90(img, k)
    assert turned.shape == (h2, w2)
    for X in ([0.0113, -0.0217, 0.5], [-0.0311, 0.0437, 0.4]):  # off pixel edges
        uv = K @ np.asarray(X)
        u, v = uv[:2] / uv[2]
        uv2 = K2 @ (R.T @ np.asarray(X))  # same point in the turned camera frame
        u2, v2 = uv2[:2] / uv2[2]
        # continuous pixel coords -> pixel index (centres at +0.5)
        assert turned[int(v2), int(u2)] == img[int(v), int(u)]
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
