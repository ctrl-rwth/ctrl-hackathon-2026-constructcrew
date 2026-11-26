"""MuJoCo cell scene, wrist camera render and SimRunner (Docker: xacro + ABB + EGL)."""

import json

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.model import Cage
from ctrl_weld.sim.scene import (
    BAR,
    CAGE_BODY,
    CAGE_GROUP,
    ROBOT,
    TIE_WIRE,
    WELD_BEAD,
    build_cell_scene,
    decimate_polyline,
    load_cage,
)
from sim_fixtures import needs_cell

pytestmark = needs_cell

from ctrl_weld.sim.runner import (
    FJTErrorCode,
    RealTimePacer,
    SimRunner,
    TrajectoryError,
    TrajectoryPoint,
    TrajState,
    find_clear_start,
)


@pytest.fixture(scope="module")
def mat_scene():
    return build_cell_scene(cage=generate_from_config("mat", 0))


@pytest.fixture(scope="module")
def beam_scene():
    return build_cell_scene(cage=generate_from_config("beam", 0))


# ----------------------------------------------------------------- scene
def test_decimate_polyline() -> None:
    t = np.linspace(0, 4 * np.pi, 400)
    pts = np.stack([0.002 * np.cos(t), 0.002 * np.sin(t), 0.01 * t], axis=1)
    out = decimate_polyline(pts, 3e-4, 3e-3)
    assert len(out) < len(pts) / 3
    np.testing.assert_allclose(out[0], pts[0])
    np.testing.assert_allclose(out[-1], pts[-1])
    assert np.linalg.norm(np.diff(out, axis=0), axis=1).max() <= 3e-3 + 1e-12
    # Every original point is close to the decimated chain.
    from ctrl_weld.geometry import polyline_closest_point

    dev = [polyline_closest_point(out, p)[3] for p in pts]
    assert max(dev) <= 3e-4 + 1e-9


def test_cage_geoms(mat_scene) -> None:
    m, cage = mat_scene.model, mat_scene.cage
    bars = {lab.element_id for lab in mat_scene.geom_labels.values() if lab.kind == BAR}
    assert bars == {b.id for b in cage.bars}
    ties = {
        lab.element_id for lab in mat_scene.geom_labels.values() if lab.kind == TIE_WIRE
    }
    assert ties == {t.crossing_id for t in cage.tie_wires}
    assert len(mat_scene.geoms_of(WELD_BEAD)) == len(cage.weld_beads)
    assert m.ngeom < 2000
    cage_geoms = mat_scene.geoms_of(BAR, TIE_WIRE, WELD_BEAD)
    robot_geoms = mat_scene.geoms_of(ROBOT, colliding=True)
    for g in cage_geoms:
        assert m.geom_group[g] == CAGE_GROUP
        assert m.body_weldid[m.geom_bodyid[g]] == 0  # static
    # Collision bits: robot-cage collide, cage-cage do not.
    g0, g1, r = cage_geoms[0], cage_geoms[1], robot_geoms[-1]

    def collide(a: int, b: int) -> bool:
        return bool(
            (m.geom_contype[a] & m.geom_conaffinity[b])
            or (m.geom_contype[b] & m.geom_conaffinity[a])
        )

    assert collide(g0, r) and not collide(g0, g1)
    assert m.nlight >= 2


def test_cage_placement(mat_scene) -> None:
    m, cage = mat_scene.model, mat_scene.cage
    data = mujoco.MjData(m)
    mujoco.mj_kinematics(m, data)
    body = m.body(CAGE_BODY).id
    np.testing.assert_allclose(data.xpos[body], cage.T_world_cage[:3, 3], atol=1e-9)
    np.testing.assert_allclose(
        data.xmat[body].reshape(3, 3), cage.T_world_cage[:3, :3], atol=1e-6
    )
    # First capsule of bar 0 spans the first polyline segment (world frame).
    bar = cage.bars[0]
    g = m.geom(f"bar_{bar.id}_0").id
    axis = data.geom_xmat[g].reshape(3, 3)[:, 2]
    half = m.geom_size[g][1]
    ends = [data.geom_xpos[g] - half * axis, data.geom_xpos[g] + half * axis]
    T = cage.T_world_cage
    expected = [T[:3, :3] @ p + T[:3, 3] for p in bar.points[:2]]
    np.testing.assert_allclose(ends, expected, atol=1e-6)
    assert m.geom_size[g][0] == pytest.approx(bar.radius)


def test_load_cage(tmp_path) -> None:
    assert load_cage("none") is None and load_cage(None) is None
    cage = load_cage("mat", 2)
    assert isinstance(cage, Cage)
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cage.to_dict()))
    again = load_cage(str(path))
    assert len(again.bars) == len(cage.bars)


# ---------------------------------------------------------------- camera
def test_render_geometry_and_conventions(mat_scene) -> None:
    from ctrl_weld.sim.camera import WristCamera

    runner = SimRunner(mat_scene)
    cfg = mat_scene.camera_cfg
    try:
        cam = WristCamera(mat_scene.model, cfg, decimation=4, noise=False)
    except (RuntimeError, ImportError, mujoco.FatalError) as exc:
        pytest.skip(f"no offscreen GL context: {exc}")
    with cam:
        frame = cam.render(runner.data, segmentation=True)
    h, w = cfg.color.height // 4, cfg.color.width // 4
    assert frame.rgb.shape == (h, w, 3) and frame.rgb.dtype == np.uint8
    assert frame.depth_mm.shape == (h, w) and frame.depth_mm.dtype == np.uint16
    # Table pixels back-project onto z = 0 in world (z-depth, exact K).
    seg = frame.segmentation
    table = np.isin(seg, mat_scene.geoms_of("table"))
    T = runner.camera_pose()
    v, u = np.nonzero(table & (frame.depth_true > 0))
    z = frame.depth_true[v, u].astype(np.float64)
    K = frame.K
    pts = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    world = T[:3, :3] @ pts + T[:3, 3:4]
    assert table.mean() > 0.2
    assert np.percentile(np.abs(world[2]), 95) < 2e-3
    # Bars are visible and labelled; depth in mm matches the true depth.
    assert np.isin(seg, mat_scene.geoms_of(BAR)).mean() > 0.02
    ok = frame.depth_mm > 0
    np.testing.assert_allclose(
        frame.depth_mm[ok], frame.depth_true[ok] * 1e3, atol=0.51
    )


def test_render_noise_seeded(mat_scene) -> None:
    from ctrl_weld.sim.camera import WristCamera

    data = mat_scene.home_data()
    frames = []
    for _ in range(2):
        try:
            cam = WristCamera(
                mat_scene.model, mat_scene.camera_cfg, decimation=4, seed=7
            )
        except (RuntimeError, ImportError, mujoco.FatalError) as exc:
            pytest.skip(f"no offscreen GL context: {exc}")
        with cam:
            frames.append(cam.render(data))
    np.testing.assert_array_equal(frames[0].depth_mm, frames[1].depth_mm)
    assert 0.5 < (frames[0].depth_mm > 0).mean() < 1.0


# ---------------------------------------------------------------- runner
def test_home_contact_free(mat_scene) -> None:
    runner = SimRunner(mat_scene)
    assert runner.current_contacts() == []
    runner.run_for(0.5)
    assert runner.drain_contacts() == []
    np.testing.assert_allclose(
        runner.positions(), mat_scene.robot_cfg.home_positions, atol=1e-3
    )


def test_tracking_error(mat_scene) -> None:
    runner = SimRunner(mat_scene)
    q0 = runner.positions()
    off = np.array([0.25, -0.15, 0.15, 0.3, -0.2, 0.5])
    goal = runner.set_trajectory(
        runner.joint_names,
        [
            TrajectoryPoint(1.5, (q0 + off).tolist()),
            TrajectoryPoint(3.0, (q0 + off / 2).tolist()),
            TrajectoryPoint(4.0, q0.tolist()),
        ],
    )
    worst = 0.0
    while not runner.status(goal).state.terminal:
        runner.step()
        st = runner.status(goal)
        if st.desired is not None:
            worst = max(
                worst, float(np.abs(st.desired.positions - runner.positions()).max())
            )
    st = runner.status(goal)
    assert st.state == TrajState.SUCCEEDED, st.error_string
    assert st.error_code == FJTErrorCode.SUCCESSFUL
    assert worst < 2e-3  # rad
    np.testing.assert_allclose(runner.positions(), q0, atol=0.01)
    assert runner.time < 6.0
    js = runner.joint_state()
    assert js.names == mat_scene.joint_names and js.efforts.shape == (6,)


def test_trajectory_into_cage_reports_contact(mat_scene) -> None:
    runner = SimRunner(mat_scene, abort_on_contact=True)
    q = runner.positions()
    q[1] += 0.35  # joint_2 forward: the torch dives into the mat
    goal = runner.set_trajectory(runner.joint_names, [TrajectoryPoint(2.0, q.tolist())])
    st = runner.run_until_done(goal, timeout=5.0)
    assert st.state == TrajState.ABORTED
    assert st.error_code == FJTErrorCode.PATH_TOLERANCE_VIOLATED
    assert "contact" in st.error_string
    contacts = runner.drain_contacts()
    cage_hits = [c for c in contacts if c.kind == "robot_cage"]
    assert cage_hits
    assert cage_hits[0].element["kind"] in (BAR, TIE_WIRE, WELD_BEAD)
    assert runner.contact_stats.contact_steps > 0
    json.dumps([c.to_dict() for c in contacts])  # serialisable


def test_contacts_without_abort_and_reset(mat_scene) -> None:
    runner = SimRunner(mat_scene, abort_on_contact=False)
    q = runner.positions()
    q[1] += 0.35
    goal = runner.set_trajectory(
        runner.joint_names,
        [TrajectoryPoint(2.0, q.tolist())],
        path_tolerance={j: -1.0 for j in runner.joint_names},  # no path check
    )
    runner.run_for(1.5)
    assert runner.status(goal).state == TrajState.EXECUTING
    assert runner.contact_stats.max_penetration > 0
    runner.reset()
    assert runner.status(goal).state == TrajState.ABORTED
    assert runner.current_contacts() == []


def test_cancel_preempt_and_errors(mat_scene) -> None:
    runner = SimRunner(mat_scene)
    q = runner.positions()
    q[0] += 0.3
    g1 = runner.set_trajectory(runner.joint_names, [TrajectoryPoint(2.0, q.tolist())])
    runner.run_for(0.5)
    g2 = runner.set_trajectory(runner.joint_names, [TrajectoryPoint(2.0, q.tolist())])
    assert runner.status(g1).state == TrajState.ABORTED
    assert runner.status(g1).error_string == "preempted"
    runner.run_for(0.3)
    assert runner.cancel(g2)
    held = runner.positions()
    runner.run_for(0.5)
    assert runner.status(g2).state == TrajState.CANCELED
    np.testing.assert_allclose(runner.positions(), held, atol=5e-3)
    with pytest.raises(TrajectoryError) as err:
        runner.set_trajectory(["joint_1"], [TrajectoryPoint(1.0, [0.0])])
    assert err.value.code == FJTErrorCode.INVALID_JOINTS
    # Path tolerance: impossible tolerance aborts.
    q2 = runner.positions()
    q2[0] -= 0.2
    g3 = runner.set_trajectory(
        runner.joint_names,
        [TrajectoryPoint(1.0, q2.tolist())],
        path_tolerance={j: 1e-7 for j in runner.joint_names},
    )
    st = runner.run_until_done(g3, 3.0)
    assert st.error_code == FJTErrorCode.PATH_TOLERANCE_VIOLATED


def test_goal_tolerance_violation(mat_scene) -> None:
    runner = SimRunner(mat_scene, feedforward=False)
    q = runner.positions()
    q[0] += 0.2
    goal = runner.set_trajectory(
        runner.joint_names,
        [TrajectoryPoint(1.0, q.tolist())],
        goal_tolerance={j: 1e-9 for j in runner.joint_names},
        goal_time_tolerance=0.01,
    )
    st = runner.run_until_done(goal, 3.0)
    assert st.error_code == FJTErrorCode.GOAL_TOLERANCE_VIOLATED


def test_beam_start_pose_is_lifted_clear(beam_scene) -> None:
    runner = SimRunner(beam_scene)
    home_rot = runner.tcp_pose()[:3, :3]
    home_pos = runner.tcp_pose()[:3, 3]
    if runner.current_contacts():  # robot home is inside the 0.4 m tall beam
        start, lift = find_clear_start(runner)
        assert lift > 0
        runner.start_positions = start
        runner.reset()
    assert runner.current_contacts() == []
    runner.run_for(0.3)
    assert runner.drain_contacts() == []
    # Lifted straight up with the home torch orientation.
    tcp = runner.tcp_pose()
    np.testing.assert_allclose(tcp[:3, :3], home_rot, atol=1e-3)
    np.testing.assert_allclose(tcp[:2, 3], home_pos[:2], atol=1e-3)
    assert tcp[2, 3] > home_pos[2]


def test_poses(mat_scene) -> None:
    runner = SimRunner(mat_scene)
    tcp, cam = runner.tcp_pose(), runner.camera_pose()
    assert tcp.shape == (4, 4) and cam.shape == (4, 4)
    assert cam[2, 3] > tcp[2, 3]  # camera above the TCP at home
    np.testing.assert_allclose(tcp[:3, :3] @ tcp[:3, :3].T, np.eye(3), atol=1e-9)


def test_pacer() -> None:
    p = RealTimePacer(0.002, rtf=1.0, max_lag=0.1)
    assert p.steps_due(100.0, 0.0) == 0
    assert p.steps_due(100.010, 0.0) == 5
    assert p.steps_due(100.010, 0.010) == 0
    assert p.seconds_until_next(100.010, 0.010) == pytest.approx(0.002)
    assert p.steps_due(101.0, 0.010) == 0  # 1 s behind: dropped
    assert p.dropped == pytest.approx(0.99)
    fast = RealTimePacer(0.002, rtf=0.0, max_steps=7)
    assert fast.steps_due(0.0, 0.0) == 7
