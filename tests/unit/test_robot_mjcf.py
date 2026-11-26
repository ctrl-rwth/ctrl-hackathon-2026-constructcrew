"""URDF -> MuJoCo conversion (needs mujoco + xacro + the ABB description: Docker)."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from ctrl_weld.description import package_share_dir, xacro_available
from ctrl_weld.hardware import load_camera_config, load_robot_config
from ctrl_weld.urdf import UrdfModel


def _abb_available() -> bool:
    try:
        package_share_dir("abb_crb15000_support")
    except FileNotFoundError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not (xacro_available() and _abb_available()),
    reason="xacro / abb_crb15000_support not available (run in Docker)",
)

from ctrl_weld.sim.robot_mjcf import (
    CAMERA_NAME,
    COLLISION_GROUP,
    OPTICAL_FRAME,
    TCP_SITE,
    build_robot_spec,
    site_pose,
)


@pytest.fixture(scope="module")
def d405_model():
    return build_robot_spec("gofa_crb15000_5_95", "d405")


def _fk_check(rm, data, rng: np.random.Generator, n: int) -> None:
    urdf = UrdfModel(rm.urdf)
    m = rm.model
    for i in range(n + 1):
        if i == 0:
            mujoco.mj_resetDataKeyframe(m, data, m.key(rm.home_key).id)
        else:
            for name in rm.joint_names:
                lo, hi = m.jnt_range[m.joint(name).id]
                data.qpos[rm.qpos_adr[name]] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(m, data)
        q = {name: float(data.qpos[rm.qpos_adr[name]]) for name in rm.joint_names}
        for site, link in (
            (TCP_SITE, "weld_tcp"),
            (OPTICAL_FRAME, "camera_color_optical_frame"),
        ):
            expected = urdf.fk(link, q)
            got = site_pose(m, data, site)
            np.testing.assert_allclose(got[:3, 3], expected[:3, 3], atol=1e-6)
            np.testing.assert_allclose(got[:3, :3], expected[:3, :3], atol=1e-6)


def test_model_structure(d405_model) -> None:
    m = d405_model.model
    cfg = load_robot_config("gofa_crb15000_5_95")
    assert m.nu == 6 and m.nq == 6
    assert d405_model.joint_names == cfg.joint_names
    for joint in cfg.joint_names:
        act = m.actuator(d405_model.actuator_names[joint])
        assert m.actuator_trnid[act.id][0] == m.joint(joint).id
        assert m.actuator_gainprm[act.id][0] == pytest.approx(cfg.sim.kp[joint])
    for body in ("flange", "tool0", "weld_tcp", OPTICAL_FRAME, "table"):
        assert m.body(body).id >= 0  # fusestatic=false keeps tool frames
    assert m.camera(CAMERA_NAME).id >= 0
    cam = load_camera_config("d405")
    assert m.cam_fovy[m.camera(CAMERA_NAME).id] == pytest.approx(cam.fovy_deg)
    # Collision geoms are hidden from default renders, visual geoms do not collide.
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            assert m.geom_group[g] == COLLISION_GROUP
    # All moving bodies have mass (inertials from the robot YAML / primitives).
    for joint in cfg.joint_names:
        assert m.body_mass[m.jnt_bodyid[m.joint(joint).id]] > 0


def test_fk_matches_urdf(d405_model) -> None:
    data = mujoco.MjData(d405_model.model)
    _fk_check(d405_model, data, np.random.default_rng(0), 5)


def test_home_is_collision_free_and_servo_holds(d405_model) -> None:
    m = d405_model.model
    data = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, data, m.key(d405_model.home_key).id)
    mujoco.mj_forward(m, data)
    assert data.ncon == 0
    home = data.qpos.copy()
    for _ in range(500):  # 1 s
        mujoco.mj_step(m, data)
    np.testing.assert_allclose(data.qpos, home, atol=1e-3)


def test_wrist_camera_depth_render(d405_model) -> None:
    m = d405_model.model
    data = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, data, m.key(d405_model.home_key).id)
    mujoco.mj_forward(m, data)
    cam = load_camera_config("d405")
    scale = 0.5
    width, height = int(cam.color.width * scale), int(cam.color.height * scale)
    try:
        renderer = mujoco.Renderer(m, height, width)
    except (RuntimeError, ImportError, mujoco.FatalError) as exc:  # no GL context
        pytest.skip(f"no offscreen GL context: {exc}")
    with renderer:
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=CAMERA_NAME)
        depth = renderer.render()
    assert depth.shape == (height, width)
    assert np.all(np.isfinite(depth)) and np.all(depth > 0)

    # Back-project the depth image with the config K and the optical frame pose.
    # Table pixels must land on the table plane (z = 0): checks intrinsics and
    # the optical-frame -> MuJoCo-camera rotation. The pixel of a point on the
    # nozzle axis must land on the nozzle surface: catches a left/right flip.
    world_T_opt = site_pose(m, data, OPTICAL_FRAME)
    k = cam.K * scale
    k[2, 2] = 1.0
    vv, uu = np.mgrid[0:height, 0:width]
    rays = np.linalg.inv(k) @ np.stack([uu + 0.5, vv + 0.5, np.ones_like(uu)]).reshape(
        3, -1
    )
    pts = rays * depth.reshape(1, -1)
    world = (world_T_opt[:3, :3] @ pts + world_T_opt[:3, 3:4]).T.reshape(
        height, width, 3
    )
    on_table = np.abs(world[..., 2]) < 2e-3
    assert on_table.mean() > 0.5
    assert on_table[0].all()  # top row sees the table, not the torch

    world_T_tcp = site_pose(m, data, TCP_SITE)
    axis = world_T_tcp[:3, 2]
    target = world_T_tcp[:3, 3] - axis * 0.03  # inside the nozzle, on its axis
    p = np.linalg.inv(world_T_opt) @ np.append(target, 1.0)
    u, v, _ = (k @ p[:3]) / p[2]
    assert 0 <= u < width and 0 <= v < height, (u, v)
    hit = world[int(v), int(u)] - world_T_tcp[:3, 3]
    radial = np.linalg.norm(hit - (hit @ axis) * axis)
    nozzle_radius = 0.010  # dummy_torch nozzle diameter / 2
    assert radial == pytest.approx(nozzle_radius, abs=3e-3)


@pytest.mark.parametrize(
    ("robot", "camera"),
    [("gofa_crb15000_12_127", "d435i"), ("gofa_crb15000_5_95", "zivid2_plus_m60")],
)
def test_other_configs(robot: str, camera: str) -> None:
    rm = build_robot_spec(robot, camera)
    data = mujoco.MjData(rm.model)
    _fk_check(rm, data, np.random.default_rng(1), 2)
    mujoco.mj_resetDataKeyframe(rm.model, data, rm.model.key(rm.home_key).id)
    mujoco.mj_forward(rm.model, data)
    assert data.ncon == 0
