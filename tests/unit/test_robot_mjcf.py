"""URDF -> MuJoCo conversion (needs mujoco + xacro + the ABB description: Docker)."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from ctrl_weld.description import package_share_dir, xacro_available
from ctrl_weld.hardware import (
    load_camera_config,
    load_robot_config,
    load_weld_head_config,
)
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
    return build_robot_spec("gofa_crb15000_12_127", "d405")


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
    cfg = load_robot_config("gofa_crb15000_12_127")
    assert m.nu == 6 and m.nq == 6
    assert d405_model.joint_names == cfg.joint_names
    for joint in cfg.joint_names:
        act = m.actuator(d405_model.actuator_names[joint])
        assert m.actuator_trnid[act.id][0] == m.joint(joint).id
        assert m.actuator_gainprm[act.id][0] == pytest.approx(cfg.sim.kp[joint])
    for body in ("flange", "tool0", "weld_tcp", OPTICAL_FRAME, "stand"):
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


def test_tool_mass_is_the_tooldata_load(d405_model) -> None:
    """Everything on tool0 (weld head + camera) weighs exactly the tooldata load,
    with its CoG at the load cog (no density-based mass from the tool geoms)."""
    m = d405_model.model
    load = load_weld_head_config("dummy_torch").load
    tool0 = m.body("tool0").id
    assert m.body_subtreemass[tool0] == pytest.approx(load.mass)
    assert m.body_mass[tool0] == 0.0
    data = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, data, m.key(d405_model.home_key).id)
    mujoco.mj_forward(m, data)
    R, p = data.xmat[tool0].reshape(3, 3), data.xpos[tool0]
    np.testing.assert_allclose(
        data.subtree_com[tool0], p + R @ np.array(load.com), atol=1e-9
    )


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
