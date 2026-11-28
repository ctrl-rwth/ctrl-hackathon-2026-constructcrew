import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from ctrl_weld.config import CONFIG_ROOT, load_config
from ctrl_weld.hardware import (
    ConfigError,
    Inertial,
    Pose,
    camera_link_pose_from_optical,
    load_camera_config,
    load_cell_config,
    load_robot_config,
    load_weld_head_config,
)

ROBOTS = sorted(p.stem for p in (CONFIG_ROOT / "robot").glob("*.yaml"))
CAMERAS = sorted(p.stem for p in (CONFIG_ROOT / "camera").glob("*.yaml"))


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("name", ROBOTS)
def test_robot_configs_load(name: str) -> None:
    cfg = load_robot_config(name)
    assert cfg.name == name
    assert cfg.joint_names == tuple(f"joint_{i}" for i in range(1, 7))
    assert len(cfg.home_positions) == 6
    assert 0 < cfg.velocity_scaling <= 0.5  # demo safety
    assert set(cfg.sim.inertials) >= {f"link_{i}" for i in range(1, 7)}
    topics = yaml.safe_load((CONFIG_ROOT / "topics.yaml").read_text())
    assert (
        cfg.follow_joint_trajectory_action == topics["robot"]["follow_joint_trajectory"]
    )
    assert cfg.follow_joint_trajectory_action.startswith(f"/{cfg.controller_name}/")


def test_gofa_12_127_total_mass_matches_datasheet() -> None:
    cfg = load_robot_config("gofa_crb15000_12_127")
    assert sum(i.mass for i in cfg.sim.inertials.values()) == pytest.approx(48.0)


@pytest.mark.parametrize("name", CAMERAS)
def test_camera_configs_load(name: str) -> None:
    cam = load_camera_config(name)
    k = cam.K
    assert k.shape == (3, 3)
    assert k[0, 2] == pytest.approx(cam.color.width / 2)
    assert k[1, 2] == pytest.approx(cam.color.height / 2)
    assert 10 < cam.fovy_deg < 90
    assert cam.min_range < cam.optimal_range[0] + 1e-9
    assert (
        cam.mount_parent == load_robot_config("gofa_crb15000_12_127").tool_mount_frame
    )
    # Noise grows with depth and stays below 2 % within the optimal range.
    z = np.linspace(cam.min_range, cam.max_range, 10)
    sigma = cam.depth_sigma(z)
    assert isinstance(sigma, np.ndarray) and np.all(np.diff(sigma) > 0)
    assert cam.depth_sigma(cam.optimal_range[1]) < 0.02 * cam.optimal_range[1]


def test_d405_intrinsics_from_fov() -> None:
    cam = load_camera_config("d405")
    fx = 424.0 / math.tan(math.radians(87.0 / 2))
    assert cam.K[0, 0] == pytest.approx(fx)
    assert cam.K[1, 1] == pytest.approx(fx)  # square pixels
    assert cam.color.hfov_deg == pytest.approx(87.0)
    assert cam.depth_sigma(0.5) == pytest.approx(0.0002 + 0.0099 * 0.25)


def test_explicit_intrinsics_override_fov(tmp_path: Path) -> None:
    data = load_config("camera", "d405")
    data["color"].update(fx=430.0, fy=431.0, cx=420.5, cy=241.5)
    cam = load_camera_config(_write(tmp_path, data))
    np.testing.assert_allclose(cam.K, [[430.0, 0, 420.5], [0, 431.0, 241.5], [0, 0, 1]])


def test_camera_link_pose_from_optical_round_trip() -> None:
    cam = load_camera_config("d435i")
    pose = camera_link_pose_from_optical(cam.optical_in_parent(), cam.color_offset)
    np.testing.assert_allclose(pose.matrix(), cam.mount.matrix(), atol=1e-12)


def test_optical_frame_looks_along_camera_link_x() -> None:
    cam = load_camera_config("d405")
    rot = cam.optical_in_link()[:3, :3]
    np.testing.assert_allclose(rot[:, 2], [1, 0, 0], atol=1e-12)  # z forward
    np.testing.assert_allclose(rot[:, 0], [0, -1, 0], atol=1e-12)  # x right
    np.testing.assert_allclose(rot[:, 1], [0, 0, -1], atol=1e-12)  # y down


def test_weld_head_tcp_is_the_tooldata() -> None:
    """dummy_torch: weld_tcp equals the RobotStudio tooldata tGun exactly."""
    head = load_weld_head_config("dummy_torch")
    tcp = head.tcp_in_mount()
    np.testing.assert_allclose(
        tcp[:3, 3], [-0.0248862, 0.00159206, 0.361144], atol=1e-12
    )
    # q = [0.951225, -0.00356755, 0.308475, 0.00115692]: ~35.9 deg about tool0 y
    assert math.degrees(head.neck_angle) == pytest.approx(35.94, abs=0.05)
    assert tcp[0, 2] > 0.5  # nozzle axis tilted toward +x
    np.testing.assert_allclose(tcp, head.tcp, atol=1e-12)
    # The derived body is vertical, above the adapter, and the chain is consistent:
    # neck base along tool0 z, nozzle along the TCP z axis.
    assert head.body.length > 0.05
    base = head.neck_base_in_mount()
    np.testing.assert_allclose(base[:3, 2], [0, 0, 1], atol=1e-12)
    nozzle = head.nozzle_base_in_mount()
    np.testing.assert_allclose(nozzle[:3, 2], tcp[:3, 2], atol=1e-12)
    np.testing.assert_allclose(
        nozzle[:3, 3] + (head.nozzle.length + head.wire_stickout) * tcp[:3, 2],
        tcp[:3, 3],
        atol=1e-12,
    )
    assert head.load_mass == pytest.approx(2.2)
    assert head.load_mass + 0.0 < 12.0  # CRB 15000-12/1.27 payload


def _legacy(tmp_path: Path, angle_deg: float):
    data = load_config("weld_head", "dummy_torch")
    data.pop("tcp")
    data["neck"]["angle_deg"] = angle_deg
    return load_weld_head_config(_write(tmp_path, data))


def test_legacy_bent_torch_tcp(tmp_path: Path) -> None:
    head = _legacy(tmp_path, 22.0)
    tcp = head.tcp_in_mount()
    neck = head.neck
    along = neck.straight_length + head.nozzle.length + head.wire_stickout
    base_z = head.adapter.thickness + head.body.length + neck.lead_length
    a, r = head.neck_angle, neck.bend_radius
    np.testing.assert_allclose(
        tcp[:3, 3],
        [
            r * (1 - math.cos(a)) + along * math.sin(a),
            0,
            base_z + r * math.sin(a) + along * math.cos(a),
        ],
        atol=1e-12,
    )
    np.testing.assert_allclose(tcp[:3, 2], [math.sin(a), 0, math.cos(a)], atol=1e-12)
    assert head.body_xy == (0.0, 0.0)


def test_straight_torch_tcp_on_axis(tmp_path: Path) -> None:
    head = _legacy(tmp_path, 0.0)
    np.testing.assert_allclose(head.tcp_in_mount()[:3, :3], np.eye(3), atol=1e-12)
    assert head.tcp_in_mount()[0, 3] == pytest.approx(0.0)


def test_tcp_behind_adapter_is_rejected(tmp_path: Path) -> None:
    data = load_config("weld_head", "dummy_torch")
    data["neck"]["straight_length"] = 0.5
    with pytest.raises(ConfigError, match="behind the adapter"):
        load_weld_head_config(_write(tmp_path, data))


def test_weld_head_parts_follow_the_torch_axis() -> None:
    """Hose box and clamp jaw sit on the derived torch axis; the camera block is
    behind the calibrated D405 body and the bracket base on the adapter face."""
    head = load_weld_head_config("dummy_torch")
    axis = np.array(head.body_xy)
    for box in (head.cable_box, head.torch_bracket.clamp):
        half = np.array(box.size[:2]) / 2
        centre = np.array(box.xyz[:2])
        assert np.all(np.abs(axis - centre) < half - head.body.diameter / 4), box
    cam = load_camera_config("d405")
    front_z = cam.mount.xyz[2]  # camera_link origin = front glass, axis = tool0 z
    back_z = front_z - cam.body_size[0]
    block = head.camera_bracket
    assert block.xyz[2] - block.size[2] / 2 == pytest.approx(head.adapter.thickness)
    assert block.xyz[2] + block.size[2] / 2 == pytest.approx(back_z, abs=1e-3)
    base = head.torch_bracket.base
    assert base.xyz[2] - base.size[2] / 2 == pytest.approx(head.adapter.thickness)
    com, size = head.torch_bracket.inertial_box()
    assert all(s > 0 for s in size)
    assert com[0] < 0  # bracket hangs toward the torch (-x)
    assert size[0] >= max(b.size[0] for b in head.torch_bracket.boxes)
    assert head.hose is not None and head.hose.angle == pytest.approx(math.radians(35))
    # Parts are lighter than the tooldata load (hose and cables make up the rest).
    assert head.total_mass + cam.body_mass <= head.load_mass


def test_weld_head_optional_keys_default(tmp_path: Path) -> None:
    """Without ring / body detail / bend / hose keys the head is a plain chain."""
    data = load_config("weld_head", "dummy_torch")
    for key in ("ring_diameter", "ring_thickness"):
        data["adapter"].pop(key)
    for key in ("rear_diameter", "connector_length", "front_diameter", "front_length"):
        data["body"].pop(key)
    for key in ("lead_length", "bend_radius", "bend_segments"):
        data["neck"].pop(key)
    data["cable_box"].pop("hose")
    head = load_weld_head_config(_write(tmp_path, data))
    assert head.hose is None
    assert head.adapter.ring_diameter == head.adapter.diameter
    assert head.neck.bend_radius == 0.0
    np.testing.assert_allclose(head.tcp_in_mount(), head.tcp, atol=1e-12)


def test_cell_config() -> None:
    cell = load_cell_config("default")
    assert cell.table_top_z == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("kind", "mutate", "match"),
    [
        ("robot", lambda d: d.pop("joints"), "'joints' is missing"),
        ("robot", lambda d: d["home"].pop("joint_6"), "missing \\['joint_6'\\]"),
        (
            "robot",
            lambda d: d["motion"].update(velocity_scaling=1.5),
            "velocity_scaling",
        ),
        ("robot", lambda d: d["sim"]["inertials"]["link_1"].update(mass=-1), "mass"),
        ("camera", lambda d: d["color"].pop("hfov_deg"), "hfov_deg"),
        (
            "camera",
            lambda d: d["noise"]["edge"].update(dropout_prob=2.0),
            "dropout_prob",
        ),
        ("camera", lambda d: d["range"].update(max=0.01), "max"),
        ("weld_head", lambda d: d["nozzle"].update(diameter=0), "diameter"),
        (
            "weld_head",
            lambda d: d["adapter"].update(ring_thickness=0.05),
            "ring_thickness",
        ),
        ("weld_head", lambda d: d["torch_bracket"].pop("clamp"), "clamp"),
        (
            "weld_head",
            lambda d: (d.pop("tcp"), d["neck"].update(angle_deg=120)),
            "angle_deg",
        ),
    ],
)
def test_validation_errors(tmp_path: Path, kind: str, mutate, match: str) -> None:
    default = {
        "robot": "gofa_crb15000_12_127",
        "camera": "d405",
        "weld_head": "dummy_torch",
    }[kind]
    data = load_config(kind, default)
    mutate(data)
    loader = {
        "robot": load_robot_config,
        "camera": load_camera_config,
        "weld_head": load_weld_head_config,
    }[kind]
    with pytest.raises(ConfigError, match=match):
        loader(_write(tmp_path, data))


def test_inertial_helpers() -> None:
    box = Inertial.solid_box(1.0, (0.1, 0.2, 0.3))
    assert box.inertia[0] == pytest.approx((0.04 + 0.09) / 12)
    cyl = Inertial.solid_cylinder(2.0, 0.05, 0.2)
    assert cyl.inertia[2] == pytest.approx(0.5 * 2.0 * 0.0025)
    with pytest.raises(ConfigError, match="triangle"):
        Inertial(1.0, (0, 0, 0), (1.0, 0.1, 0.1, 0, 0, 0))


def test_pose_round_trip() -> None:
    pose = Pose((0.1, -0.2, 0.3), (0.3, -0.4, 1.2))
    back = Pose.from_matrix(pose.matrix())
    np.testing.assert_allclose(back.xyz, pose.xyz)
    np.testing.assert_allclose(back.rpy, pose.rpy, atol=1e-12)
