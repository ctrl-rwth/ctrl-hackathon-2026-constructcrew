"""Hand-eye calibration: board detection, pose input, solver (synthetic, no camera)."""

from __future__ import annotations

import math
import shutil

import numpy as np
import pytest
from ctrl_weld.calib.board import Board, board_pose, detect, project, render_board
from ctrl_weld.calib.handeye import flip_transform, inv, solve
from ctrl_weld.calib.poses import (
    matrix_to_quat_wxyz,
    parse_pose,
    quat_wxyz_to_matrix,
    robtarget_to_T,
    rotation_angle_deg,
)
from ctrl_weld.urdf import make_transform

BOARD = Board(9, 6, 0.02)
K = np.array([[434.0, 0.0, 423.2], [0.0, 433.4, 235.2], [0.0, 0.0, 1.0]])
W, H = 848, 480


def look_at(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """T_frame_cam for an optical frame (z forward, y down) at cam_pos."""
    z = target - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(-up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = cam_pos
    return T


def board_center() -> np.ndarray:
    return np.array(
        [(BOARD.cols - 1) * BOARD.square / 2, (BOARD.rows - 1) * BOARD.square / 2, 0.0]
    )


def test_object_points_and_render() -> None:
    obj = BOARD.object_points
    assert obj.shape == (54, 3)
    np.testing.assert_allclose(obj[1], [0.02, 0, 0])
    np.testing.assert_allclose(obj[9], [0, 0.02, 0])
    img = render_board(BOARD, 30)
    assert img.shape == (7 * 30 + 60, 10 * 30 + 60)


def test_detect_board_in_warped_image() -> None:
    import cv2

    pps, margin = 40, 1
    img = render_board(BOARD, pps, margin)
    # board-image px -> metric board coords (inner corner (0,0) at px (m+pps, m+pps))
    m = margin * pps + pps
    A = np.array(
        [
            [BOARD.square / pps, 0, -m * BOARD.square / pps],
            [0, BOARD.square / pps, -m * BOARD.square / pps],
            [0, 0, 1],
        ]
    )
    T_cam_board = inv(
        look_at(
            board_center() + [0.03, -0.02, -0.25],
            board_center(),
            np.array([0, -1.0, 0]),
        )
    )
    Hm = K @ np.column_stack(
        [T_cam_board[:3, 0], T_cam_board[:3, 1], T_cam_board[:3, 3]]
    )
    warped = cv2.warpPerspective(
        img, Hm @ A, (W, H), flags=cv2.INTER_AREA, borderValue=180
    )
    rgb = np.repeat(warped[..., None], 3, axis=2)
    det = detect(rgb, BOARD, K)
    assert det is not None
    assert det.rms_px < 0.3
    T = det.T_cam_board
    # Either corner order is acceptable here (the solver resolves the 180 deg flip).
    cands = [T, T @ flip_transform(BOARD)]
    err = min(np.linalg.norm(c[:3, 3] - T_cam_board[:3, 3]) for c in cands)
    assert err < 1e-3
    assert detect(np.full((H, W, 3), 128, np.uint8), BOARD, K) is None


def _synthetic_views(
    n: int, X: np.ndarray, T_base_board: np.ndarray, noise_px: float, seed: int
):
    rng = np.random.default_rng(seed)
    tools, T_cb, corners = [], [], []
    c = board_center()
    while len(tools) < n:
        # camera 0.2-0.35 m from the board on the viewer side (-z), varied tilt
        d = rng.uniform(0.2, 0.35)
        lateral = rng.uniform(-0.12, 0.12, 2)
        cam_pos = c + np.array([lateral[0], lateral[1], -d])
        roll = rng.uniform(-0.6, 0.6)
        up = np.array([math.sin(roll), -math.cos(roll), 0.0])
        T_board_cam = look_at(cam_pos, c + np.r_[rng.uniform(-0.03, 0.03, 2), 0], up)
        T_cam_board = inv(T_board_cam)
        uv = project(BOARD.object_points, T_cam_board, K)
        if not (
            np.all(uv[:, 0] > 5)
            and np.all(uv[:, 0] < W - 5)
            and np.all(uv[:, 1] > 5)
            and np.all(uv[:, 1] < H - 5)
        ):
            continue
        uv = uv + rng.normal(0, noise_px, uv.shape)
        T_base_tool = T_base_board @ T_board_cam @ inv(X)
        det = board_pose(uv, BOARD, K)
        tools.append(T_base_tool)
        T_cb.append(det.T_cam_board)
        corners.append(uv)
    return tools, T_cb, corners


@pytest.mark.parametrize("flip_views", [[], [2, 5, 7]])
def test_handeye_recovers_mount(flip_views: list[int]) -> None:
    X = make_transform([0.01, 0.065, 0.06], [-1.6, 0.05, -1.55])  # tool0 -> optical
    T_base_board = make_transform([0.6, 0.1, 0.02], [0.0, math.pi, 0.3])
    tools, T_cb, corners = _synthetic_views(12, X, T_base_board, 0.2, seed=3)
    F = flip_transform(BOARD)
    for i in flip_views:  # simulate OpenCV returning the reversed corner order
        corners[i] = corners[i][::-1].copy()
        T_cb[i] = T_cb[i] @ F
    res = solve(tools, T_cb, corners, BOARD, K)
    assert res.flipped_views == flip_views
    assert np.linalg.norm(res.T_tool0_cam[:3, 3] - X[:3, 3]) < 1e-3  # < 1 mm
    assert rotation_angle_deg(res.T_tool0_cam[:3, :3].T @ X[:3, :3]) < 0.1
    assert res.rms_px < 0.4
    assert res.board_spread_mm < 1.0
    assert set(res.methods) >= {"TSAI", "PARK"}


def test_handeye_needs_views() -> None:
    with pytest.raises(ValueError):
        solve([np.eye(4)] * 2, [np.eye(4)] * 2, [np.zeros((54, 2))] * 2, BOARD, K)


def test_quaternion_round_trip_and_robtarget() -> None:
    R = make_transform(rpy=[0.3, -0.4, 1.2])[:3, :3]
    q = matrix_to_quat_wxyz(R)
    np.testing.assert_allclose(quat_wxyz_to_matrix(q), R, atol=1e-12)
    # ABB: tool0 pointing down = rotation of 180 deg about y -> q = [0, 0, 1, 0]
    T = robtarget_to_T([600, 0, 450], [0, 0, 1, 0])
    np.testing.assert_allclose(T[:3, 3], [0.6, 0, 0.45])
    np.testing.assert_allclose(T[:3, 2], [0, 0, -1], atol=1e-12)


def test_parse_pose_errors() -> None:
    pose = parse_pose("p 600, 0, 450, 0, 0, 1, 0")
    assert pose.robtarget == [600, 0, 450, 0, 0, 1, 0] and pose.joints_deg is None
    for bad in ("", "p 1 2 3", "j 1 2 3", "x 1 2 3 4 5 6"):
        with pytest.raises(ValueError):
            parse_pose(bad)


def test_parse_joints_uses_fk_and_cross_checks() -> None:
    from ctrl_weld.description import xacro_available

    if not xacro_available():
        pytest.skip("xacro not available")
    from ctrl_weld.calib.poses import FlangeFK

    fk = FlangeFK()
    zero = parse_pose("j 0 0 0 0 0 0", fk)
    # CRB 15000-12/1.27 at zero: tool0 at x = 0.635, z = 1.235 m, z axis along +x
    np.testing.assert_allclose(zero.T_base_tool0[:3, 3], [0.635, 0, 1.235], atol=1e-9)
    j = [10, 20, 30, 40, 50, 60]
    T = fk(j)
    q = matrix_to_quat_wxyz(T[:3, :3])
    line = (
        "p "
        + " ".join(f"{v:.4f}" for v in T[:3, 3] * 1000)
        + " "
        + " ".join(map(str, q))
    )
    both = parse_pose(line + "; j " + " ".join(map(str, j)), fk)
    assert both.fk_mismatch_mm < 0.01 and both.fk_mismatch_deg < 0.01


def test_update_mount(tmp_path) -> None:
    from ctrl_weld.calib.cli import update_mount
    from ctrl_weld.config import config_path
    from ctrl_weld.hardware import load_camera_config

    path = tmp_path / "d405.yaml"
    shutil.copy(config_path("camera", "d405"), path)
    update_mount(path, (0.01, 0.07, 0.05), (0.1, -1.3, -1.5), "test")
    cam = load_camera_config(path)
    np.testing.assert_allclose(cam.mount.xyz, (0.01, 0.07, 0.05))
    np.testing.assert_allclose(cam.mount.rpy, (0.1, -1.3, -1.5))
    assert "# test" in path.read_text()


def test_mount_round_trip_reproduces_handeye(tmp_path) -> None:
    """X -> camera_link mount in the YAML -> camera config FK gives X back."""
    from ctrl_weld.calib.cli import update_mount
    from ctrl_weld.config import config_path
    from ctrl_weld.hardware import camera_link_pose_from_optical, load_camera_config

    X = make_transform([0.012, 0.064, 0.058], [-1.62, 0.04, -1.52])
    path = tmp_path / "d405.yaml"
    shutil.copy(config_path("camera", "d405"), path)
    cam = load_camera_config(path)
    mount = camera_link_pose_from_optical(X, cam.color_offset)
    update_mount(path, mount.xyz, mount.rpy, "round trip")
    cam = load_camera_config(path)
    np.testing.assert_allclose(cam.mount.matrix() @ cam.optical_in_link(), X, atol=1e-6)


def test_load_board_counts_squares(tmp_path) -> None:
    from ctrl_weld.calib.board import load_board

    assert load_board() == Board(6, 7, 0.03)  # default: 7 x 8 squares of 30 mm
    bad = tmp_path / "b.yaml"
    bad.write_text("squares: [8, 8]\nsquare_size: 0.03\n")
    with pytest.raises(ValueError, match="different"):
        load_board(bad)
