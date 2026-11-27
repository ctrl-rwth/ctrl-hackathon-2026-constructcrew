"""Checkerboard model, corner detection and board pose (PnP).

Board frame (OpenCV): origin at the first inner corner, x along ``cols``, y along
``rows``, z = x cross y (into the board when its printed side faces the camera).
Units: m, px. Transforms are 4x4 ``T_a_b`` (pose of b in a).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ctrl_weld.config import load_config


@dataclass(frozen=True)
class Board:
    cols: int  # inner corners along x
    rows: int  # inner corners along y
    square: float  # m

    @property
    def object_points(self) -> np.ndarray:
        """(cols*rows, 3) corner positions in the board frame [m], row-major."""
        xs, ys = np.meshgrid(np.arange(self.cols), np.arange(self.rows))
        pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
        return pts * self.square

    @property
    def pattern_size(self) -> tuple[int, int]:
        return (self.cols, self.rows)


def load_board(name_or_path: str | Path = "checkerboard") -> Board:
    """Board from ``configs/calib/<name>.yaml``: ``squares: [cols, rows]`` (squares
    per side, as printed) and ``square_size`` [m]. Inner corners = squares - 1."""
    data = load_config("calib", name_or_path)
    sq_cols, sq_rows = (int(v) for v in data["squares"])
    square = float(data["square_size"])
    if sq_cols < 3 or sq_rows < 3 or square <= 0:
        raise ValueError(f"bad board: squares {sq_cols}x{sq_rows}, square {square}")
    if sq_cols == sq_rows:
        # A square grid has a 90-degree ambiguity: the corner order is not unique.
        raise ValueError("use a board with different square counts (e.g. 7x8)")
    return Board(sq_cols - 1, sq_rows - 1, square)


@dataclass(frozen=True)
class Detection:
    corners: np.ndarray  # (N, 2) px, same order as Board.object_points
    T_cam_board: np.ndarray  # 4x4, board in the camera optical frame
    rms_px: float  # PnP reprojection RMS
    distance_m: float  # camera -> board origin


def to_gray(image: np.ndarray) -> np.ndarray:
    import cv2

    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def find_corners(gray: np.ndarray, board: Board) -> np.ndarray | None:
    """Sub-pixel inner corners (N, 2) or None. Uses the sector-based detector."""
    import cv2

    flags = (
        cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    )
    ok, corners = cv2.findChessboardCornersSB(gray, board.pattern_size, flags=flags)
    if not ok:
        return None
    corners = corners.reshape(-1, 2).astype(np.float64)
    return _canonical_order(corners, board)


def _canonical_order(corners: np.ndarray, board: Board) -> np.ndarray:
    """Fix the 180-degree ambiguity: first corner in the image's upper-left half.

    OpenCV may return the grid starting from either end. Choosing the end whose
    first corner is closer to the image origin keeps the board frame stable
    between views as long as the board is not turned upside down.
    """
    if np.sum(corners[0]) > np.sum(corners[-1]):
        corners = corners[::-1].copy()
    return corners


def project(points_b: np.ndarray, T_cam_b: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pinhole projection (no distortion) of (N, 3) points given in frame b."""
    p = points_b @ T_cam_b[:3, :3].T + T_cam_b[:3, 3]
    uv = p @ K.T
    return uv[:, :2] / uv[:, 2:3]


def board_pose(
    corners: np.ndarray, board: Board, K: np.ndarray, dist: np.ndarray | None = None
) -> Detection:
    """Board pose in the camera optical frame from detected corners (IPPE + LM)."""
    import cv2

    obj = board.object_points
    dist = np.zeros(5) if dist is None else np.asarray(dist, dtype=float)
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, corners, K, dist, rvec, tvec)
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    reproj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(
        np.sqrt(np.mean(np.sum((reproj.reshape(-1, 2) - corners) ** 2, axis=1)))
    )
    return Detection(corners, T, rms, float(np.linalg.norm(T[:3, 3])))


def detect(
    image: np.ndarray, board: Board, K: np.ndarray, dist: np.ndarray | None = None
) -> Detection | None:
    corners = find_corners(to_gray(image), board)
    if corners is None:
        return None
    return board_pose(corners, board, K, dist)


def render_board(
    board: Board, px_per_square: int = 40, margin_squares: int = 1
) -> np.ndarray:
    """A synthetic printed board image (white margin), for tests and printing."""
    n_x, n_y = board.cols + 1, board.rows + 1  # squares
    m = margin_squares * px_per_square
    img = np.full(
        (n_y * px_per_square + 2 * m, n_x * px_per_square + 2 * m), 255, np.uint8
    )
    for j in range(n_y):
        for i in range(n_x):
            if (i + j) % 2 == 0:
                y0, x0 = m + j * px_per_square, m + i * px_per_square
                img[y0 : y0 + px_per_square, x0 : x0 + px_per_square] = 0
    return img
