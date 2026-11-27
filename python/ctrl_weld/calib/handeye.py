"""Eye-in-hand calibration: tool0 -> camera_color_optical_frame from checkerboard views.

Model, per view i (board fixed in the cell, camera on the flange):

    T_base_board = T_base_tool0[i] @ X @ T_cam_board[i],   X = T_tool0_cam

1. Resolve the checkerboard's 180-degree corner-order ambiguity per view: the
   rotation angle of the tool motion between two views equals that of the camera
   motion (AX = XB), so for each view the corner order that matches is kept.
2. Initial X from OpenCV's closed-form methods (Tsai, Park, Horaud, Andreff,
   Daniilidis); their spread is a sanity check.
3. Refine X and T_base_board together by least squares on the corner
   reprojection error over all views (robust loss).

Quality: reprojection RMS [px], and the spread of the per-view board poses in the
base frame (translation [mm], rotation [deg]); the board does not move, so the
spread shows how well robot poses, camera and X agree. Units: m, rad, px.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ctrl_weld.calib.board import Board, project
from ctrl_weld.calib.poses import rotation_angle_deg

METHODS = ("TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS")


def inv(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def flip_transform(board: Board) -> np.ndarray:
    """Board frame of the reversed corner order, expressed in the original frame."""
    F = np.diag([-1.0, -1.0, 1.0, 1.0])
    F[0, 3] = (board.cols - 1) * board.square
    F[1, 3] = (board.rows - 1) * board.square
    return F


def resolve_flips(
    T_base_tool: list[np.ndarray], T_cam_board: list[np.ndarray], board: Board
) -> list[bool]:
    """Per view: True if its corner order must be reversed to match view 0.

    Uses the rotation-angle invariant of AX = XB against every already-resolved
    view (robust to a single near-degenerate pair).
    """
    F = flip_transform(board)
    n = len(T_base_tool)
    flips = [False] * n
    resolved = [T_cam_board[0]]
    for i in range(1, n):
        cost = []
        for cand in (T_cam_board[i], T_cam_board[i] @ F):
            c = 0.0
            for j, Bj in enumerate(resolved):
                a = rotation_angle_deg((inv(T_base_tool[j]) @ T_base_tool[i])[:3, :3])
                b = rotation_angle_deg((Bj @ inv(cand))[:3, :3])
                c += (a - b) ** 2
            cost.append(c)
        flips[i] = cost[1] < cost[0]
        resolved.append(T_cam_board[i] @ F if flips[i] else T_cam_board[i])
    return flips


def closed_form(
    T_base_tool: list[np.ndarray], T_cam_board: list[np.ndarray]
) -> dict[str, np.ndarray]:
    """X = T_tool0_cam from each OpenCV method that succeeds."""
    import cv2

    R_g = [T[:3, :3] for T in T_base_tool]
    t_g = [T[:3, 3] for T in T_base_tool]
    R_t = [T[:3, :3] for T in T_cam_board]
    t_t = [T[:3, 3] for T in T_cam_board]
    out = {}
    for name in METHODS:
        try:
            R, t = cv2.calibrateHandEye(
                R_g, t_g, R_t, t_t, method=getattr(cv2, f"CALIB_HAND_EYE_{name}")
            )
        except cv2.error:
            continue
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = R, t.ravel()
        if np.all(np.isfinite(X)):
            out[name] = X
    return out


def _vec_to_T(v: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(v[:3]).as_matrix()
    T[:3, 3] = v[3:]
    return T


def _T_to_vec(T: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def board_in_base(
    T_base_tool: list[np.ndarray], X: np.ndarray, T_cam_board: list[np.ndarray]
) -> list[np.ndarray]:
    return [Tb @ X @ Tc for Tb, Tc in zip(T_base_tool, T_cam_board, strict=True)]


def mean_pose(Ts: list[np.ndarray]) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    T[:3, :3] = (
        Rotation.from_matrix(np.array([t[:3, :3] for t in Ts])).mean().as_matrix()
    )
    T[:3, 3] = np.mean([t[:3, 3] for t in Ts], axis=0)
    return T


def spread(Ts: list[np.ndarray], ref: np.ndarray) -> tuple[float, float]:
    """RMS translation [mm] and rotation [deg] of poses about ``ref``."""
    dt = [np.linalg.norm(T[:3, 3] - ref[:3, 3]) * 1000 for T in Ts]
    dr = [rotation_angle_deg(ref[:3, :3].T @ T[:3, :3]) for T in Ts]
    return float(np.sqrt(np.mean(np.square(dt)))), float(
        np.sqrt(np.mean(np.square(dr)))
    )


@dataclass
class HandEyeResult:
    T_tool0_cam: np.ndarray  # refined X
    T_base_board: np.ndarray
    rms_px: float  # reprojection RMS over all corners, refined
    per_view_rms_px: list[float]
    board_spread_mm: float  # per-view board poses in base, about the mean
    board_spread_deg: float
    methods: dict[str, np.ndarray] = field(default_factory=dict)  # closed-form X
    method_spread_mm: float = 0.0  # max distance of a method's X from the refined X
    method_spread_deg: float = 0.0
    flipped_views: list[int] = field(default_factory=list)
    n_views: int = 0

    def summary(self) -> str:
        t = self.T_tool0_cam[:3, 3] * 1000
        lines = [
            f"views: {self.n_views} (corner order flipped in {self.flipped_views or 'none'})",
            f"tool0 -> camera_color_optical_frame: xyz = [{t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f}] mm",
            f"reprojection RMS: {self.rms_px:.3f} px (worst view {max(self.per_view_rms_px):.3f} px)",
            f"board pose spread in base: {self.board_spread_mm:.2f} mm, {self.board_spread_deg:.3f} deg",
            (
                f"closed-form methods vs refined: up to {self.method_spread_mm:.2f} mm, "
                f"{self.method_spread_deg:.3f} deg ({', '.join(self.methods)})"
            ),
        ]
        return "\n".join(lines)


def solve(
    T_base_tool: list[np.ndarray],
    T_cam_board: list[np.ndarray],
    corners: list[np.ndarray],
    board: Board,
    K: np.ndarray,
) -> HandEyeResult:
    """Hand-eye calibration from >= 3 views (use 10-20 with varied orientations)."""
    from scipy.optimize import least_squares

    n = len(T_base_tool)
    if n < 3 or len(T_cam_board) != n or len(corners) != n:
        raise ValueError(f"need >= 3 matching views, got {n}")
    flips = resolve_flips(T_base_tool, T_cam_board, board)
    F = flip_transform(board)
    T_cb = [T @ F if f else T for T, f in zip(T_cam_board, flips, strict=True)]
    obj = board.object_points
    # Corner i of a flipped view is object point (N-1-i) of the original frame.
    cor = [c[::-1].copy() if f else c for c, f in zip(corners, flips, strict=True)]

    methods = closed_form(T_base_tool, T_cb)
    if not methods:
        raise RuntimeError("all closed-form hand-eye methods failed")
    X0 = methods.get("PARK", next(iter(methods.values())))
    B0 = mean_pose(board_in_base(T_base_tool, X0, T_cb))

    def residuals(v: np.ndarray) -> np.ndarray:
        X, Tbb = _vec_to_T(v[:6]), _vec_to_T(v[6:])
        Xi = inv(X)
        res = []
        for Tbt, c in zip(T_base_tool, cor, strict=True):
            T_cam_b = Xi @ inv(Tbt) @ Tbb
            res.append((project(obj, T_cam_b, K) - c).ravel())
        return np.concatenate(res)

    sol = least_squares(
        residuals,
        np.r_[_T_to_vec(X0), _T_to_vec(B0)],
        loss="soft_l1",
        f_scale=1.0,
        x_scale="jac",
    )
    X, Tbb = _vec_to_T(sol.x[:6]), _vec_to_T(sol.x[6:])
    r = residuals(sol.x).reshape(n, -1, 2)
    per_view = [float(np.sqrt(np.mean(np.sum(rv**2, axis=1)))) for rv in r]
    rms = float(np.sqrt(np.mean(np.sum(r.reshape(-1, 2) ** 2, axis=1))))
    s_mm, s_deg = spread(board_in_base(T_base_tool, X, T_cb), Tbb)
    m_mm = max(np.linalg.norm(Xm[:3, 3] - X[:3, 3]) * 1000 for Xm in methods.values())
    m_deg = max(rotation_angle_deg(X[:3, :3].T @ Xm[:3, :3]) for Xm in methods.values())
    return HandEyeResult(
        X,
        Tbb,
        rms,
        per_view,
        s_mm,
        s_deg,
        methods,
        float(m_mm),
        float(m_deg),
        [i for i, f in enumerate(flips) if f],
        n,
    )
