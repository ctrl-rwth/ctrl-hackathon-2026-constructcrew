"""Perception metrics against generator / simulator ground truth.

Ground truth is used here only (rule 3: never as a perception input).

Matching: detections and ground-truth crossings (world frame) are paired by
the Hungarian algorithm on point distance, pairs farther apart than ``gate``
[m] are not allowed.

OPEN-crossing metrics (the crossings the robot has to weld):

* TP: a ground-truth OPEN crossing matched to a detection called OPEN;
* FN (miss): a ground-truth OPEN crossing unmatched or called TIED/WELDED;
* FP: a detection called OPEN that is unmatched or matched to a TIED/WELDED
  crossing (the robot would weld something already connected, or nothing).

All crossings additionally get detection recall/precision (position only), a
state confusion matrix, position error [mm] and normal angle error [deg].
"Auto" variants count only detections without ``needs_review`` as called
(what a robot would weld without an operator); flagged ones are neither TP
nor FP there. "Visible" variants count only ground-truth crossings the cameras actually saw
(see :func:`crossing_visibility`); detections matched to an unseen crossing
are then ignored rather than counted as false positives.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ctrl_weld.cage.model import Cage, CrossingState
from ctrl_weld.geometry import transform_points, transform_vectors
from ctrl_weld.perception.crossings import DetectedCrossing
from ctrl_weld.perception.synthetic import (
    Frame,
    backproject,
)

STATES: tuple[CrossingState, ...] = (
    CrossingState.OPEN,
    CrossingState.TIED,
    CrossingState.WELDED,
)
_IDX = {s: i for i, s in enumerate(STATES)}


def match_points(
    det: NDArray[np.float64], gt: NDArray[np.float64], gate: float
) -> list[tuple[int, int]]:
    """Optimal one-to-one pairs ``(i_det, j_gt)`` with distance <= ``gate``."""
    det = np.asarray(det, dtype=np.float64).reshape(-1, 3)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 3)
    if len(det) == 0 or len(gt) == 0:
        return []
    d = np.linalg.norm(det[:, None, :] - gt[None, :, :], axis=2)
    big = 1e6
    cost = np.where(d <= gate, d, big)
    rows, cols = linear_sum_assignment(cost)
    return [
        (int(i), int(j)) for i, j in zip(rows, cols, strict=True) if d[i, j] <= gate
    ]


def gt_world(cage: Cage) -> tuple[NDArray, NDArray, list[CrossingState]]:
    """Ground-truth crossing points, normals (world frame) and states."""
    if not cage.crossings:
        return np.zeros((0, 3)), np.zeros((0, 3)), []
    pts = transform_points(
        cage.T_world_cage, np.array([c.point for c in cage.crossings])
    )
    nrm = transform_vectors(
        cage.T_world_cage, np.array([c.normal for c in cage.crossings])
    )
    return pts, nrm, [c.state for c in cage.crossings]


def crossing_visibility(
    cage: Cage,
    frames: Sequence[Frame],
    radius: float = 0.015,
    min_pixels_per_bar: int = 10,
    stride: int = 2,
) -> NDArray[np.bool_]:
    """Which ground-truth crossings the frames saw (uses the synthetic labels).

    A crossing is visible if each of its two bars shows at least
    ``min_pixels_per_bar`` valid pixels (at ``stride``) within ``radius`` [m]
    of the crossing point, summed over all frames. Frames without labels
    count every crossing as visible.
    """
    pts, _, _ = gt_world(cage)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if any(f.labels is None for f in frames):
        return np.ones(n, dtype=bool)
    tree = cKDTree(pts)
    counts = np.zeros((n, 2), dtype=np.int64)
    bar_ids = np.array([c.bar_ids for c in cage.crossings])
    for f in frames:
        wp, flat = backproject(f.depth, f.K, f.T_world_cam, stride)
        lab = np.asarray(f.labels).ravel()[flat]
        dist, j = tree.query(wp, distance_upper_bound=radius)
        hit = np.isfinite(dist)
        j, lab = j[hit], lab[hit]
        for side in (0, 1):
            m = lab == bar_ids[j, side]
            np.add.at(counts[:, side], j[m], 1)
    return np.all(counts >= min_pixels_per_bar, axis=1)


@dataclass
class SceneMetrics:
    """Metrics of one scene (one cage, one scan)."""

    n_gt: int
    n_det: int
    n_matched: int
    # confusion[i][j]: GT state i (open, tied, welded) -> detected state j
    # (open, tied, welded, missed)
    confusion: list[list[int]]
    fp_states: list[int]  # unmatched detections per detected state
    open_tp: int
    open_fn: int
    open_fp: int
    pos_err_mm: list[float] = field(default_factory=list)
    normal_err_deg: list[float] = field(default_factory=list)
    needs_review: int = 0
    # Same counts restricted to visible ground truth.
    n_gt_visible: int = 0
    open_tp_visible: int = 0
    open_fn_visible: int = 0
    open_fp_visible: int = 0
    n_matched_visible: int = 0
    n_det_visible: int = 0  # detections not matched to unseen crossings
    # OPEN counts over detections without needs_review.
    open_tp_auto: int = 0
    open_fn_auto: int = 0
    open_fp_auto: int = 0
    timings: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_scene(
    detections: Sequence[DetectedCrossing],
    cage: Cage,
    gate: float = 0.02,
    visible: NDArray[np.bool_] | None = None,
    timings: dict[str, float] | None = None,
) -> SceneMetrics:
    """Match ``detections`` (world frame) to ``cage``'s crossings and count."""
    gp, gn, gs = gt_world(cage)
    vis = np.ones(len(gp), dtype=bool) if visible is None else np.asarray(visible)
    dp = np.array([d.crossing.point for d in detections]).reshape(-1, 3)
    pairs = match_points(dp, gp, gate)
    det_of_gt = {j: i for i, j in pairs}
    matched_det = {i for i, _ in pairs}

    conf = np.zeros((3, 4), dtype=np.int64)
    fp_states = np.zeros(3, dtype=np.int64)
    pos, ang = [], []
    o_tp = o_fn = o_fp = 0
    v_tp = v_fn = v_fp = 0
    a_tp = a_fn = a_fp = 0
    for j, st in enumerate(gs):
        i = det_of_gt.get(j)
        ds = detections[i].state if i is not None else None
        conf[_IDX[st], _IDX[ds] if ds is not None else 3] += 1
        if i is not None:
            pos.append(1000.0 * float(np.linalg.norm(dp[i] - gp[j])))
            c = float(np.clip(detections[i].crossing.normal @ gn[j], -1.0, 1.0))
            ang.append(float(np.degrees(np.arccos(c))))
        auto = (
            i is not None
            and ds is CrossingState.OPEN
            and not detections[i].needs_review
        )
        if st is CrossingState.OPEN:
            ok = ds is CrossingState.OPEN
            o_tp += ok
            o_fn += not ok
            a_tp += auto
            a_fn += not auto
            if vis[j]:
                v_tp += ok
                v_fn += not ok
        elif ds is CrossingState.OPEN:
            o_fp += 1
            v_fp += bool(vis[j])
            a_fp += auto
    for i, d in enumerate(detections):
        if i not in matched_det:
            fp_states[_IDX[d.state]] += 1
            if d.state is CrossingState.OPEN:
                o_fp += 1
                v_fp += 1
                a_fp += not d.needs_review
    unseen_matches = sum(1 for i, j in pairs if not vis[j])
    return SceneMetrics(
        n_gt=len(gp),
        n_det=len(detections),
        n_matched=len(pairs),
        confusion=conf.tolist(),
        fp_states=fp_states.tolist(),
        open_tp=o_tp,
        open_fn=o_fn,
        open_fp=o_fp,
        pos_err_mm=pos,
        normal_err_deg=ang,
        needs_review=int(sum(d.needs_review for d in detections)),
        n_gt_visible=int(vis.sum()),
        open_tp_visible=v_tp,
        open_fn_visible=v_fn,
        open_fp_visible=v_fp,
        n_matched_visible=len(pairs) - unseen_matches,
        n_det_visible=len(detections) - unseen_matches,
        open_tp_auto=a_tp,
        open_fn_auto=a_fn,
        open_fp_auto=a_fp,
        timings=dict(timings or {}),
    )


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b > 0 else float("nan")


def _stats(x: Sequence[float]) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    if len(a) == 0:
        return {"mean": float("nan"), "median": float("nan"), "p95": float("nan")}
    return {
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
    }


def aggregate(scenes: Sequence[SceneMetrics]) -> dict[str, Any]:
    """Pooled metrics over scenes."""

    def tot(name: str) -> int:
        return int(sum(getattr(s, name) for s in scenes))

    conf = np.sum([np.asarray(s.confusion) for s in scenes], axis=0).astype(int)
    fp_states = np.sum([np.asarray(s.fp_states) for s in scenes], axis=0).astype(int)
    pos = [e for s in scenes for e in s.pos_err_mm]
    ang = [e for s in scenes for e in s.normal_err_deg]
    flipped = [a for a in ang if a > 90.0]
    timing_keys = sorted({k for s in scenes for k in s.timings})
    timings = {
        k: float(np.mean([s.timings.get(k, np.nan) for s in scenes]))
        for k in timing_keys
    }
    n_gt, n_det, n_match = tot("n_gt"), tot("n_det"), tot("n_matched")
    tp, fn, fp = tot("open_tp"), tot("open_fn"), tot("open_fp")
    vtp, vfn, vfp = (
        tot("open_tp_visible"),
        tot("open_fn_visible"),
        tot("open_fp_visible"),
    )
    atp, afn, afp = tot("open_tp_auto"), tot("open_fn_auto"), tot("open_fp_auto")
    n_state_ok = int(np.trace(conf[:, :3]))
    return {
        "scenes": len(scenes),
        "crossings": {
            "gt": n_gt,
            "detected": n_det,
            "matched": n_match,
            "recall": _ratio(n_match, n_gt),
            "precision": _ratio(n_match, n_det),
            "gt_visible": tot("n_gt_visible"),
            "recall_visible": _ratio(tot("n_matched_visible"), tot("n_gt_visible")),
            "precision_visible": _ratio(tot("n_matched_visible"), tot("n_det_visible")),
            "state_accuracy_matched": _ratio(n_state_ok, n_match),
            "needs_review": tot("needs_review"),
        },
        "open": {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "recall": _ratio(tp, tp + fn),
            "precision": _ratio(tp, tp + fp),
            "recall_visible": _ratio(vtp, vtp + vfn),
            "precision_visible": _ratio(vtp, vtp + vfp),
            "recall_auto": _ratio(atp, atp + afn),
            "precision_auto": _ratio(atp, atp + afp),
        },
        "confusion": {
            "rows_gt": [s.value for s in STATES],
            "cols_det": [s.value for s in STATES] + ["missed"],
            "matrix": conf.tolist(),
            "unmatched_detections": dict(
                zip([s.value for s in STATES], fp_states.tolist(), strict=True)
            ),
        },
        "position_error_mm": _stats(pos),
        "normal_error_deg": {
            **_stats(ang),
            "flipped": len(flipped),
            "not_flipped": _stats([a for a in ang if a <= 90.0]),
        },
        "timings_s": timings,
    }


__all__ = [
    "STATES",
    "SceneMetrics",
    "aggregate",
    "crossing_visibility",
    "evaluate_scene",
    "gt_world",
    "match_points",
]
