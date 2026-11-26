import numpy as np
import pytest
from ctrl_weld.cage.model import Bar, Cage, Crossing, CrossingState
from ctrl_weld.eval.metrics import aggregate, evaluate_scene, match_points
from ctrl_weld.eval.run import parse_seeds
from ctrl_weld.perception.crossings import DetectedCrossing

O, T, W = CrossingState.OPEN, CrossingState.TIED, CrossingState.WELDED


def test_match_points_gate_and_optimality() -> None:
    gt = np.array([[0, 0, 0], [0.03, 0, 0], [1, 1, 1]], float)
    det = np.array([[0.014, 0, 0], [0.02, 0, 0], [0.5, 0, 0]], float)
    pairs = sorted(match_points(det, gt, 0.02))
    # greedy would pair det0 (0.014) with gt0 and det1 with gt1 (0.01): optimal too
    assert pairs == [(0, 0), (1, 1)]
    assert match_points(det, gt, 0.005) == []
    assert match_points(np.zeros((0, 3)), gt, 0.02) == []


def gt_cage(states: list[CrossingState]) -> Cage:
    bars = [
        Bar(0, [[0, 0, 0], [1, 0, 0]], 0.005),
        Bar(1, [[0, 0, 0.01], [0, 1, 0.01]], 0.005),
    ]
    T = np.eye(4)
    T[:3, 3] = [1.0, 2.0, 0.0]  # cage -> world offset must be applied
    cr = [
        Crossing(i, (0, 1), [0.1 * i, 0, 0.005], [1, 0, 0], [0, 1, 0], [0, 0, 1], s)
        for i, s in enumerate(states)
    ]
    return Cage(bars, cr, T_world_cage=T)


def det(point: list[float], state: CrossingState, normal=(0, 0, 1)) -> DetectedCrossing:
    c = Crossing(
        0, (0, 1), np.add(point, [1.0, 2.0, 0.0]), [1, 0, 0], [0, 1, 0], normal, state
    )
    return DetectedCrossing(c, 0.9, False)


def test_evaluate_scene_counts() -> None:
    cage = gt_cage([O, O, T, W, O])
    dets = [
        det([0.0, 0.001, 0.005], O),  # open -> open (TP), 1 mm off
        det([0.1, 0, 0.005], T),  # open -> tied (FN)
        det([0.2, 0, 0.005], O, normal=(0, 0, -1)),  # tied -> open (FP), flipped
        det([0.3, 0, 0.005], W),  # welded -> welded
        # gt 4 (open) missed (FN)
        det([0.0, 0.5, 0.0], O),  # unmatched open (FP)
    ]
    vis = np.array([True, True, True, True, False])
    m = evaluate_scene(dets, cage, gate=0.02, visible=vis)
    assert (m.n_gt, m.n_det, m.n_matched) == (5, 5, 4)
    assert (m.open_tp, m.open_fn, m.open_fp) == (1, 2, 2)
    assert (m.open_tp_visible, m.open_fn_visible, m.open_fp_visible) == (1, 1, 2)
    assert m.confusion == [[1, 1, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]]
    assert m.fp_states == [1, 0, 0]
    assert (m.open_tp_auto, m.open_fn_auto, m.open_fp_auto) == (1, 2, 2)
    dets[2].needs_review = True  # the tied crossing called open is flagged
    m2 = evaluate_scene(dets, cage, gate=0.02, visible=vis)
    assert (m2.open_tp_auto, m2.open_fn_auto, m2.open_fp_auto) == (1, 2, 1)
    assert m2.open_fp == 2
    assert max(m.pos_err_mm) == pytest.approx(1.0)
    assert max(m.normal_err_deg) == pytest.approx(180.0)

    s = aggregate([m, m])
    assert s["open"]["recall"] == pytest.approx(1 / 3)
    assert s["open"]["precision"] == pytest.approx(1 / 3)
    assert s["open"]["recall_visible"] == pytest.approx(0.5)
    assert s["crossings"]["recall"] == pytest.approx(0.8)
    assert s["normal_error_deg"]["flipped"] == 2
    assert s["position_error_mm"]["median"] == pytest.approx(0.0)


def test_parse_seeds() -> None:
    assert parse_seeds("0-3") == [0, 1, 2, 3]
    assert parse_seeds("5") == [5]
    assert parse_seeds("0,2,7-8") == [0, 2, 7, 8]
