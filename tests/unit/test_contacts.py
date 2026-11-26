import numpy as np
import pytest
from ctrl_weld.cage import Bar
from ctrl_weld.cage.contacts import find_contacts, min_clearance

R = 0.006


def test_two_touching_crossing_bars() -> None:
    bars = [
        Bar(10, [[-0.5, 0, 0], [0.5, 0, 0]], R),
        Bar(20, [[0.1, -0.5, 2 * R], [0.1, 0.5, 2 * R]], R),
    ]
    (c,) = find_contacts(bars)
    assert c.bar_ids == (10, 20)
    assert np.allclose(c.point, [0.1, 0, R])
    assert np.allclose(c.normal, [0, 0, 1])
    assert np.allclose(np.abs(c.dir_a), [1, 0, 0])
    assert np.allclose(np.abs(c.dir_b), [0, 1, 0])
    assert c.gap == pytest.approx(0.0, abs=1e-12)


def test_point_uses_both_radii() -> None:
    bars = [
        Bar(0, [[-0.5, 0, 0], [0.5, 0, 0]], 0.008),
        Bar(1, [[0, -0.5, 0.012], [0, 0.5, 0.012]], 0.004),
    ]
    (c,) = find_contacts(bars)
    assert np.allclose(c.point, [0, 0, 0.008])


def test_gap_and_tolerance() -> None:
    bars = [
        Bar(0, [[-0.5, 0, 0], [0.5, 0, 0]], R),
        Bar(1, [[0, -0.5, 2 * R + 5e-5], [0, 0.5, 2 * R + 5e-5]], R),
    ]
    (c,) = find_contacts(bars, tol=1e-4)
    assert c.gap == pytest.approx(5e-5)
    assert find_contacts(bars, tol=1e-5) == []
    # interpenetration is still a contact, with a negative gap
    bars[1] = Bar(1, [[0, -0.5, 1.5 * R], [0, 0.5, 1.5 * R]], R)
    (c,) = find_contacts(bars)
    assert c.gap == pytest.approx(-0.5 * R)
    assert min_clearance(bars) == pytest.approx(-0.5 * R)


def test_separated_bars_have_no_contact() -> None:
    bars = [
        Bar(0, [[-0.5, 0, 0], [0.5, 0, 0]], R),
        Bar(1, [[-0.5, 0.1, 0], [0.5, 0.1, 0]], R),  # parallel, 100 mm apart
        Bar(2, [[0, -0.5, 0.05], [0, 0.5, 0.05]], R),
    ]
    assert find_contacts(bars) == []
    assert min_clearance(bars) == pytest.approx(0.05 - 2 * R)


def test_end_contact_excluded_unless_requested() -> None:
    bars = [
        Bar(0, [[-0.5, 0, 0], [0.5, 0, 0]], R),
        Bar(1, [[0, 0, 2 * R], [0, 0, 0.3]], R),  # stands on bar 0 (T-junction)
    ]
    assert find_contacts(bars) == []
    (c,) = find_contacts(bars, include_ends=True)
    assert np.allclose(c.point, [0, 0, R])


def test_contact_at_bend_joint_is_counted_once() -> None:
    bent = Bar(1, [[0, -0.5, 2 * R], [0, 0, 2 * R], [0.5, 0.0, 0.3]], R)
    straight = Bar(0, [[-0.5, 0, 0], [0.5, 0, 0]], R)
    contacts = find_contacts([straight, bent])
    assert len(contacts) == 1
    assert np.allclose(contacts[0].point, [0, 0, R])


def test_line_contact_in_bend_reduces_to_middle() -> None:
    # A stirrup-like bend wrapped concentrically around a bar along x: the
    # polyline is circumscribed about the circle of radius r_a + r_b.
    ra, rb = 0.008, 0.004
    rc, n = ra + rb, 6
    dth = (np.pi / 2) / n
    angles = (np.arange(n) + 0.5) * dth
    arc = [
        [0, rc / np.cos(dth / 2) * np.cos(a), rc / np.cos(dth / 2) * np.sin(a)]
        for a in angles
    ]
    pts = [[0, rc, -0.2], *arc, [0, -0.2, rc]]
    bars = [Bar(0, [[-0.3, 0, 0], [0.3, 0, 0]], ra), Bar(1, pts, rb)]
    (c,) = find_contacts(bars, tol=1e-6)
    diag = np.array([0, 1, 1]) / np.sqrt(2)
    assert np.allclose(c.point, ra * diag, atol=1e-9)
    assert np.allclose(c.normal, diag)
    assert abs(c.dir_b @ diag) < 1e-9
    assert min_clearance(bars) == pytest.approx(0.0, abs=1e-12)


def test_two_contacts_on_same_pair_are_kept() -> None:
    u = Bar(
        1,
        [
            [-0.2, -0.1, 2 * R],
            [-0.2, 0.1, 2 * R],
            [0.2, 0.1, 2 * R],
            [0.2, -0.1, 2 * R],
        ],
        R,
    )
    bars = [Bar(0, [[-0.5, 0, 0], [0.5, 0, 0]], R), u]
    contacts = find_contacts(bars)
    assert len(contacts) == 2
    assert contacts[0].point[0] == pytest.approx(-0.2)
    assert contacts[1].point[0] == pytest.approx(0.2)
