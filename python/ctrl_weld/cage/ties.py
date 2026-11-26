"""Tie wire and weld bead geometry at a crossing (cage frame).

Local crossing frame: ``n`` = crossing normal (from bar a towards bar b, the
torch side), ``u`` = tangent of bar a, ``v = n x u`` (roughly bar b's tangent).
Bar a's centreline passes through ``point - r_a n``, bar b's through
``point + r_b n``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.model import Bar, Crossing, TieWire, WeldBead
from ctrl_weld.cage.params import TieParams
from ctrl_weld.geometry import (
    any_perpendicular,
    points_to_polyline,
    rotation_about_axis,
    unit,
)

Vec3 = NDArray[np.float64]


def crossing_frame(c: Crossing) -> tuple[Vec3, Vec3, Vec3]:
    """Right-handed ``(u, v, n)`` with ``n`` = normal and ``u`` ~ bar a tangent."""
    n = c.normal
    u_raw = c.dir_a - (c.dir_a @ n) * n
    u = unit(u_raw) if np.linalg.norm(u_raw) > 1e-9 else any_perpendicular(n)
    return u, np.cross(n, u), n


def _arc(
    center: Vec3, ex: Vec3, ey: Vec3, ax: float, ay: float, a0: float, a1: float, k: int
) -> NDArray:
    """Elliptic arc ``center + ax cos(a) ex + ay sin(a) ey`` for a in [a0, a1]."""
    a = np.linspace(a0, a1, k)
    return center + np.outer(ax * np.cos(a), ex) + np.outer(ay * np.sin(a), ey)


def _pigtail(
    base: Vec3, axis: Vec3, length: float, r_w: float, phase: float, k_per_mm: float = 3
) -> NDArray:
    """Twisted wire ends: out along ``axis`` on one strand, back on the other."""
    e1 = any_perpendicular(axis)
    e2 = np.cross(axis, e1)
    pitch = 0.004  # one full twist per 4 mm [m]
    k = max(8, int(length * 1000 * k_per_mm))
    s = np.linspace(0.0, length, k)
    # Strand radius ramps in over the first 2 mm so the tail leaves the loop smoothly.
    rad = r_w * np.clip(s / 0.002, 0.0, 1.0)

    def strand(ph: float) -> NDArray:
        ang = 2 * np.pi * s / pitch + ph
        return (
            base
            + np.outer(s, axis)
            + np.outer(rad * np.cos(ang), e1)
            + np.outer(rad * np.sin(ang), e2)
        )

    return np.vstack([strand(phase), strand(phase + np.pi)[::-1]])


def _pigtail_axis(n: Vec3, u: Vec3, v: Vec3, rng: np.random.Generator) -> Vec3:
    tilt = rng.uniform(0.0, np.radians(35.0))
    az = rng.uniform(0.0, 2 * np.pi)
    side = np.cos(az) * u + np.sin(az) * v
    return unit(np.cos(tilt) * n + np.sin(tilt) * side)


def snap_tie(
    c: Crossing, r_a: float, r_b: float, rng: np.random.Generator, p: TieParams
) -> NDArray:
    """Single diagonal loop around both bars, twisted ends on the torch side."""
    u, v, n = crossing_frame(c)
    r_w = p.wire_radius
    slack = rng.uniform(0.0002, 0.0008)
    sign = rng.choice([-1.0, 1.0])
    # Loop plane is spanned by the other diagonal w2 and n.
    w1 = unit(u + sign * v)
    w1 = rotation_about_axis(n, np.radians(rng.uniform(-8.0, 8.0))) @ w1
    w2 = unit(np.cross(n, w1))
    # Half-width along w2: each bar's section in the loop plane is an ellipse
    # with semi-axis r / |cos(angle between bar axis and plane normal)|.
    half_a = r_a / max(abs(float(c.dir_a @ w1)), 0.3)
    half_b = r_b / max(abs(float(c.dir_b @ w1)), 0.3)
    hw = max(half_a, half_b) + r_w + slack
    ca = c.point - r_a * n  # bar a centre
    cb = c.point + r_b * n  # bar b centre
    ha, hb = r_a + r_w + slack, r_b + r_w + slack
    top = _arc(cb, w2, n, hw, hb, np.pi / 2, 0.0, 7)
    bottom = _arc(ca, w2, n, hw, ha, 0.0, -np.pi, 13)
    top2 = _arc(cb, w2, n, hw, hb, np.pi, np.pi / 2, 7)
    loop = np.vstack([top, bottom, top2])
    length = rng.uniform(*p.pigtail_length)
    tail = _pigtail(
        loop[-1], _pigtail_axis(n, u, v, rng), length, r_w, rng.uniform(0, 2 * np.pi)
    )
    return np.vstack([loop, tail[1:]])


def saddle_tie(
    c: Crossing, r_a: float, r_b: float, rng: np.random.Generator, p: TieParams
) -> NDArray:
    """Wraps bar a on both sides of bar b, passing over b; twisted ends on top."""
    u, v, n = crossing_frame(c)
    rot = rotation_about_axis(n, np.radians(rng.uniform(-5.0, 5.0)))
    u, v = rot @ u, rot @ v
    r_w = p.wire_radius
    slack = rng.uniform(0.0002, 0.0008)
    ca = c.point - r_a * n
    cb = c.point + r_b * n
    rho_b = r_b + r_w + slack  # wire radius around bar b (in the u-n plane)
    rho_a = r_a + r_w + slack  # wire radius around bar a (in the v-n plane)
    parts = [_arc(cb, u, n, rho_b, rho_b, np.pi / 2, 0.0, 6)]
    for side in (1.0, -1.0):
        foot = ca + side * rho_b * u  # loop around bar a beside bar b
        parts.append(
            _arc(foot, v, n, rho_a, rho_a, np.pi / 2, np.pi / 2 - 2 * np.pi, 17)
        )
        if side > 0:
            parts.append(_arc(cb, u, n, rho_b, rho_b, 0.0, np.pi, 11))
        else:
            parts.append(_arc(cb, u, n, rho_b, rho_b, np.pi, np.pi / 2, 6))
    loop = np.vstack(parts)
    length = rng.uniform(*p.pigtail_length)
    tail = _pigtail(
        loop[-1], _pigtail_axis(n, u, v, rng), length, r_w, rng.uniform(0, 2 * np.pi)
    )
    return np.vstack([loop, tail[1:]])


def push_out_of_bars(
    points: NDArray, bars: Sequence[Bar], clearance: float, iterations: int = 4
) -> NDArray:
    """Move points radially out of any bar closer than ``radius + clearance``.

    Iterated a few times so a point pushed out of one bar in a crossing notch
    does not stay inside the other one.
    """
    pts = np.array(points, dtype=np.float64)
    for _ in range(iterations):
        moved = False
        for bar in bars:
            need = bar.radius + clearance
            feet, dist, _ = points_to_polyline(pts, bar.points)
            inside = dist < need - 1e-9
            if not np.any(inside):
                continue
            off = pts[inside] - feet[inside]
            d = dist[inside][:, None]
            fallback = any_perpendicular(bar.points[-1] - bar.points[0])
            direction = np.where(d > 1e-9, off / np.maximum(d, 1e-12), fallback)
            pts[inside] = feet[inside] + need * direction
            moved = True
        if not moved:
            break
    return pts


def make_tie_wire(
    c: Crossing,
    r_a: float,
    r_b: float,
    rng: np.random.Generator,
    p: TieParams,
    obstacles: Sequence[Bar] = (),
) -> TieWire:
    """Tie wire polyline at crossing ``c``; style drawn from ``p.styles`` weights.

    ``obstacles`` (usually the bars near the crossing) are kept clear of the
    wire: points closer than ``bar radius + wire radius`` are pushed out.
    """
    names = sorted(p.styles)
    w = np.array([p.styles[k] for k in names], dtype=float)
    style = names[int(rng.choice(len(names), p=w / w.sum()))]
    fn = snap_tie if style == "snap" else saddle_tie
    pts = fn(c, r_a, r_b, rng, p)
    if obstacles:
        pts = push_out_of_bars(pts, obstacles, p.wire_radius + 0.0001)
    return TieWire(c.id, pts, p.wire_radius)


def make_weld_bead(
    c: Crossing, r_a: float, r_b: float, rng: np.random.Generator
) -> WeldBead:
    """Ellipsoidal bead over the junction, on the torch side of the crossing.

    Semi-axes: along bar a it spans bar b plus a fillet each side, along bar b
    it spans bar a, and it bulges ~0.8 r_b along the normal. +-15 % variation.
    """
    u, v, n = crossing_frame(c)
    scale = rng.uniform(0.85, 1.15, size=3)
    radii = np.array([r_b + 0.7 * r_a, 0.9 * r_a + 0.0005, 0.8 * r_b + 0.0005]) * scale
    center = c.point + 0.25 * r_b * n
    return WeldBead(c.id, center, radii, np.stack([u, v, n], axis=1))
