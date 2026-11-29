"""A stepped test cage (not a cuboid), built like ST1000 and exported to IFC.

Test input for the worker workflow (docs/worker_workflow.md): the same bar
style as ST1000 (12 mm closed stirrup loops with chamfered bends and a lap),
but the top steps up half way along x::

        z                       ┌──────────────┐  high top  (face "top")
        ▲                       │ riser ("-x") │
        │   ┌───────────────────┘              │  low top   (face "top#2")
        │   │                                  │
        │   └──────────────────────────────────┘  bottom    (face "bottom")
        └────────────────────────────────────────► x

* **transverse loops** (inside layer, in y-z planes): rectangles, low ones
  for x < step_x, high ones for x > step_x;
* **longitudinal loops** (outside layer, in x-z planes): the stepped profile;
* **riser bars**: straight bars along y just inside the riser, so the riser
  face has crossings too.

Crossings are not written (IFC has none); the reader infers them from the
bars, which is what this cage tests. With the defaults:
high top 8 x 11 = 88, low top 88, bottom 16 x 11 = 176, riser 3 x 11 = 33,
385 crossings, 30 bars.

    python -m ctrl_weld.cage.stepped --out assets/cages/STEP.ifc

Units: m. Cage frame: x along the long side, z up, z = 0 under the lowest bar.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.model import Bar, Cage


@dataclass(frozen=True)
class StepParams:
    radius: float = 0.006  # [m] bar radius (12 mm bars)
    half_length: float = 0.86  # [m] longitudinal loops span x = +-half_length
    half_width: float = 0.564  # [m] transverse loops span y = +-half_width
    low_top: float = 0.322  # [m] centreline of the inner (transverse) top, low part
    high_top: float = 0.622  # [m] same, high part
    bottom: float = 0.018  # [m] centreline of the inner bottom
    step_x: float = 0.0  # [m] x of the riser
    transverse_x: tuple[float, ...] = tuple(
        round(-0.8 + 0.1 * k, 3) for k in range(17) if k != 8
    )  # [m] 16 loops, none at the riser
    longitudinal_y: tuple[float, ...] = tuple(
        round(-0.5 + 0.1 * k, 3) for k in range(11)
    )  # [m] 11 loops
    riser_z: tuple[float, ...] = (0.42, 0.50, 0.58)  # [m] riser bar heights
    chamfer: float = 0.035  # [m] bend cut at every loop corner
    lap: float = 0.15  # [m] loop end overlap


def _loop(
    corners: Sequence[tuple[float, float]],
    to3d: Callable[[float, float, float], tuple[float, float, float]],
    *,
    chamfer: float,
    lap: float,
    offset: float,
) -> NDArray[np.float64]:
    """Closed bent loop through ``corners`` (2D, in its plane), with a lap.

    The bar starts in the middle of the first edge, goes round once and runs
    ``lap`` further. It drifts linearly by ``offset`` out of its plane so the
    lap lies beside the start instead of on it (like the ST1000 stirrups).
    """
    c = [np.asarray(p, float) for p in corners]
    n = len(c)
    bent: list[NDArray] = []
    for k in range(n):
        p, prev, nxt = c[k], c[k - 1], c[(k + 1) % n]
        bent.append(p + chamfer * (prev - p) / np.linalg.norm(prev - p))
        bent.append(p + chamfer * (nxt - p) / np.linalg.norm(nxt - p))
    start = (c[0] + c[1]) / 2
    d0 = (c[1] - c[0]) / np.linalg.norm(c[1] - c[0])
    path = [start, *bent[1:], bent[0], start, start + lap * d0]
    pts2 = np.array(path)
    s = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(pts2, axis=0), axis=1))]
    )
    drift = offset * s / s[-1]
    return np.array([to3d(u, v, o) for (u, v), o in zip(pts2, drift, strict=True)])


def stepped_cage(p: StepParams | None = None) -> Cage:
    """Bars of the stepped cage in the cage frame (no crossings: IFC infers them)."""
    p = p or StepParams()
    r2 = 2 * p.radius  # centreline distance of two touching bars
    W, L = p.half_width, p.half_length
    bars: list[Bar] = []
    for x in p.transverse_x:
        top = p.high_top if x > p.step_x else p.low_top
        pts = _loop(
            [(-W, p.bottom), (-W, top), (W, top), (W, p.bottom)],
            lambda u, v, o, x=x: (x + o, u, v),
            chamfer=p.chamfer, lap=p.lap, offset=r2,
        )  # fmt: skip
        bars.append(Bar(len(bars), pts, p.radius, "transverse"))
    zb, zlo, zhi = p.bottom - r2, p.low_top + r2, p.high_top + r2  # outside layer
    for y in p.longitudinal_y:
        pts = _loop(
            [(-L, zb), (-L, zlo), (p.step_x, zlo), (p.step_x, zhi), (L, zhi), (L, zb)],
            lambda u, v, o, y=y: (u, y + o, v),
            chamfer=p.chamfer, lap=p.lap, offset=r2,
        )  # fmt: skip
        bars.append(Bar(len(bars), pts, p.radius, "longitudinal"))
    for z in p.riser_z:  # just inside the riser (the high block is at x > step_x)
        pts = np.array([[p.step_x + r2, -W, z], [p.step_x + r2, W, z]])
        bars.append(Bar(len(bars), pts, p.radius, "riser"))
    return Cage(bars, [], meta={"generator": "ctrl_weld.cage.stepped"})


def main(argv: list[str] | None = None) -> int:
    from ctrl_weld.cage.ifc import file_sha256, read_ifc, write_ifc

    ap = argparse.ArgumentParser(description="Write the stepped test cage as IFC4.")
    ap.add_argument("--out", type=Path, default=Path("assets/cages/STEP.ifc"))
    args = ap.parse_args(argv)
    cage = stepped_cage()
    out = write_ifc(cage, args.out, name=args.out.stem)
    print(f"{len(cage.bars)} bars -> {out} ({len(read_ifc(out))} read back, "
          f"sha256 {file_sha256(out)[:12]})")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
