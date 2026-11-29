"""Cage localization end to end: survey cloud -> global pose -> measured crossings.

:func:`localize` runs the global pose (:mod:`.global_pose`) and, if it is
OK, the per-crossing refinement (:mod:`.refine`) of the requested model
crossings. :meth:`Localization.as_cage` returns a :class:`Cage` with the
measured crossings (``OK`` only by default), ``T_world_cage`` set to the
global pose and per-crossing status, reasons, gap and shift in ``meta``, so
the ``cage.model`` contract stays unchanged (AGENTS.md rule 7).

Frames: world = robot base. Units: m, rad.
"""

from __future__ import annotations

import dataclasses
import itertools
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.model import Bar, Cage
from ctrl_weld.geometry import invert_transform, transform_points, transform_vectors
from ctrl_weld.localization.global_pose import GlobalPose, estimate_global_pose
from ctrl_weld.localization.model_prior import ModelPrior
from ctrl_weld.localization.params import LocalizationParams
from ctrl_weld.localization.refine import OK, REVIEW, RefinedCrossing, refine_crossings
from ctrl_weld.perception.fusion import FusedCloud
from ctrl_weld.perception.synthetic import CameraModel


@dataclass
class Localization:
    global_pose: GlobalPose
    crossings: list[RefinedCrossing] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    measured_bar_ids: set[int] = field(default_factory=set)  # set by as_built_bars

    @property
    def ok(self) -> bool:
        return self.global_pose.ok

    def counts(self) -> dict[str, int]:
        out = {"OK": 0, "REVIEW": 0, "SKIP": 0}
        for r in self.crossings:
            out[r.status] += 1
        return out

    def as_built_bars(
        self, model: Cage, statuses: Sequence[str] = (OK, REVIEW)
    ) -> list[Bar]:
        """Model bars in **world**, each moved by its measured placement.

        A bar measured at one or more crossings (``statuses``) is translated by
        the median offset of its fitted axes from the model axis (component
        across the bar), the rigid hand-placement shift of
        :mod:`ctrl_weld.cage.as_built`. Bars without a measurement stay at the
        global pose. For the collision scene (plan section 3.3).
        """
        T = self.global_pose.T_world_cage
        bars = {
            b.id: dataclasses.replace(b, points=transform_points(T, b.points))
            for b in model.bars
        }
        offsets: dict[int, list[NDArray]] = {}
        for r in self.crossings:
            if r.status not in statuses:
                continue
            for bid, fit in zip(r.bar_ids, (r.fit_a, r.fit_b), strict=True):
                if fit.point is None or fit.direction is None:
                    continue
                P = bars[bid].points
                best = None
                for a, b in itertools.pairwise(P):
                    d = b - a
                    L2 = float(d @ d)
                    if L2 < 1e-12:
                        continue
                    t = float(np.clip((fit.point - a) @ d / L2, 0.0, 1.0))
                    q = a + t * d
                    dist = float(np.linalg.norm(fit.point - q))
                    if best is None or dist < best[0]:
                        best = (dist, q, d / np.sqrt(L2))
                if best is None:
                    continue
                off = fit.point - best[1]
                off = off - (off @ best[2]) * best[2]
                offsets.setdefault(bid, []).append(off)
        out = []
        for bid, b in bars.items():
            if bid in offsets:
                shift = np.median(np.asarray(offsets[bid]), axis=0)
                b = dataclasses.replace(b, points=b.points + shift)
            out.append(b)
        self.measured_bar_ids = set(offsets)
        return out

    def as_cage(self, model: Cage, statuses: Sequence[str] = (OK,)) -> Cage:
        """Measured crossings (cage frame of the global pose) as a :class:`Cage`."""
        T = self.global_pose.T_world_cage
        Ti = invert_transform(T)
        crossings, info = [], {}
        for r in self.crossings:
            info[r.model_id] = {
                "status": r.status,
                "reason": r.reason,
                "gap": None if np.isnan(r.gap) else float(r.gap),
                "shift": None if np.isnan(r.shift) else float(r.shift),
            }
            if r.status not in statuses or r.point is None:
                continue
            c = r.as_crossing()
            c.point = transform_points(Ti, c.point)
            c.dir_a = transform_vectors(Ti, c.dir_a)
            c.dir_b = transform_vectors(Ti, c.dir_b)
            c.normal = transform_vectors(Ti, c.normal)
            states = {m.id: m.state for m in model.crossings}
            c.state = states.get(r.model_id, c.state)
            crossings.append(c)
        meta = dict(model.meta)
        meta["localization"] = {
            "status": self.global_pose.status,
            "score": self.global_pose.score,
            "margin": self.global_pose.margin,
            "crossings": info,
            "timings": self.timings,
        }
        return Cage(list(model.bars), crossings, T_world_cage=T, meta=meta)


def localize(
    cloud: FusedCloud | NDArray[np.float64],
    model: Cage,
    T_prior: NDArray[np.float64],
    views: Sequence[NDArray[np.float64]],
    camera: CameraModel,
    params: LocalizationParams | None = None,
    crossing_ids: Sequence[int] | None = None,
    prior: ModelPrior | None = None,
    pivot_world: NDArray[np.float64] | None = None,
) -> Localization:
    """Global pose, then the refinement of ``crossing_ids`` (all if None).

    ``pivot_world``: see :func:`estimate_global_pose` (assisted prior).
    """
    p = params or LocalizationParams()
    t0 = time.perf_counter()
    prior = prior or ModelPrior.from_cage(model, p.model.sample_step)
    t1 = time.perf_counter()
    g = estimate_global_pose(
        cloud, prior, T_prior, views, camera, p.global_, pivot_world
    )
    t2 = time.perf_counter()
    res = Localization(g)
    if g.ok:
        res.crossings = refine_crossings(
            cloud, model, g.T_world_cage, p.refine, crossing_ids
        )
    t3 = time.perf_counter()
    res.timings = {"prior": t1 - t0, "global": t2 - t1, "refine": t3 - t2}
    return res


__all__ = ["Localization", "localize"]
