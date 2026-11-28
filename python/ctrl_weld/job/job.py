"""Job file: the tie/weld plan and the state of every crossing.

One JSON file per job (``data/jobs/<name>.json``, gitignored). It is the
single record of progress: a crash, a restart or a robot move resumes from
it, and the report is computed from it. It is kept apart from the
:class:`~ctrl_weld.cage.model.Cage` contract (AGENTS.md rule 7): the job
refers to crossings by id and stores each crossing's model position, so a
reload can check that the ids still mean the same crossings.

Crossing status (``Status``) and the allowed moves::

    planned  --weld-->        welded
    planned  --skip(reason)-> tie_hand     (not_found, gap, unreachable, already_tied)
    planned  --tie-->         tied         (a worker tied it before the robot got there)
    tie_hand --tie-->         tied
    untouched                              (left open by the plan; no moves)

``welded`` and ``tied`` are final. The robot never marks a crossing tied; the
worker never marks one welded.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from ctrl_weld.cage.model import Cage
from ctrl_weld.config import REPO_ROOT
from ctrl_weld.job.grid import GridIndex, index_crossings
from ctrl_weld.job.params import JobParams
from ctrl_weld.job.split import Role, plan_split

JOB_VERSION = 1
POINT_TOL = 0.001  # [m] a reloaded crossing must be within this of the job's point


class Status(str, Enum):
    PLANNED = "planned"  # the robot will weld it
    WELDED = "welded"  # the robot welded it
    TIE_HAND = "tie_hand"  # a worker has to tie it (plan or robot skip)
    TIED = "tied"  # a worker tied it
    UNTOUCHED = "untouched"  # left open by the plan


class Reason(str, Enum):
    PLAN = "plan"  # the split assigned it to the workers
    NOT_FOUND = "not_found"  # no crossing within the search radius
    GAP = "gap"  # bar gap above gap_limit
    UNREACHABLE = "unreachable"  # no reachable, collision-free welding pose
    ALREADY_TIED = "already_tied"  # wire found on it


SKIP_REASONS = (Reason.NOT_FOUND, Reason.GAP, Reason.UNREACHABLE, Reason.ALREADY_TIED)


class JobStateError(ValueError):
    """A status change that the workflow does not allow."""


class JobSourceError(ValueError):
    """The cage model does not match the one the job was planned on."""


@dataclass
class CrossingJob:
    id: int
    grid: GridIndex
    role: Role
    status: Status
    point: list[float]  # [m] model position, cage frame
    reason: Reason | None = None
    events: list[dict[str, Any]] = field(
        default_factory=list
    )  # {t, status, reason?, note?}

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            **{k: v for k, v in self.grid.to_dict().items()},
            "role": self.role.value,
            "status": self.status.value,
            "reason": self.reason.value if self.reason else None,
            "point": [round(v, 6) for v in self.point],
            "events": self.events,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CrossingJob:
        g = GridIndex(
            int(d["face"]), str(d["label"]), int(d["i"]), int(d["j"]),
            int(d["n_i"]), int(d["n_j"]), bool(d["edge"]),
        )  # fmt: skip
        return cls(
            int(d["id"]),
            g,
            Role(d["role"]),
            Status(d["status"]),
            [float(v) for v in d["point"]],
            Reason(d["reason"]) if d.get("reason") else None,
            list(d.get("events", [])),
        )


@dataclass
class Job:
    name: str
    source: dict[str, Any]  # {path, sha256, config, seed, type}
    scenario: str
    rule: dict[str, list[str]]
    params: dict[str, Any]  # JobParams snapshot at planning time
    crossings: dict[int, CrossingJob]
    created: str = ""
    T_world_cage: list[list[float]] | None = None  # latest cage pose estimate
    poses: list[dict[str, Any]] = field(default_factory=list)  # {t, T, note}
    version: int = JOB_VERSION

    # ----------------------------------------------------------------- plan
    @classmethod
    def plan(
        cls,
        cage: Cage,
        params: JobParams,
        *,
        name: str,
        scenario: str | None = None,
        faces: tuple[str, ...] | None = None,
        t: float | None = None,
    ) -> Job:
        """Index the crossings, split them and start a job (all events at ``t``)."""
        scen = scenario or params.scenario
        rule = params.rule(scen)
        index = index_crossings(
            cage, normal_tol_deg=params.normal_tol_deg, plane_tol=params.plane_tol
        )
        roles = plan_split(index, rule, params.faces if faces is None else faces)
        now = _now(t)
        crossings = {}
        for c in cage.crossings:
            role = roles[c.id]
            status, reason = {
                Role.ROBOT_WELD: (Status.PLANNED, None),
                Role.TIE_HAND: (Status.TIE_HAND, Reason.PLAN),
                Role.UNTOUCHED: (Status.UNTOUCHED, None),
            }[role]
            ev = {"t": now, "status": status.value}
            if reason:
                ev["reason"] = reason.value
            crossings[c.id] = CrossingJob(
                c.id,
                index[c.id],
                role,
                status,
                [float(v) for v in c.point],
                reason,
                [ev],
            )
        meta = cage.meta
        source = {
            "path": meta.get("source"),
            "sha256": meta.get("source_sha256"),
            "config": meta.get("config"),
            "type": meta.get("type"),
            "seed": meta.get("seed"),
        }
        params_d = params.to_dict()
        if faces is not None:
            params_d["faces"] = list(faces)
        return cls(
            name=name,
            source=source,
            scenario=scen,
            rule=rule.to_dict(),
            params=params_d,
            crossings=crossings,
            created=datetime.fromtimestamp(now, UTC).isoformat(timespec="seconds"),
        )

    # ------------------------------------------------------------ transitions
    def _get(self, cid: int) -> CrossingJob:
        if cid not in self.crossings:
            raise KeyError(f"job {self.name}: no crossing {cid}")
        return self.crossings[cid]

    def _move(
        self, c: CrossingJob, status: Status, reason: Reason | None, t: float | None,
        note: str | None,
    ) -> None:  # fmt: skip
        c.status, c.reason = status, reason
        ev: dict[str, Any] = {"t": _now(t), "status": status.value}
        if reason:
            ev["reason"] = reason.value
        if note:
            ev["note"] = note
        c.events.append(ev)

    def mark_welded(
        self, cid: int, *, t: float | None = None, note: str | None = None
    ) -> None:
        c = self._get(cid)
        if c.status is not Status.PLANNED:
            raise JobStateError(
                f"crossing {cid} is {c.status.value}, not planned: cannot weld"
            )
        self._move(c, Status.WELDED, None, t, note)

    def mark_skipped(
        self,
        cid: int,
        reason: Reason | str,
        *,
        t: float | None = None,
        note: str | None = None,
    ) -> None:
        """The robot cannot weld it: hand it to the workers with ``reason``."""
        reason = Reason(reason)
        if reason not in SKIP_REASONS:
            raise JobStateError(f"{reason.value!r} is not a robot skip reason")
        if reason is Reason.ALREADY_TIED and self.params.get("demo_mode"):
            raise JobStateError("demo mode: 'already tied' is switched off")
        c = self._get(cid)
        if c.status is not Status.PLANNED:
            raise JobStateError(
                f"crossing {cid} is {c.status.value}, not planned: cannot skip"
            )
        self._move(c, Status.TIE_HAND, reason, t, note)

    def mark_tied(
        self, cid: int, *, t: float | None = None, note: str | None = None
    ) -> None:
        """A worker tied it (from tie_hand, or a planned one before the robot came)."""
        c = self._get(cid)
        if c.status not in (Status.TIE_HAND, Status.PLANNED):
            raise JobStateError(f"crossing {cid} is {c.status.value}: cannot mark tied")
        self._move(c, Status.TIED, c.reason, t, note)

    def set_pose(
        self, T_world_cage: Any, *, t: float | None = None, note: str = ""
    ) -> None:
        """Record a new cage pose estimate (4x4, world frame)."""
        T = np.asarray(T_world_cage, dtype=float)
        if T.shape != (4, 4):
            raise ValueError("T_world_cage must be 4x4")
        self.T_world_cage = T.round(9).tolist()
        self.poses.append({"t": _now(t), "T": self.T_world_cage, "note": note})

    # ----------------------------------------------------------------- queries
    def in_status(self, *status: Status) -> list[int]:
        return sorted(cid for cid, c in self.crossings.items() if c.status in status)

    def report(self) -> dict[str, Any]:
        """Counts by status / role / skip reason, per face, and robot s/crossing."""
        by_status = {s.value: 0 for s in Status}
        by_role = {r.value: 0 for r in Role}
        reasons = {r.value: 0 for r in SKIP_REASONS}
        faces: dict[str, dict[str, int]] = {}
        weld_times = []
        for c in self.crossings.values():
            by_status[c.status.value] += 1
            by_role[c.role.value] += 1
            if c.reason in SKIP_REASONS:
                reasons[c.reason.value] += 1
            f = faces.setdefault(c.grid.label, {s.value: 0 for s in Status})
            f[c.status.value] += 1
            if c.status is Status.WELDED:
                weld_times.append(c.events[-1]["t"])
        weld_times.sort()
        s_per = (
            (weld_times[-1] - weld_times[0]) / (len(weld_times) - 1)
            if len(weld_times) >= 2
            else None
        )
        return {
            "name": self.name,
            "scenario": self.scenario,
            "crossings": len(self.crossings),
            "status": by_status,
            "role": by_role,
            "skip_reasons": reasons,
            "faces": faces,
            "robot_s_per_crossing": s_per,
            "remaining": {
                "robot": by_status[Status.PLANNED.value],
                "workers": by_status[Status.TIE_HAND.value],
            },
        }

    # --------------------------------------------------------------- source check
    def check_cage(self, cage: Cage) -> None:
        """Raise :class:`JobSourceError` unless ``cage`` is the model the job was planned on."""
        sha = self.source.get("sha256")
        got = cage.meta.get("source_sha256")
        if sha and got and sha != got:
            raise JobSourceError(
                f"job {self.name}: model file changed (sha256 {got[:12]} != {sha[:12]})"
            )
        ids = {c.id for c in cage.crossings}
        if ids != set(self.crossings):
            raise JobSourceError(
                f"job {self.name}: {len(ids)} crossings in the cage, "
                f"{len(self.crossings)} in the job"
            )
        for c in cage.crossings:
            d = float(np.linalg.norm(np.asarray(c.point) - self.crossings[c.id].point))
            if d > POINT_TOL:
                raise JobSourceError(
                    f"job {self.name}: crossing {c.id} moved {d * 1e3:.1f} mm in the model"
                )

    # ----------------------------------------------------------------- file
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "name": self.name,
            "created": self.created,
            "source": self.source,
            "scenario": self.scenario,
            "rule": self.rule,
            "params": self.params,
            "T_world_cage": self.T_world_cage,
            "poses": self.poses,
            "crossings": [self.crossings[k].to_dict() for k in sorted(self.crossings)],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Job:
        if int(d.get("version", 0)) != JOB_VERSION:
            raise ValueError(f"job file version {d.get('version')} != {JOB_VERSION}")
        cs = [CrossingJob.from_dict(c) for c in d["crossings"]]
        return cls(
            name=d["name"],
            source=dict(d["source"]),
            scenario=d["scenario"],
            rule=dict(d["rule"]),
            params=dict(d["params"]),
            crossings={c.id: c for c in cs},
            created=d.get("created", ""),
            T_world_cage=d.get("T_world_cage"),
            poses=list(d.get("poses", [])),
        )

    def save(self, path: str | Path) -> Path:
        """Write atomically (temp file in the same directory, then rename)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", dir=out.parent)
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(self.to_dict(), f, indent=1)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, out)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return out

    @classmethod
    def load(cls, path: str | Path, cage: Cage | None = None) -> Job:
        """Load a job; with ``cage``, also check it is the planned model."""
        job = cls.from_dict(json.loads(Path(path).read_text()))
        if cage is not None:
            job.check_cage(cage)
        return job


def default_path(name: str, params: JobParams) -> Path:
    d = Path(params.jobs_dir)
    return (d if d.is_absolute() else REPO_ROOT / d) / f"{name}.json"


def _now(t: float | None) -> float:
    return float(time.time() if t is None else t)


__all__ = [
    "SKIP_REASONS",
    "CrossingJob",
    "Job",
    "JobSourceError",
    "JobStateError",
    "Reason",
    "Status",
    "default_path",
]
