"""UI backend: wraps the :class:`~ctrl_weld.job.executor.Executor` for the web server.

The server only talks to :class:`Backend`. It plans jobs from an uploaded IFC
(or a cage config), forwards commands to the executor and turns executor
snapshots into a compact view for the browser (``view()``). Pure Python.
"""

from __future__ import annotations

import copy
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.model import Cage
from ctrl_weld.config import REPO_ROOT, load_config
from ctrl_weld.job.executor import CommandRejected, Executor, Snapshot
from ctrl_weld.job.grid import index_crossings
from ctrl_weld.job.job import Job, default_path
from ctrl_weld.job.params import JobParams
from ctrl_weld.job.split import Role, count_roles, plan_split


class BadRequest(ValueError):
    """Invalid input from the browser (HTTP 400)."""


def _safe_stem(name: str) -> str:
    stem = Path(name).stem or "cage"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)[:60]


def compact_view(snap: Snapshot) -> dict[str, Any]:
    """What the browser needs: state, report and one short row per crossing."""
    out = snap.to_dict()
    job = out.pop("job")
    if job is None:
        out["job"] = None
        return out
    rows = []
    for c in job["crossings"]:
        last = c["events"][-1] if c["events"] else {}
        rows.append(
            {
                "id": c["id"], "label": c["label"], "i": c["i"], "j": c["j"],
                "edge": c["edge"], "role": c["role"], "status": c["status"],
                "reason": c["reason"], "note": last.get("note"),
            }
        )  # fmt: skip
    out["job"] = {
        "name": job["name"],
        "scenario": job["scenario"],
        "rule": job["rule"],
        "faces": job["params"].get("faces", []),
        "report": job["report"],
        "localized": job["T_world_cage"] is not None,
        "crossings": rows,
    }
    return out


def cage_geometry(cage: Cage) -> dict[str, Any]:
    """Bars and crossing points in the **cage frame** [m] for the UI's 3D view.

    Straight from the imported model (IFC), not from the sim: the view shows
    the cage as planned, with the job status on each crossing.
    """
    return {
        "bars": [
            {
                "id": b.id,
                "r": round(float(b.radius), 4),
                "pts": np.round(np.asarray(b.points, float), 4).tolist(),
            }
            for b in cage.bars
        ],
        "crossings": {
            str(c.id): np.round(np.asarray(c.point, float), 4).tolist()
            for c in cage.crossings
        },
    }


class Backend:
    """Executor + job planning + camera, for :mod:`ctrl_weld.ui.server`."""

    def __init__(
        self,
        executor: Executor,
        *,
        params: JobParams,
        cage_template: str = "st1000_ifc",
        jobs_dir: Path | None = None,
        camera_jpeg: Callable[[], bytes | None] | None = None,
        robot_status: Callable[[], dict[str, Any]] | None = None,
        mode: str = "FAKE",
    ) -> None:
        self.ex = executor
        self.params = params
        self.cage_template = cage_template
        d = Path(params.jobs_dir) if jobs_dir is None else Path(jobs_dir)
        self.jobs_dir = d if d.is_absolute() else REPO_ROOT / d
        self._camera = camera_jpeg or (lambda: None)
        self._robot = robot_status or (lambda: {"connected": True})
        self.mode = mode
        self._cond = threading.Condition()
        self._version = 0
        self._view: dict[str, Any] = compact_view(executor.snapshot())
        self._geometry: tuple[int, dict[str, Any]] | None = None  # (id(cage), geometry)
        prev = executor.on_change
        executor.on_change = lambda s: (prev(s), self._publish(s))

    # ------------------------------------------------------------ views
    def _publish(self, snap: Snapshot) -> None:
        view = compact_view(snap)
        with self._cond:
            self._view = view
            self._version += 1
            self._cond.notify_all()

    def view(self) -> dict[str, Any]:
        with self._cond:
            return self._view

    def wait_view(self, version: int, timeout: float) -> tuple[int, dict[str, Any]]:
        """Block until the view is newer than ``version`` (or ``timeout``)."""
        with self._cond:
            self._cond.wait_for(lambda: self._version != version, timeout=timeout)
            return self._version, self._view

    def status(self) -> dict[str, Any]:
        v = self.view()
        return {
            "mode": self.mode,
            "state": v["state"],
            "action": v["action"],
            "message": v["message"],
            "current": v["current"],
            "robot": self._robot(),
        }

    def geometry(self) -> dict[str, Any]:
        """3D geometry of the loaded cage (cached per cage), or empty lists."""
        cage = self.ex.cage
        if cage is None:
            return {"job": None, "bars": [], "crossings": {}}
        if self._geometry is None or self._geometry[0] != id(cage):
            self._geometry = (id(cage), cage_geometry(cage))
        job = self.ex.job
        return {"job": job.name if job else None, **self._geometry[1]}

    def camera_jpeg(self) -> bytes | None:
        return self._camera()

    # ------------------------------------------------------------ jobs
    def _cage_config_for_ifc(self, data: bytes, filename: str) -> Path:
        """Save the IFC under jobs_dir and write a cage config next to it."""
        if not data:
            raise BadRequest("ifc.empty")
        stem = _safe_stem(filename)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        ifc = self.jobs_dir / f"{stem}.ifc"
        ifc.write_bytes(data)
        cfg = copy.deepcopy(load_config("cage", self.cage_template))
        cfg["type"] = "ifc"
        cfg.setdefault("model", {})["path"] = str(ifc)
        cfg.pop("expect", None)  # an uploaded cage need not be ST1000
        path = self.jobs_dir / f"{stem}.cage.yaml"
        path.write_text(
            "# Written by the UI for an uploaded IFC (template: "
            f"configs/cage/{self.cage_template}.yaml). Units: m, rad.\n"
            + yaml.safe_dump(cfg, sort_keys=False)
        )
        return path

    def _import(self, config: str | Path) -> Cage:
        try:
            return generate_from_config(config, 0)
        except Exception as exc:
            raise BadRequest(f"ifc.invalid: {exc}") from exc

    def _source(
        self, ifc: bytes | None, filename: str, cage: str | None
    ) -> tuple[str, Cage]:
        if ifc is not None:
            config = str(self._cage_config_for_ifc(ifc, filename))
        elif cage:
            config = cage
        else:
            raise BadRequest("job.no_source")
        return config, self._import(config)

    def preview(self, *, ifc: bytes | None = None, filename: str = "", cage: str | None = None, faces: list[str] | None = None) -> dict[str, Any]:  # fmt: skip
        """Counts per scenario, without creating a job."""
        _, c = self._source(ifc, filename, cage)
        index = index_crossings(
            c,
            normal_tol_deg=self.params.normal_tol_deg,
            plane_tol=self.params.plane_tol,
        )
        labels = sorted({g.label for g in index.values()})
        out = {}
        for name, rule in self.params.scenarios.items():
            try:
                roles = plan_split(index, rule, tuple(faces or ()))
            except ValueError as exc:
                raise BadRequest(f"job.bad_faces: {exc}") from exc
            out[name] = {"rule": rule.to_dict(), **count_roles(roles.values())}
        face_of = {str(cid): g.label for cid, g in index.items()}
        return {
            "crossings": len(c.crossings),
            "bars": len(c.bars),
            "faces": labels,
            "face_counts": {k: sum(v == k for v in face_of.values()) for k in labels},
            "crossing_faces": face_of,  # crossing id -> face label (3D view, step 1)
            "geometry": cage_geometry(c),
            "scenarios": out,
        }

    def load(self, *, ifc: bytes | None = None, filename: str = "", cage: str | None = None, scenario: str | None = None, faces: list[str] | None = None) -> dict[str, Any]:  # fmt: skip
        config, c = self._source(ifc, filename, cage)
        scen = scenario or self.params.scenario
        if scen not in self.params.scenarios:
            raise BadRequest(f"job.bad_scenario: {scen}")
        base = _safe_stem(filename) if ifc is not None else Path(str(config)).stem
        tag = "-".join(f.replace("#", "") for f in faces or ())  # "top#2" -> "top2"
        name = f"{base}_{scen}" + (f"_{tag}" if tag else "")
        try:
            job = Job.plan(
                c, self.params, name=name, scenario=scen, faces=tuple(faces or ())
            )
        except ValueError as exc:
            raise BadRequest(f"job.bad_faces: {exc}") from exc
        if not any(cj.role is Role.ROBOT_WELD for cj in job.crossings.values()):
            raise BadRequest("job.nothing_to_weld")
        self.command("load", job=job, cage=c, path=default_path(name, self.params))
        return {"name": name}

    # ------------------------------------------------------------ commands
    def command(self, cmd: str, **kw: Any) -> None:
        """Forward to the executor; raises CommandRejected (HTTP 409)."""
        self.ex.submit(cmd, **kw)


__all__ = ["Backend", "BadRequest", "CommandRejected", "cage_geometry", "compact_view"]
